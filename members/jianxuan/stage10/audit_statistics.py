"""Retrospective saved-score audit. No model fitting or candidate selection.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
UV_CACHE_DIR=/tmp/stage10-uv uv run python -m members.jianxuan.stage10.audit_statistics.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/jianxuan_stage10_audit_stats'
SEEDS = [42, 64, 128, 256, 512]
KEY = ['date', 'stock_id', 'seed']
B = 10000


def load_saved(name: str, ids: list[str]) -> pd.DataFrame:
    path = ROOT / 'results/jianxuan_stage9_live_v1/scores' / f'{name}.csv.gz'
    frame = pd.read_csv(path, dtype={'stock_id': str}, parse_dates=['date'])
    if frame.duplicated(KEY).any() or frame[KEY + ['score']].isna().any().any():
        raise ValueError(f'Invalid keys or missing scores in {path}')
    if sorted(frame.seed.unique()) != SEEDS or set(frame.stock_id) != set(ids):
        raise ValueError(f'Unexpected seed or ID universe in {path}')
    if not np.isfinite(frame.score).all():
        raise ValueError(f'Nonfinite scores in {path}')
    expected = pd.MultiIndex.from_product([frame.date.unique(), ids, SEEDS], names=KEY)
    actual = pd.MultiIndex.from_frame(frame[KEY])
    if len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError(f'Incomplete date/ID/seed grid in {path}')
    return frame.sort_values(KEY).reset_index(drop=True)


def comparison_inventory() -> pd.DataFrame:
    rows = []
    for suffix, field in [('a', 'paired_vs_base'), ('b', 'paired_vs_base'),
                          ('c_frozen', 'paired_vs_previous_best'), ('c_daily', 'paired_vs_base'),
                          ('d', 'paired_vs_base')]:
        path = ROOT / f'results/jianxuan_stage8_{suffix}_v1/summary.json'
        saved = json.loads(path.read_text())[field]
        for name, v in saved.items():
            keep = v['mean_diff'] > 0 and v['wins'] >= 10 and v['worst_year_diff'] >= -0.00005
            rows.append(dict(stage='8', family=suffix, comparison=name, keep=keep, source=str(path.relative_to(ROOT))))
    path = ROOT / 'results/jianxuan_stage9_cv_v1/cv_table.csv'
    table = pd.read_csv(path)
    if table.duplicated(['spec', 'rule']).any():
        raise ValueError('Duplicate Stage 9 comparisons')
    for v in table.to_dict('records'):
        if v['spec'] == 'base' and v['rule'] == 'natural':
            continue
        rows.append(dict(stage='9', family=v['spec'], comparison=v['rule'],
                         keep=v['decision_vs_natural'] == 'Keep', source=str(path.relative_to(ROOT))))
    return pd.DataFrame(rows)


def bootstrap(diff: np.ndarray, length: int, circular: bool) -> dict:
    rng = np.random.default_rng(42)
    n = len(diff)
    n_blocks = math.ceil(n / length)
    starts = rng.integers(0, n if circular else n - length + 1, size=(B, n_blocks))
    index = starts[:, :, None] + np.arange(length)
    if circular:
        index %= n
    sampled = diff[index.reshape(B, -1)[:, :n]].mean(axis=1)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return dict(block_length=length, scheme='circular' if circular else 'moving',
                mean_diff=float(diff.mean()), total_diff=float(diff.sum()),
                ci95_mean_low=float(lo), ci95_mean_high=float(hi),
                ci95_total_low=float(lo*n), ci95_total_high=float(hi*n),
                bootstrap_fraction_mean_le_zero=float((sampled <= 0).mean()),
                bootstrap_sd_mean=float(sampled.std(ddof=1)), B=B, seed=42)


def main() -> None:
    ids = [str(x) for x in json.loads((ROOT / 'data/info.json').read_text())['Top50@Y']]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError('Target IDs must be exactly 50 unique strings')
    base, wyckoff = (load_saved(n, ids) for n in ['base', 'wyckoff'])
    dates = sorted(set(base.date) & set(wyckoff.date))
    if len(dates) != 52 or dates[0] != pd.Timestamp('2026-09-01') or dates[-1] != pd.Timestamp('2026-11-18'):
        raise ValueError('Expected the predeclared common 52 dates, September 1 to November 18')
    base = base.loc[base.date.isin(dates)].set_index(KEY)
    wyckoff = wyckoff.loc[wyckoff.date.isin(dates)].set_index(KEY).reindex(base.index)
    if wyckoff.score.isna().any():
        raise ValueError('Paired keys do not align')
    scored = base[['score']].rename(columns={'score': 'retail'})
    scored['equal_wyckoff'] = (base.score + wyckoff.score) / 2
    scored = scored.reset_index()
    prices = []
    for stock_id in ids:
        path = ROOT / 'data_new/market' / f'{stock_id}.csv'
        p = pd.read_csv(path, usecols=['date', 'etl:adj_open', 'etl:adj_close'], parse_dates=['date'])
        p = p.loc[p.date.isin(dates)].assign(stock_id=stock_id)
        if p.duplicated(['date', 'stock_id']).any() or len(p) != 52:
            raise ValueError(f'Price keys invalid for {stock_id}')
        if not np.isfinite(p[['etl:adj_open', 'etl:adj_close']]).all().all() or (p['etl:adj_open'] <= 0).any():
            raise ValueError(f'Invalid adjusted prices for {stock_id}')
        p['r'] = p['etl:adj_close'] / p['etl:adj_open'] - 1
        prices.append(p[['date', 'stock_id', 'r']])
    scored = scored.merge(pd.concat(prices), on=['date', 'stock_id'], validate='many_to_one')
    daily_rows, summary_rows = [], []
    for estimand in ['seed_first', 'deployment_mean_score_first']:
        f = scored if estimand == 'seed_first' else scored.groupby(['date', 'stock_id'], as_index=False)[['retail', 'equal_wyckoff', 'r']].mean()
        daily = pd.DataFrame(index=pd.DatetimeIndex(dates, name='date'))
        for model in ['retail', 'equal_wyckoff']:
            f = f.assign(contribution=(2 * (f[model] > 0).astype(int) - 1) * f.r)
            daily[model] = f.groupby('date').contribution.mean()
        daily['diff'] = daily.equal_wyckoff - daily.retail
        daily['estimand'] = estimand
        daily_rows.append(daily.reset_index())
        for length in [5, 3, 10]:
            for circular in [False, True]:
                summary_rows.append(dict(estimand=estimand, **bootstrap(daily['diff'].to_numpy(), length, circular)))
    original_table = pd.read_csv(ROOT / 'results/jianxuan_stage9_live_v1/live_table.csv')
    seed_daily = daily_rows[0]
    reference = original_table.loc[(original_table.spec == 'base') & (original_table.rule == 'natural')].iloc[0]
    ensemble = original_table.loc[(original_table.spec == 'ens_base_wyckoff') & (original_table.rule == 'natural')].iloc[0]
    if not np.isclose(seed_daily.retail.sum(), reference.total, rtol=0, atol=1e-12):
        raise ValueError('Seed-first base does not reproduce saved live table')
    if not np.isclose(seed_daily['diff'].sum(), ensemble.diff_vs_base_natural, rtol=0, atol=1e-12):
        raise ValueError('Common-date seed-first difference does not reproduce saved live table')
    inventory = comparison_inventory()
    counts = inventory.groupby('stage').agg(comparisons=('keep', 'size'), keeps=('keep', 'sum')).reset_index()
    m = len(inventory)
    sign_gate = sum(math.comb(15, k) for k in range(10, 16)) / 2**15
    scenarios = dict(
        description='Illustrative global-null scenarios, not estimated false discoveries among observed Keeps.',
        independent_15_symmetric_signs=dict(probability_win_gate=sign_gate,
            expected_passes_win_gate=m*sign_gate,
            limitation='Ignores mean and worst-year gates, so is an upper bound for full Keep under this sign model. Seeds/folds are not independent in these experiments.'),
        fully_dependent_symmetric_signs=dict(probability_win_gate=0.5,
            expected_passes_win_gate=m*0.5,
            limitation='All 15 differences share one sign. Positive sign passes the full Keep rule. Illustrates dependence sensitivity, not a fitted model.'),
        hypothetical_calibrated_alpha_005=dict(expected_false_rejections=m*0.05,
            limitation='Keep is not a calibrated 5% test. This number does not estimate actual false Keeps.'),
        scope='Counts recorded Stage 8 comparison gates and Stage 9 comparisons against natural base. Repeated families across stages count as separate comparison events. Excludes reference self-comparison, Phase 1, live reporting rows and unrun specs. This is a lower bound on all historical research choices.')
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(daily_rows).to_csv(OUT / 'daily_paired.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / 'block_bootstrap.csv', index=False)
    inventory.to_csv(OUT / 'comparison_inventory.csv', index=False)
    counts.to_csv(OUT / 'comparison_counts.csv', index=False)
    metadata = dict(status='retrospective descriptive audit only; never selection or deployment authorization',
        setup='Existing saved frozen-through-August models; institutional t-1, natural score > 0, not protocol E1.',
        dates=[str(d.date()) for d in dates], n_dates=52, n_ids=50, seeds=SEEDS,
        paired_rows=len(scored), expected_paired_rows=52*50*5, bootstrap_primary='moving blocks L5 B10000 seed42',
        sensitivity='circular L5; both schemes L3/L10, never choose by interval',
        interpretation='Resample paired daily cross-stock, cross-seed aggregates as intact time blocks. Seeds and stocks are not independent observations. Percentile intervals assume local temporal dependence/stationarity and do not adjust for prior selection. Bootstrap fraction <=0 is not a calibrated p-value. Moving blocks underweight edge dates. Circular blocks connect end and start.',
        counts=counts.to_dict('records'), total_comparisons=m, total_keeps=int(inventory.keep.sum()),
        stage9_secondary_top_half_diagnostic_comparisons=len(pd.read_csv(ROOT / 'results/jianxuan_stage9_cv_v1/cv_table.csv')) - 1,
        count_definition='Primary recorded Keep/Drop decision gates. Secondary top_half reference diagnostics are separately counted and have no recorded Keep decision.',
        false_positive_scenarios=scenarios,
        no_training=True, no_holdout_evaluation=True, no_new_candidates=True)
    (OUT / 'summary.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    print(counts.to_string(index=False))
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == '__main__':
    main()
