"""Phase 1 (2026-06-01..09-30) with the frozen alpha setup + 8-A, adding sbl / Wyckoff / both.

    uv run python -m members.jianxuan.stage8.phase1_frozen_combo        # about 20 min

Setup = phase1_frozen_retail.py (best Phase 1 so far, 0.002357 with seed 42 + top_half): train once on
2020-01-01..2025-12-31 (original data, 100 stocks, institutional t-2), alpha target and forest.
Variants: retail (= 8-A, reproduces 0.002357), retail_sbl, retail_wyckoff, retail_sbl_wyckoff.
Each runs seeds 42/64/128/256/512; scored with top_half (25 highest per day = 1) and natural (score > 0),
per seed and for the 5-seed mean score ("ensemble"). Scored with supplied prices: report only.
Per-row scores go to results/jianxuan_stage8_phase1_combo_v1/scores.csv.gz.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import prediction_features, training_features
from members.jianxuan.final.model import CONFIGS, intraday_returns, top_half_by_day
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from members.jianxuan.stage8.s8_b_twse_groups import GROUPS, twse_features
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS
from shared.submission import load_submission_template

DATA, UPDATE, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new", PROJECT_ROOT / "data_finmind"
TEMPLATE = PROJECT_ROOT / "sample_submission.csv"
OUTPUT = PROJECT_ROOT / "results/jianxuan_stage8_phase1_combo_v1"
SBL = GROUPS["sbl"]
RETAIL = replace(CONFIGS["alpha__top_half"], extra=CONFIGS["alpha__top_half"].extra + MARGIN + DAYTRADE)
VARIANTS = {"retail": RETAIL,
            "retail_sbl": replace(RETAIL, extra=RETAIL.extra + SBL),
            "retail_wyckoff": replace(RETAIL, extra=RETAIL.extra + WYCKOFF),
            "retail_sbl_wyckoff": replace(RETAIL, extra=RETAIL.extra + SBL + WYCKOFF)}


def add_new(features: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    return (features.merge(retail_features(market, FINMIND), on=KEYS, how="left", validate="one_to_one")
            .merge(twse_features(market, FINMIND)[KEYS + list(SBL)], on=KEYS, how="left", validate="one_to_one")
            .merge(wyckoff_features(market), on=KEYS, how="left", validate="one_to_one"))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    market, train_features = training_features(DATA)
    live_market, _, target_ids = load_inputs(DATA, UPDATE)
    train_features = add_new(train_features, market)
    pred_features = add_new(prediction_features(DATA, UPDATE, TEMPLATE), live_market)
    ids, dates = load_submission_template(TEMPLATE, target_ids)
    keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    rows = join_features(keys, pred_features, KEYS)
    new = list(MARGIN + DAYTRADE + SBL + WYCKOFF)
    print(f"Phase 1 新特徵缺值比例（各欄最大）：{rows[new].isna().mean().max():.4f}", flush=True)
    train = join_features(market.loc[market["date"].between("2020-01-01", "2025-12-31")], train_features,
                          KEYS + ["etl:adj_open", "etl:adj_close"])
    scored = rows[KEYS].merge(live_market.assign(r=intraday_returns(live_market))[KEYS + ["r"]], on=KEYS, how="left")
    if scored["r"].isna().any():
        raise ValueError("Phase 1 rows without prices")
    r = scored["r"].to_numpy()
    rule = {"top_half": lambda s: top_half_by_day(rows["date"], s), "natural": lambda s: (s > 0).astype(int)}
    phase1 = lambda pred: float(((2 * pred - 1) * r).mean())

    results = []
    for name, config in VARIANTS.items():
        per_seed = []
        for seed in E1_SEEDS:
            s = fit_scores(train, rows, seed, config)(rows)
            per_seed.append(s)
            scored[f"{name}_{seed}"] = s
            line = {k: phase1(f(s)) for k, f in rule.items()}
            results.append({"variant": name, "seed": seed, **line})
            print(f"{name:20s} seed {seed:3d}: top_half {line['top_half']:+.6f}  natural {line['natural']:+.6f}", flush=True)
        ens = np.mean(per_seed, axis=0)
        scored[f"{name}_ensemble"] = ens
        results.append({"variant": name, "seed": "ensemble", **{k: phase1(f(ens)) for k, f in rule.items()}})

    table = pd.DataFrame(results)
    OUTPUT.mkdir(parents=True)
    scored.to_csv(OUTPUT / "scores.csv.gz", index=False)
    table.to_csv(OUTPUT / "phase1_scores.csv", index=False)
    summary = []
    for name in VARIANTS:
        t = table.loc[table["variant"] == name]
        seeds, ens = t.loc[t["seed"] != "ensemble"], t.loc[t["seed"] == "ensemble"].iloc[0]
        for k in rule:
            summary.append({"variant": name, "rule": k, "seed42": float(seeds.loc[seeds["seed"] == 42, k].iloc[0]),
                            "seed_mean": float(seeds[k].mean()), "seed_min": float(seeds[k].min()),
                            "seed_max": float(seeds[k].max()), "ensemble": float(ens[k])})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps({"variants": {k: list(v.extra) for k, v in VARIANTS.items()},
                                                     "summary": summary.to_dict(orient="records")}, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:+.6f}".format):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
