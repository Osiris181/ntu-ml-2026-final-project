"""A0 historical Stage9 base/futures natural replay and local-source coverage audit."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
import time

import numpy as np
import pandas as pd

from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage9.common9 import SPECS, build_features, fit_predict, FUTURES
from members.jianxuan.stage10.guard_cv import production_busy
from shared.splits import E1_SEEDS

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/jianxuan_stage11_literature"
KEY = ["date", "stock_id", "seed"]


def idle():
    while production_busy():
        time.sleep(1)


def coverage(market, glob, targets, futures_path=None, destination=OUT):
    path = futures_path or ROOT / "data_finmind/futures.csv"
    raw = pd.read_csv(path, dtype={"stock_id": str, "contract_date": str}, parse_dates=["date"])
    available = raw.loc[(raw.volume > 0) | (raw.open_interest > 0)]
    summary = raw.groupby("trading_session").agg(rows=("date", "size"), start=("date", "min"),
                                                end=("date", "max"), n_stocks=("stock_id", "nunique"))
    summary.to_csv(destination / "futures_source_summary.csv")
    keys = market[["date", "stock_id"]].sort_values(["stock_id", "date"]).copy()
    keys["source_date"] = keys.groupby("stock_id").date.shift(1)
    day = available.loc[available.trading_session.eq("position"), ["date", "stock_id"]].drop_duplicates()
    night = available.loc[available.trading_session.eq("after_market"), ["date", "stock_id"]].drop_duplicates()
    keys = keys.merge(day.rename(columns={"date": "source_date"}).assign(day_available=True),
                      on=["source_date", "stock_id"], how="left", validate="many_to_one")
    keys = keys.merge(night.assign(night_available=True), on=["date", "stock_id"], how="left", validate="one_to_one")
    keys["target"] = keys.stock_id.isin(targets)
    audit = []
    phase = set(pd.to_datetime(pd.read_csv(ROOT / "sample_submission.csv", nrows=0).columns[1:]))
    for date, group in keys.groupby("date"):
        periods = []
        if date.year in (2023, 2024, 2025):
            periods.append(str(date.year))
        if date in phase:
            periods.append("phase1")
        if pd.Timestamp("2026-09-01") <= date <= pd.Timestamp("2026-11-18"):
            periods.append("historical_live")
        if pd.Timestamp("2026-11-16") <= date <= pd.Timestamp("2026-11-27"):
            periods.append("recent")
        for period in periods:
          for scope, selected in (("universe", group), ("target50", group.loc[group.target])):
            audit.append(dict(period=period, date=date, scope=scope, n_rows=len(selected),
                              prior_stock_session_min=selected.source_date.min(),
                              prior_stock_session_max=selected.source_date.max(),
                              day_available=int(selected.day_available.eq(True).sum()),
                              night_available=int(selected.night_available.eq(True).sum())))
    pd.DataFrame(audit).to_csv(destination / "futures_daily_coverage.csv", index=False)
    pd.DataFrame(audit).groupby(["period", "scope"], as_index=False).agg(
        n_dates=("date", "nunique"), rows=("n_rows", "sum"), day_available=("day_available", "sum"),
        night_available=("night_available", "sum")).to_csv(destination / "futures_period_coverage.csv", index=False)
    tx = glob[["date", "TX_OI"]].copy()
    tx = tx.loc[tx.TX_OI.notna() & tx.TX_OI.ne(-1)].sort_values("date").rename(columns={"date": "source_date"})
    dates = pd.DataFrame({"date": sorted(market.date.unique())})
    aligned = pd.merge_asof(dates, tx, left_on="date", right_on="source_date", allow_exact_matches=False,
                            direction="backward", tolerance=pd.Timedelta(days=5))
    aligned["source_age_calendar_days"] = (aligned.date - aligned.source_date).dt.days
    aligned.to_csv(destination / "tx_oi_strict_prior_coverage.csv", index=False)
    source_paths = [path, ROOT / "data/global/global_data.csv", ROOT / "data_new/global/global_data.csv"]
    sources = {str(p.relative_to(ROOT)): dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
               filesystem_mtime_utc=pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").isoformat()) for p in source_paths}
    (destination / "source_timing.json").write_text(json.dumps(dict(sources=sources,
        warning="Files provide observation dates, not verified publication/retrieval timestamps. Filesystem mtime is not publication evidence. Night-session same-date interpretation is inherited, not independently verified.",
        futures_day_last_date=str(raw.loc[raw.trading_session.eq("position"), "date"].max().date()),
        november27_day_source_required="2026-11-26", november27_day_source_present=bool(raw.date.eq(pd.Timestamp("2026-11-26")).any())), indent=2)+"\n")


def main(output=OUT, n_jobs=7):
    output.mkdir(parents=True, exist_ok=True)
    market, glob, targets = load_inputs(ROOT / "data", ROOT / "data_new")
    coverage(market, glob, targets, destination=output)
    features = build_features(market, glob, {"futures"})
    full = features.merge(market[["date", "stock_id", "etl:adj_open", "etl:adj_close"]],
                          on=["date", "stock_id"], validate="one_to_one")
    train = full.loc[full.date.le("2026-08-31")]
    test = full.loc[full.date.between("2026-09-01", "2026-11-18") & full.stock_id.isin(targets)]
    basepath = ROOT / "results/jianxuan_stage9_live_v1/scores/base.csv.gz"
    base = pd.read_csv(basepath, dtype={"stock_id": str}, parse_dates=["date"])
    expected = test[["date", "stock_id"]].merge(pd.DataFrame({"seed": E1_SEEDS}), how="cross")
    if base.duplicated(KEY).any() or not pd.MultiIndex.from_frame(base[KEY]).sort_values().equals(pd.MultiIndex.from_frame(expected[KEY]).sort_values()):
        raise ValueError("Historical cached base manifest differs from exact Sep1-Nov18 target keys")
    if test.date.nunique() != 52 or len(test) != 2600:
        raise ValueError("Expected original 52 dates x 50 targets")
    reference = pd.read_csv(ROOT / "results/jianxuan_stage8_live_v1/scores.csv.gz", dtype={"stock_id": str}, parse_dates=["date"])
    reference = reference.loc[reference.name.eq("8 + 融資融券/當沖 [α 法人 t-1]")]
    if reference.duplicated(KEY).any():
        raise ValueError("Duplicate Stage8 base keys")
    paired = base.merge(reference[KEY+["score"]], on=KEY, suffixes=("", "_stage8"), validate="one_to_one")
    if len(paired) != len(base) or not np.allclose(paired.score, paired.score_stage8, rtol=0, atol=1e-12):
        raise ValueError("Stage8 historical base parity failed")
    parts = output / "a0_parts"
    parts.mkdir(exist_ok=True)
    for seed in E1_SEEDS:
        path = parts / f"futures_{seed}.csv.gz"
        if path.exists():
            continue
        idle()
        started = time.monotonic()
        spec = SPECS["futures"]
        from dataclasses import replace
        score = fit_predict(replace(spec, params=spec.params | {"n_jobs": n_jobs}), train, test, seed)
        test[["date", "stock_id"]].assign(seed=seed, score=score).to_csv(path, index=False)
        print(f"A0 futures seed {seed} done in {time.monotonic()-started:.1f}s", flush=True)
    frames = {"base": base, "futures": pd.concat([pd.read_csv(parts / f"futures_{s}.csv.gz", dtype={"stock_id": str}, parse_dates=["date"]) for s in E1_SEEDS])}
    returns = test[["date", "stock_id"]].assign(r=(test["etl:adj_close"]-test["etl:adj_open"])/test["etl:adj_open"])
    daily = []
    for name, frame in frames.items():
        joined = frame.merge(returns, on=["date", "stock_id"], validate="many_to_one")
        joined["contribution"] = (2 * joined.score.gt(0).astype(int)-1) * joined.r
        d = joined.groupby(["seed", "date"]).contribution.mean().groupby("date").mean()
        from members.jianxuan.stage9.s9_live import daily_scores
        original, _ = daily_scores(joined, "natural")
        np.testing.assert_allclose(d, original.reindex(d.index), rtol=0, atol=1e-15)
        d = original
        daily.append(d.rename(name))
    daily = pd.concat(daily, axis=1)
    diff = (daily.futures-daily.base).to_numpy()
    rng = np.random.default_rng(42)
    indices = (rng.integers(len(diff), size=(10000, (len(diff)+4)//5, 1))+np.arange(5)) % len(diff)
    indices = indices.reshape(10000, -1)[:, :len(diff)]
    totals = diff[indices].sum(axis=1)
    daily["paired_diff"] = diff
    daily.to_csv(output / "a0_daily.csv")
    result = dict(train_end="2026-08-31", prediction_start=str(test.date.min().date()), prediction_end=str(test.date.max().date()),
                  sessions=len(daily), stock_days=len(test), seed_policy="threshold each seed >0, then average contributions, original s9_live natural rule",
                  base_total=float(daily.base.sum()), futures_total=float(daily.futures.sum()),
                  paired_total_diff=float(diff.sum()), paired_mean_diff=float(diff.mean()),
                  paired_block_total_se=float(totals.std(ddof=1)), paired_block_mean_se=float(totals.std(ddof=1)/len(diff)),
                  block_sessions=5, bootstrap_B=10000, bootstrap_seed=42,
                  base_stage8_max_abs_diff=float((paired.score-paired.score_stage8).abs().max()),
                  direct_s9_live_daily_scores_verified=True,
                  source_warning="Retrospective refit using current local source snapshots; no historical retrieval/publication timestamps. No top_half applied.")
    (output / "a0_summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)


def acquire():
    folder = OUT / "inputs"
    raw_folder = folder / "raw_futures"
    raw_folder.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(ROOT / "data_finmind/futures.csv", dtype={"stock_id": str, "contract_date": str})
    mapping = original[["stock_id", "futures_id"]].drop_duplicates()
    if len(mapping) != 92 or mapping.stock_id.duplicated().any():
        raise ValueError("Expected archived one-to-one 92-contract mapping")
    frames, records = [], []
    for i, row in enumerate(mapping.itertuples(index=False), 1):
        path = raw_folder / f"{row.futures_id}.json"
        query = urllib.parse.urlencode(dict(dataset="TaiwanFuturesDaily", data_id=row.futures_id,
                                            start_date="2026-11-20", end_date="2026-11-26"))
        url = "https://api.finmindtrade.com/api/v4/data?" + query
        timestamp = pd.Timestamp.now(tz="UTC").isoformat()
        if not path.exists():
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read()
            body = json.loads(payload)
            if body.get("status") != 200:
                raise RuntimeError(f"FinMind {row.futures_id}: {body.get('msg')}")
            path.write_bytes(payload)
            (path.with_suffix(".meta.json")).write_text(json.dumps(dict(url=url, retrieved_at_utc=timestamp,
                publication_timestamp="not supplied", sha256=hashlib.sha256(payload).hexdigest()), indent=2)+"\n")
            time.sleep(0.3)
        body = json.loads(path.read_bytes())
        fresh = pd.DataFrame(body["data"])
        if not fresh.empty:
            fresh = fresh.loc[~fresh.contract_date.astype(str).str.contains("/")].assign(stock_id=row.stock_id)
            fresh["contract_date"] = fresh.contract_date.astype(str)
            frames.append(fresh[original.columns])
        records.append(dict(stock_id=row.stock_id, futures_id=row.futures_id, rows=len(fresh),
                            source=str(path.relative_to(ROOT))))
        if i % 10 == 0:
            print(f"futures acquisition {i}/92", flush=True)
    fresh = pd.concat(frames, ignore_index=True)
    merged = pd.concat([original, fresh], ignore_index=True)
    unique = ["date", "stock_id", "futures_id", "contract_date", "trading_session"]
    if merged.duplicated(unique).any():
        raise ValueError("Duplicate combined futures contract/session keys")
    merged.to_csv(folder / "futures.csv", index=False)
    pd.DataFrame(records).to_csv(folder / "futures_acquisition.csv", index=False)
    fresh.groupby(["date", "trading_session"]).agg(rows=("stock_id", "size"), stocks=("stock_id", "nunique")).to_csv(folder / "futures_new_coverage.csv")
    market, glob, targets = load_inputs(ROOT / "data", ROOT / "data_new")
    coverage(market, glob, targets, folder / "futures.csv", folder)
    print(f"Isolated merged futures saved: {folder / 'futures.csv'}", flush=True)


if __name__ == "__main__":
    acquire() if "--acquire" in sys.argv else main()
