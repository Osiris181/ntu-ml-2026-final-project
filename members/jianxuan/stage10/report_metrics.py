"""Describe saved out-of-fold strategies without fitting or selecting models."""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.stage10.eval_cv import ARMS, E1_SEEDS, ROOT, YEARS, load_parts

KEYS = ["fold", "date", "stock_id"]
EXTRA_SOURCES = (
    ("ridge_alpha", "results/jianxuan_stage4_2_v1/validation_predictions.csv.gz", "score", (42,), 0.0),
    ("lstm_e12", "members/zhenci/e12/outputs/validation_predictions.csv", "p_lstm", (42,), 0.5),
    ("lgbm_a", "results/jianxuan_stage9_cv_v1/preds/lgbm_a.csv.gz", "score", E1_SEEDS, 0.0),
)


def saved_extra(path: Path, column: str, seeds: tuple[int, ...], offset: float,
                expected: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])
    if "seed" not in frame:
        if seeds != (42,):
            raise ValueError(f"Missing seed column: {path}")
        frame["seed"] = 42
    if frame.duplicated([*KEYS, "seed"]).any() or frame[[*KEYS, "seed", column]].isna().any().any():
        raise ValueError(f"Invalid or duplicate saved keys/scores: {path}")
    if set(frame["seed"]) != set(seeds) or set(frame["fold"]) != set(YEARS):
        raise ValueError(f"Unexpected saved fold/seed schedule: {path}")
    expected_keys = expected[KEYS].sort_values(KEYS).reset_index(drop=True)
    for seed in seeds:
        actual = frame.loc[frame["seed"].eq(seed), KEYS].sort_values(KEYS).reset_index(drop=True)
        if not actual.equals(expected_keys):
            raise ValueError(f"Saved model differs from shared CV evaluation keys: {path}, seed {seed}")
    values = frame[column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (offset == 0.5 and ((values < 0) | (values > 1)).any()):
        raise ValueError(f"Invalid saved score values: {path}")
    frame["score"] = values - offset
    return frame.groupby(KEYS, as_index=False)["score"].mean().merge(
        expected, on=KEYS, validate="one_to_one")


def describe(daily: pd.DataFrame) -> dict:
    values = daily["daily_contribution"].to_numpy()
    market = daily["top50_intraday_market_proxy"].to_numpy()
    cumulative = np.r_[0.0, np.cumsum(values)]
    variance = np.mean((market - market.mean()) ** 2)
    beta = np.mean((values - values.mean()) * (market - market.mean())) / variance if variance > 0 else np.nan
    return {
        "n_days": len(daily), "n_stock_days": int(daily["n_stock_days"].sum()),
        "daily_mean": float(values.mean()), "daily_std_sample": float(values.std(ddof=1)),
        "cumulative_contribution": float(values.sum()),
        "cumulative_max_drawdown_from_zero": float(np.max(np.maximum.accumulate(cumulative) - cumulative)),
        "daily_win_rate": float(np.mean(values > 0)),
        "stock_day_hit_rate": float(daily["n_correct"].sum() / daily["n_stock_days"].sum()),
        "official_row_weighted_score": float(daily["contribution_sum"].sum() / daily["n_stock_days"].sum()),
        "beta_to_top50_intraday_market_proxy": float(beta),
    }


def timing_rows(parts: Path) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        for seed in E1_SEEDS:
            path = parts / f"{year}_{seed}.json"
            metadata = json.loads(path.read_text())
            for arm, times in metadata.get("times", {}).items():
                rows.append({"fold": year, "seed": seed, "arm": arm,
                             "scope": "saved_fit_and_predict", **times, "source": str(path.relative_to(ROOT))})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cv-dir", type=Path, default=ROOT / "results/jianxuan_stage10_cv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/jianxuan_stage10_report")
    args = parser.parse_args()
    parts = args.cv_dir / "parts"
    saved = load_parts(parts, args.data_dir)
    expected = saved.loc[saved["seed"].eq(42), [*KEYS, "r"]].copy()
    averaged = saved.groupby(KEYS, as_index=False)[list(ARMS)].mean().merge(expected, on=KEYS, validate="one_to_one")
    strategies = {arm: (averaged[[*KEYS, "r", arm]].rename(columns={arm: "score"}), list(E1_SEEDS)) for arm in ARMS}
    sources = {arm: str(parts.relative_to(ROOT)) + "/{year}_{seed}.csv.gz" for arm in ARMS}
    for arm, relative, column, seeds, offset in EXTRA_SOURCES:
        strategies[arm] = (saved_extra(ROOT / relative, column, seeds, offset, expected), list(seeds))
        sources[arm] = relative
    daily_rows, metric_rows = [], []
    for arm, (frame, seeds) in strategies.items():
        predicted = frame["score"].to_numpy() > 0
        r = frame["r"].to_numpy()
        observations = frame[KEYS].assign(
            contribution=(2 * predicted.astype(int) - 1) * r,
            correct=predicted == (r > 0), market=r,
        )
        daily = observations.groupby(["fold", "date"], as_index=False).agg(
            daily_contribution=("contribution", "mean"), contribution_sum=("contribution", "sum"),
            n_stock_days=("contribution", "size"), n_correct=("correct", "sum"),
            top50_intraday_market_proxy=("market", "mean"),
        ).sort_values("date")
        daily.insert(0, "arm", arm)
        daily_rows.append(daily)
        for period in (*YEARS, "2023_2025_all_days"):
            section = daily if period == "2023_2025_all_days" else daily.loc[daily["fold"].eq(period)]
            metric_rows.append({"arm": arm, "period": period, "n_saved_seeds": len(seeds),
                                "saved_seeds": ",".join(map(str, seeds)), "source": sources[arm], **describe(section)})
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(metric_rows)
    table.to_csv(args.output / "risk_metrics.csv", index=False)
    pd.concat(daily_rows, ignore_index=True).to_csv(args.output / "daily_contributions.csv", index=False)
    timing_rows(parts).to_csv(args.output / "saved_timing.csv", index=False)
    paths = sorted(parts.glob("*.csv.gz")) + [ROOT / p for _, p, _, _, _ in EXTRA_SOURCES]
    manifest = {
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "prediction_rule": "Average saved continuous scores over available seeds, then score > 0. LSTM uses p_lstm - 0.5. Ridge and LSTM have only saved seed42; no synthetic seed copies.",
        "daily_mean_std": "Each available trading date equal weighted; std uses ddof=1. All-days period concatenates 2023, 2024, 2025 chronologically, without resetting cumulative path.",
        "drawdown": "Positive magnitude of peak-to-trough decline in cumulative sum of daily mean contributions, including initial zero. Additive contribution units, not compounded portfolio NAV.",
        "wins_hits": "Daily contribution >0 is a daily win. Stock-day hit compares predicted_y to r>0. Zero outcomes are class0; zero daily contribution is not a daily win.",
        "beta": "Covariance of daily strategy contribution and same-date actual available Top50 equal-weight intraday return, divided by proxy variance, with intercept. This is not TAIEX beta.",
        "timing": "Only timings recorded in part JSON times are copied. Reused controls and combination overhead are not assigned invented durations. These historical fits used their original worker counts.",
        "scope": "Saved 2023-2025 CV description only; different feature sets/training recipes are not a controlled algorithm comparison. No refitting or parameter selection.",
    }
    (args.output / "definitions.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(table.loc[table["period"].eq("2023_2025_all_days")].to_string(index=False))


if __name__ == "__main__":
    main()
