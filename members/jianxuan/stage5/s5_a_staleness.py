"""Stage 5-A: how much does a year-old model lose? (a MEASUREMENT; no model is changed)

    uv run python -m members.jianxuan.stage5.s5_a_staleness             # about 15 min -> results/jianxuan_stage5_a_v1/

Question: the frozen models are trained through 2025-12-31 and used in Nov-Dec 2026. The course
slides recommend rolling updates under concept drift. Is refitting on later data worth proposing?
For each validation year Y (the same 50-stock rows and scorer as the locked folds):
  fresh      train 2020 .. Y-1          (the recorded CV; not refit here)
  stale_1y   train 2020 .. Y-2          one year older, and one year less data
  same_size  train 2021 .. Y-1          as many years as stale_1y, but recent
     (for Y = 2023: stale_1y = 2020-2021, same_size = 2021-2022)
fresh - stale_1y      = total cost of deploying a model that is one year older.
same_size - stale_1y  = the part due to recency alone (equal amount of data).
fresh - same_size     = the part due to having one more (old) year of data.
Both frozen configurations, 5 seeds. Also, from the saved fresh validation scores: the score by
quarter of the validation year (0-3, 3-6, 6-9, 9-12 months after the training end).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, fit, intraday_returns, top_half_by_day
from members.jianxuan.stage1.common import YEARS, print_table, standard_table
from shared.data_loader import KEYS, load_metadata
from shared.evaluation import evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market

BEST_ROOT = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2"
FRESH_SCORES = PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz"


def windows(year: int) -> dict[str, tuple[str, str]]:
    return {"stale_1y": ("2020-01-01", f"{year - 2}-12-31"), "same_size": ("2021-01-01", f"{year - 1}-12-31")}


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    rows, base = [], []
    for fold in FOLDS:
        _, valid_rows = split_market(market, target_ids, fold)
        valid = join_features(valid_rows, features, KEYS)
        r = intraday_returns(valid_rows)
        base.append({"fold": fold.name, "all_1": r.mean(), "all_0": -r.mean()})
        for arm, (start, end) in windows(int(fold.name)).items():
            train_rows = market.loc[market["date"].between(start, end)].sort_values(KEYS[::-1]).reset_index(drop=True)
            if train_rows["date"].max() >= valid_rows["date"].min():
                raise ValueError("Temporal inversion")
            train = join_features(train_rows, features, KEYS + ["etl:adj_open", "etl:adj_close"])
            for config_id in CONFIGS:
                for seed in E1_SEEDS:
                    pred = fit(train, seed, config_id).predict(valid)
                    result = evaluate_predictions(valid_rows, valid[KEYS].assign(predicted_y=pred))
                    rows.append({"config_id": config_id, "arm": arm, "fold": fold.name, "seed": seed,
                                 "train_start": start, "train_end": end, "n_train": len(train),
                                 "pred1_ratio": pred.mean(), **result})
                    print(f"{fold.name} {arm:9s} {config_id:20s} seed {seed:3d}: {result['official_score']:+.6f}", flush=True)
    metrics = pd.DataFrame(rows)
    base = pd.DataFrame(base)

    table_rows, paired = [], {}
    for config_id in CONFIGS:
        fresh = pd.read_csv(BEST_ROOT / config_id / "fold_metrics.csv").astype({"fold": str})
        table_rows.append((f"{config_id}  fresh (2020..Y-1)", fresh, "recorded CV"))
        arms = {"fresh": fresh.set_index(["fold", "seed"])["official_score"]}
        for arm, label in (("same_size", "same size, recent (2021..Y-1)"), ("stale_1y", "one year stale (2020..Y-2)")):
            m = metrics.loc[(metrics["config_id"] == config_id) & (metrics["arm"] == arm)]
            table_rows.append((f"{config_id}  {label}", m, "measurement"))
            arms[arm] = m.set_index(["fold", "seed"])["official_score"]
        paired[config_id] = {}
        for a, b in (("fresh", "stale_1y"), ("same_size", "stale_1y"), ("fresh", "same_size")):
            d = arms[a] - arms[b].reindex(arms[a].index)
            paired[config_id][f"{a}_minus_{b}"] = {"mean": float(d.groupby("fold").mean().mean()), "wins": int((d > 0).sum()),
                                                   "n": len(d), "by_year": d.groupby("fold").mean().round(6).to_dict()}
    table = standard_table(table_rows, base)

    # Decay inside the validation year of the FRESH models (quarter = months since the training end).
    s = pd.read_csv(FRESH_SCORES, dtype={"stock_id": str}, parse_dates=["date"])
    s = s.merge(market.assign(r=intraday_returns(market))[KEYS + ["r"]], on=KEYS).sort_values(["fold", "seed", "date", "stock_id"])
    quarter = {}
    for col, config_id in (("regressor", "regressor__top_half"), ("alpha", "alpha__top_half")):
        pick = np.concatenate([top_half_by_day(p["date"], p[col]) for _, p in s.groupby(["fold", "seed"], sort=False)])
        c = pd.Series((2 * pick - 1) * s["r"].to_numpy())
        q = c.groupby([s["fold"].to_numpy(), s["date"].dt.quarter.to_numpy()]).mean().unstack()
        q.loc["mean"] = q.mean()
        quarter[config_id] = q
    all1 = s.loc[s["seed"] == 42].groupby([s["fold"], s["date"].dt.quarter])["r"].mean().unstack()

    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    pd.concat(quarter, names=["config_id", "fold"]).to_csv(output / "fresh_score_by_quarter.csv")
    (output / "summary.json").write_text(json.dumps({"paired": paired}, indent=2) + "\n")
    print_table(table)
    print("\npaired differences (mean of year means; wins out of 15):\n", json.dumps(paired, indent=1))
    for config_id, q in quarter.items():
        print(f"\n{config_id}: fresh-model score x 1e6 by quarter of the validation year\n", (q * 1e6).round(0).to_string())
    print("\nAll-1 x 1e6 by quarter\n", (all1 * 1e6).round(0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage5_a_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
