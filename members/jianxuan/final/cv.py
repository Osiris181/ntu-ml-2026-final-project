"""Reproduce the CV score of each frozen configuration (3 expanding folds x 5 seeds).

    uv run python -m members.jianxuan.final.cv                              # both, about 12 min on 8 cores
    uv run python -m members.jianxuan.final.cv --configs alpha__top_half

Expected (identical to results/jianxuan_rf_e4_v1):
  regressor__top_half  0.000785   (2023 0.000442, 2024 0.000992, 2025 0.000921)
  alpha__top_half      0.000812   (2023 0.000320, 2024 0.001301, 2025 0.000815)
Features are rebuilt from the original data with the shared F0 builder. The Jan-May 2026 holdout
is never read.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import sklearn

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, DECISION_RULE, RF_PARAMS, config_state, fit
from shared.data_loader import KEYS, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market


def join_features(rows: pd.DataFrame, features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    joined = rows.loc[:, columns].merge(features, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Missing feature rows for {(joined['_merge'] != 'both').sum()} keys")
    return joined.drop(columns="_merge").sort_values(["date", "stock_id"]).reset_index(drop=True)


def run(data_dir: Path, output_root: Path, configs: list[str]) -> dict:
    targets = {c: output_root / c for c in configs}
    for path in targets.values():
        if path.exists():
            raise FileExistsError(f"Choose a new output directory: {path}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)

    rows = {c: [] for c in configs}
    scores = {c: {} for c in configs}
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        train = join_features(train_rows, features, KEYS + ["etl:adj_open", "etl:adj_close"])
        valid = join_features(valid_rows, features, KEYS)          # no prices or labels
        for config_id in configs:
            for seed in E1_SEEDS:
                start = time.perf_counter()
                predicted = fit(train, seed, config_id).predict(valid)
                seconds = time.perf_counter() - start
                result = evaluate_predictions(valid_rows, valid[KEYS].assign(predicted_y=predicted))
                scores[config_id].setdefault(seed, {})[fold.name] = result["official_score"]
                rows[config_id].append({"member": "龔建瑄", "model": "RandomForest", "experiment": "E2",
                                        "config_id": config_id, "fold": fold.name, "seed": seed, **result,
                                        "train_seconds": seconds, "predict_seconds": float("nan")})
                print(f"{fold.name} {config_id:20s} seed {seed:3d}: {result['official_score']:+.6f} ({seconds:.0f}s)",
                      flush=True)

    summaries = {}
    for config_id, out in targets.items():
        out.mkdir(parents=True)
        pd.DataFrame(rows[config_id], columns=METRIC_FIELDS).to_csv(out / "fold_metrics.csv", index=False)
        s = e1_seed_summary(scores[config_id])
        summaries[config_id] = {
            "config_id": config_id, "config": config_state(config_id), "rf_params": RF_PARAMS,
            "decision_rule": DECISION_RULE,
            "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
            "by_fold": {f.name: float(np.mean([scores[config_id][sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
            "seed_summary": s,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        }
        (out / "summary.json").write_text(json.dumps(summaries[config_id], ensure_ascii=False, indent=2,
                                                     default=str) + "\n", encoding="utf-8")
        print(f"{config_id}: mean CV {summaries[config_id]['mean_cv']:+.6f} {summaries[config_id]['by_fold']} -> {out}")
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    run(args.data_dir, args.output_root, args.configs)
