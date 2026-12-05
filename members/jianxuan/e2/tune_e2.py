"""Random Forest E2 hyperparameter grid on F0 (Step 3 regularization).

Run from the repository root with:
    uv run python -m members.jianxuan.e2.tune_e2

Grid (27 configurations x 3 folds x 5 seeds = 405 fits), fixed before running:
    max_depth        in {4, 6, 8}
    min_samples_leaf in {50, 100, 200}
    max_features     in {"sqrt", 0.3, 0.5}
Every configuration is scored with both decision rules from train_e2.py
(p > 0.5 and p > training-fold up rate). Uses the shared F0 with stock_id
one-hot, like E1, so only the tree settings change.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.e2.features_e2 import E2Preprocessor
from members.jianxuan.e2.train_e2 import Arm, decide, fit_predict, join_rows
from shared.data_loader import load_market, load_metadata
from shared.evaluation import e1_seed_summary, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import E1_SEEDS, FOLDS, split_market

GRID = {
    "max_depth": (4, 6, 8),
    "min_samples_leaf": (50, 100, 200),
    "max_features": ("sqrt", 0.3, 0.5),
}


def run(data_dir: Path, f0_path: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    f0 = load_f0_dataset(f0_path)
    folds = []
    for fold in FOLDS:  # preprocessing does not depend on tree settings: fit once per fold
        train_rows, valid_rows = split_market(market, target_ids, fold)
        train = join_rows(train_rows, f0, include_label=True)
        valid = join_rows(valid_rows, f0, include_label=False)
        prep = E2Preprocessor()
        folds.append((fold, valid_rows, train, valid, prep.fit_transform(train), prep.transform(valid)))
    output_dir.mkdir(parents=True)

    rows, scores = [], {}
    combos = list(itertools.product(*GRID.values()))
    for i, values in enumerate(combos, 1):
        params = dict(zip(GRID, values))
        tag = "d{max_depth}_leaf{min_samples_leaf}_mf{max_features}".format(**params)
        arm = Arm(tag, "grid", params=params)
        start_all = time.perf_counter()
        for fold, valid_rows, train, valid, x_train, x_valid in folds:
            base_rate = float(train["y"].mean())
            for seed in E1_SEEDS:
                start = time.perf_counter()
                p_up, _ = fit_predict(arm, x_train, train, x_valid, seed)
                seconds = time.perf_counter() - start
                for rule, predicted in decide(arm, p_up, base_rate).items():
                    p = valid[["stock_id", "date"]].copy()
                    p["predicted_y"] = predicted
                    result = evaluate_predictions(valid_rows, p)
                    scores.setdefault(f"{tag}__{rule}", {}).setdefault(seed, {})[fold.name] = result["official_score"]
                    rows.append({"config_id": f"{tag}__{rule}", **params, "rule": rule, "fold": fold.name,
                                 "seed": seed, **result, "predicted_up": float(predicted.mean()),
                                 "train_seconds": seconds})
        print(f"[{i}/{len(combos)}] {tag}: " + ", ".join(
            f"{r}={e1_seed_summary(scores[f'{tag}__{r}'])['mean_cv_official_score']:+.6f}" for r in ("t050", "t_base")
        ) + f"  ({time.perf_counter() - start_all:.0f}s)", flush=True)

    fits = pd.DataFrame(rows)
    fits.to_csv(output_dir / "fold_metrics.csv", index=False)
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        sub = fits[fits.config_id == config_id]
        table.append({"config_id": config_id, "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
                      **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
                      "mean_predicted_up": float(sub["predicted_up"].mean())})
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump({"grid": {k: list(v) for k, v in GRID.items()}, "fixed": {"n_estimators": 300, "bootstrap": True},
                   "n_fits": len(combos) * len(FOLDS) * len(E1_SEEDS),
                   "total_train_seconds": float(fits.drop_duplicates(["config_id", "fold", "seed"])["train_seconds"].sum() / 2),
                   "comparison": table.to_dict(orient="records")}, file, ensure_ascii=False, indent=2, default=str)
    print(table.head(10).to_string(index=False, float_format=lambda v: f"{v:+.6f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--f0-path", type=Path, default=PROJECT_ROOT / "data/processed/f0.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e2_grid_v1")
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.output_dir)
