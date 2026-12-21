"""Random Forest E7: emphasize recent training data (recency weighting / rolling windows).

    uv run python -m members.jianxuan.e7.train_e7          # about 12 min on 8 cores

Motivation: Lecture 16 (sampling bias, "match test scenario as much as possible ... training:
emphasize later examples") and the SDAI slides on concept drift. Arms, all fixed before running:

- control      : E2 regressor, equal weights (paired reference)
- decay_hl1y   : sample weight 0.5 ** (age / 1 year), age = last training date - row date
- decay_hl2y   : same with a two-year half-life
- window_2y    : only training rows from the last 2 years of the fold
- window_3y    : only training rows from the last 3 years (identical to control in fold 2023)

Weights are normalized to mean 1 and computed from training dates only. Rolling windows use the
fold's fitted preprocessing (training rows only; tree splits are unaffected by scaling) and their
own 1st/99th-percentile target clip. Each arm is scored with `gt_0` and the E4 `top_half` rule.
Same folds, seeds, keys and scorer as E1-E6. The holdout is never read.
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
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.e2.train_e2 import E1_PARAMS, join_rows
from members.jianxuan.e3.train_e3 import FoldContext, build_features
from members.jianxuan.e4.train_e4 import top_half_by_day
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market

MEMBER, MODEL = "龔建瑄", "RandomForest"
YEAR = pd.Timedelta(days=365.25)
ARMS = {
    "control": None,
    "decay_hl1y": ("decay", 1.0),
    "decay_hl2y": ("decay", 2.0),
    "window_2y": ("window", 2.0),
    "window_3y": ("window", 3.0),
}


def recency_weights(dates: pd.Series, kind: str | None, years: float | None) -> np.ndarray:
    """Per-row training weights (mean 1 over kept rows; 0 = row dropped). Uses training dates only."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if kind is None:
        return np.ones(len(dates))
    age = (dates.max() - dates) / YEAR
    if kind == "decay":
        w = np.power(0.5, age.to_numpy() / years)
    elif kind == "window":
        w = (age < years).to_numpy(dtype=float)
    else:
        raise ValueError(kind)
    return w / w[w > 0].mean()


def fit_weighted(x_tr, returns, weights, x_va, seed):
    keep = weights > 0
    low, high = np.quantile(returns[keep], [0.01, 0.99])            # clip from the rows actually used
    model = RandomForestRegressor(**E1_PARAMS, random_state=seed)
    model.fit(x_tr[keep], np.clip(returns[keep], low, high), sample_weight=weights[keep])
    return model.predict(x_va)


def run(data_dir: Path, f0_path: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features, daily = build_features(data_dir, f0_path, market)
    output_dir.mkdir(parents=True)

    metric_rows, extra_rows = [], []
    scores: dict[str, dict[int, dict[str, float]]] = {}
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        ctx = FoldContext(join_rows(train_rows, features, include_label=True),
                          join_rows(valid_rows, features, include_label=False), daily)
        x_tr, x_va = ctx.matrix(())
        for arm, spec in ARMS.items():
            kind, years = spec if spec else (None, None)
            weights = recency_weights(ctx.train["date"], kind, years)
            for seed in E1_SEEDS:
                start = time.perf_counter()
                r_hat = fit_weighted(x_tr, ctx.returns, weights, x_va, seed)
                seconds = time.perf_counter() - start
                decisions = {f"{arm}__gt_0": (r_hat > 0).astype(int),
                             f"{arm}__top_half": top_half_by_day(ctx.valid["date"], r_hat)}
                for config_id, predicted in decisions.items():
                    result = evaluate_predictions(valid_rows, ctx.valid[KEYS].assign(predicted_y=predicted))
                    scores.setdefault(config_id, {}).setdefault(seed, {})[fold.name] = result["official_score"]
                    metric_rows.append({"member": MEMBER, "model": MODEL, "experiment": "E7", "config_id": config_id,
                                        "fold": fold.name, "seed": seed, **result,
                                        "train_seconds": seconds, "predict_seconds": float("nan")})
                    extra_rows.append({"config_id": config_id, "fold": fold.name, "seed": seed,
                                       "pred_pos_rate": float(predicted.mean()),
                                       "rows_used": int((weights > 0).sum()),
                                       "effective_rows": float(weights.sum() ** 2 / (weights ** 2).sum())})
                print(f"{fold.name} {arm:11s} seed {seed:3d} ({seconds:3.0f}s): "
                      + ", ".join(f"{c}={scores[c][seed][fold.name]:+.6f}" for c in decisions), flush=True)

    metrics = pd.DataFrame(metric_rows, columns=METRIC_FIELDS)
    extra = pd.DataFrame(extra_rows)
    metrics.merge(extra, on=["config_id", "fold", "seed"]).to_csv(output_dir / "fold_metrics.csv", index=False)
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        ref = scores["control__" + config_id.split("__")[1]]
        diffs = [by_seed[sd][f.name] - ref[sd][f.name] for sd in E1_SEEDS for f in FOLDS]
        rows = extra[extra.config_id == config_id]
        table.append({
            "config_id": config_id, "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
            **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
            "pred_pos_rate": float(rows["pred_pos_rate"].mean()),
            "mean_effective_rows": float(rows["effective_rows"].mean()),
            "delta_vs_control_same_rule": float(np.mean(diffs)),
            "wins_vs_control_of_15": int(sum(d > 0 for d in diffs)),
        })
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)
    summary = {
        "member": MEMBER, "model": MODEL, "experiment": "E7", "version": output_dir.name,
        "base_params": E1_PARAMS, "arms": {k: v for k, v in ARMS.items()},
        "comparison": table.to_dict(orient="records"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=str)
        file.write("\n")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:+.6f}"))
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--f0-path", type=Path, default=PROJECT_ROOT / "data/processed/f0.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e7_v1")
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.output_dir)
