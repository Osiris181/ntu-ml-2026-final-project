"""Random Forest E2: test one change at a time against the E1 configuration.

Run from the repository root with:
    uv run python -m members.jianxuan.e2.train_e2                 # all arms
    uv run python -m members.jianxuan.e2.train_e2 --arms control balanced

Every arm uses the same three folds, five seeds, 50-stock evaluation keys,
and official scorer as E1. The Jan-May 2026 holdout and Phase 1 feedback are
never read. Results go to a new directory; nothing is overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from members.jianxuan.e2.features_e2 import DERIVED_FEATURES, KLINE_FEATURES, US_OVERNIGHT_FEATURES, VSA_FEATURES, E2Preprocessor, build_e2_features
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import E1_SEEDS, FOLDS, split_market

MEMBER = "龔建瑄"
MODEL = "RandomForest"
OPEN, CLOSE = "etl:adj_open", "etl:adj_close"

# Identical to members/jianxuan/e1/train_e1.py so the control reproduces E1.
E1_PARAMS = {
    "n_estimators": 300, "max_depth": None, "min_samples_leaf": 100,
    "max_features": "sqrt", "bootstrap": True, "n_jobs": -1,
}


@dataclass(frozen=True)
class Arm:
    name: str
    question: str
    kind: str = "classifier"            # classifier | regressor
    class_weight: str | None = None
    weight: str | None = None           # None | "abs_return"
    stock_mode: str = "onehot"
    extra: tuple[str, ...] = ()
    params: dict = field(default_factory=dict)


ARMS = (
    Arm("control", "E1 configuration rerun as the paired control"),
    Arm("balanced", "Step 1A: does treating up and down as equally frequent fix the bearish bias?",
        class_weight="balanced_subsample"),
    Arm("abs_return_weight", "Step 2: does weighting rows by |intraday return| align training with the score?",
        weight="abs_return"),
    Arm("regressor", "Step 2: does predicting the return itself (clipped) and calling up when > 0 work better?",
        kind="regressor"),
    Arm("no_stock_id", "Step 3: does removing the 100 stock_id one-hot columns help feature sampling?",
        stock_mode="drop"),
    Arm("code_prefix", "Step 3: does a two-digit code-prefix group work better than stock_id one-hot?",
        stock_mode="prefix"),
    Arm("derived_features", "Phase 2.2: do the eleven zero-cost derived features help?",
        extra=DERIVED_FEATURES),
    Arm("us_overnight", "Phase 2.1: do same-row (overnight) US features help beyond the stale F0 versions?",
        extra=US_OVERNIGHT_FEATURES),
    Arm("regressor_kline", "Does adding candlestick shadows, volume-spike shadow and 20-session high/low "
        "distance help the best arm (regressor)?", kind="regressor", extra=KLINE_FEATURES),
    Arm("regressor_vsa", "Do VSA volume-vs-candle features (churn_body, vsa_absorption) help the regressor?",
        kind="regressor", extra=VSA_FEATURES),
    Arm("regressor_kline_vsa", "Do VSA features add anything on top of regressor_kline?",
        kind="regressor", extra=KLINE_FEATURES + VSA_FEATURES),
)
# Step 1B (threshold moving) needs no new model: every classifier arm is scored
# with both rules below. The base-rate threshold is learned from training labels only.
RULES = ("t050", "t_base")


def join_rows(rows: pd.DataFrame, features: pd.DataFrame, *, include_label: bool) -> pd.DataFrame:
    columns = KEYS + (["y", OPEN, CLOSE] if include_label else [])
    joined = rows.loc[:, columns].merge(features, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Missing feature rows for {(joined['_merge'] != 'both').sum()} keys")
    return joined.drop(columns="_merge")


def fit_predict(arm: Arm, x_train: pd.DataFrame, train: pd.DataFrame, x_valid: pd.DataFrame, seed: int):
    params = {**E1_PARAMS, **arm.params, "random_state": seed}
    returns = ((train[CLOSE] - train[OPEN]) / train[OPEN]).to_numpy()
    if arm.kind == "regressor":
        low, high = np.quantile(returns, [0.01, 0.99])  # training-fold clip only
        model = RandomForestRegressor(**params)
        model.fit(x_train.to_numpy(), np.clip(returns, low, high))
        return model.predict(x_valid.to_numpy()), {"clip_low": float(low), "clip_high": float(high)}
    weight = None
    if arm.weight == "abs_return":
        weight = np.abs(returns)
        weight = weight / weight.mean()
    model = RandomForestClassifier(**params, class_weight=arm.class_weight)
    model.fit(x_train.to_numpy(), train["y"].to_numpy(), sample_weight=weight)
    up = list(model.classes_).index(1)
    return model.predict_proba(x_valid.to_numpy())[:, up], {}


def decide(arm: Arm, score: np.ndarray, base_rate: float) -> dict[str, np.ndarray]:
    if arm.kind == "regressor":
        return {"r_gt_0": (score > 0).astype(int)}
    return {"t050": (score > 0.5).astype(int), "t_base": (score > base_rate).astype(int)}


def trivial_baselines(market, target_ids) -> pd.DataFrame:
    rows = []
    for fold in FOLDS:
        _, valid = split_market(market, target_ids, fold)
        prev = market.sort_values(["stock_id", "date"]).copy()
        prev["prev_up"] = (prev[CLOSE] > prev[OPEN]).astype(int)
        prev["prev_up"] = prev.groupby("stock_id")["prev_up"].shift(1).fillna(0).astype(int)
        valid_prev = valid[KEYS].merge(prev[KEYS + ["prev_up"]], on=KEYS, how="left")
        for name, values in (("all_0", 0), ("all_1", 1), ("previous_day_direction", valid_prev["prev_up"].to_numpy())):
            p = valid[KEYS].copy()
            p["predicted_y"] = values
            rows.append({"baseline": name, "fold": fold.name, **evaluate_predictions(valid, p),
                         "predicted_up": float(np.mean(p["predicted_y"]))})
    return pd.DataFrame(rows)


def run(data_dir: Path, f0_path: Path, output_dir: Path, arm_names: list[str]) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    arms = [a for a in ARMS if a.name in arm_names]
    if {a.name for a in arms} != set(arm_names):
        raise ValueError(f"Unknown arms: {set(arm_names) - {a.name for a in ARMS}}")

    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features = build_e2_features(load_f0_dataset(f0_path), data_dir / "global/global_data.csv", market)
    output_dir.mkdir(parents=True)

    baselines = trivial_baselines(market, target_ids)
    baselines.to_csv(output_dir / "trivial_baselines.csv", index=False)
    metric_rows, extra_rows = [], []
    scores: dict[str, dict[int, dict[str, float]]] = {}

    for arm in arms:
        prediction_frames = []
        for fold in FOLDS:
            train_rows, valid_rows = split_market(market, target_ids, fold)
            train = join_rows(train_rows, features, include_label=True)
            valid = join_rows(valid_rows, features, include_label=False)
            prep = E2Preprocessor(arm.extra, arm.stock_mode)
            x_train = prep.fit_transform(train)
            x_valid = prep.transform(valid)
            if not x_train.columns.equals(x_valid.columns):
                raise ValueError("Training and validation columns differ")
            base_rate = float(train["y"].mean())
            for seed in E1_SEEDS:
                start = time.perf_counter()
                score, info = fit_predict(arm, x_train, train, x_valid, seed)
                seconds = time.perf_counter() - start
                if len(score) != len(valid) or not np.isfinite(score).all():
                    raise ValueError(f"Bad output for {arm.name} {fold.name} {seed}")
                frame = valid[KEYS].copy()
                frame["fold"], frame["seed"], frame["score"] = fold.name, seed, score
                prediction_frames.append(frame)
                for rule, predicted in decide(arm, score, base_rate).items():
                    config_id = f"{arm.name}__{rule}"
                    p = valid[KEYS].copy()
                    p["predicted_y"] = predicted
                    result = evaluate_predictions(valid_rows, p)
                    scores.setdefault(config_id, {}).setdefault(seed, {})[fold.name] = result["official_score"]
                    metric_rows.append({
                        "member": MEMBER, "model": MODEL, "experiment": "E2", "config_id": config_id,
                        "fold": fold.name, "seed": seed, **result,
                        "train_seconds": seconds, "predict_seconds": float("nan"),
                    })
                    extra_rows.append({"config_id": config_id, "fold": fold.name, "seed": seed,
                                       "predicted_up": float(predicted.mean()), "threshold_base_rate": base_rate,
                                       "n_columns": x_train.shape[1], **info})
                print(f"{arm.name:18s} {fold.name} seed {seed:3d}: "
                      + ", ".join(f"{r}={scores[f'{arm.name}__{r}'][seed][fold.name]:+.6f}" for r in decide(arm, score, base_rate))
                      + f"  ({seconds:.0f}s)", flush=True)
        pd.concat(prediction_frames).to_csv(output_dir / f"scores_{arm.name}.csv.gz", index=False)

    metrics = pd.DataFrame(metric_rows, columns=METRIC_FIELDS)
    extra = pd.DataFrame(extra_rows)
    metrics.merge(extra, on=["config_id", "fold", "seed"]).to_csv(output_dir / "fold_metrics.csv", index=False)

    control = e1_seed_summary(scores["control__t050"])["mean_cv_official_score"] if "control__t050" in scores else None
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        rows = extra[extra.config_id == config_id]
        acc = metrics[metrics.config_id == config_id]
        table.append({
            "config_id": config_id,
            "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
            "delta_vs_control": None if control is None else s["mean_cv_official_score"] - control,
            **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
            "mean_accuracy": float(acc["accuracy"].mean()),
            "mean_predicted_up": float(rows["predicted_up"].mean()),
        })
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)

    summary = {
        "member": MEMBER, "model": MODEL, "experiment": "E2", "version": "jianxuan_rf_e2_v1",
        "base_params": E1_PARAMS, "arms": [asdict(a) for a in arms], "rules": {
            "t050": "predict 1 when p_up > 0.5",
            "t_base": "predict 1 when p_up > training-fold share of y=1",
            "r_gt_0": "regressor: predict 1 when predicted return > 0",
        },
        "control_mean_cv": control,
        "comparison": table.to_dict(orient="records"),
        "trivial_baselines_cv": baselines.groupby("baseline")["official_score"].mean().to_dict(),
        "selection_note": "Exploratory one-change-at-a-time comparison on reused CV years; not a final selection.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=str)
        file.write("\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:+.6f}"))
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--f0-path", type=Path, default=PROJECT_ROOT / "data/processed/f0.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e2_v1")
    parser.add_argument("--arms", nargs="+", default=[a.name for a in ARMS])
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.output_dir, args.arms)
