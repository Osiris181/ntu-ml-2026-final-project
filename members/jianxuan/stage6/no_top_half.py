"""Stage 6: the same models and feature sets WITHOUT the `top_half` rule.

    uv run python -m members.jianxuan.stage6.no_top_half                # about 15 min -> results/jianxuan_stage6_v1/

Why: every Stage 1-5 comparison used `top_half`, which forces 25 ones a day and so removes each
model's view of the market's direction. This table shows what the models do on their own:
  natural rule = 1 if the predicted return (or predicted excess return) > 0; classifiers: p > 0.5.
Part A, model families. New fits here: Ridge and the MLP on the plain-return task (F0 inputs,
return clipped at the training 1st/99th percentiles), i.e. exactly the `regressor__top_half`
inputs and target with another learner. Everything else is read from saved validation scores.
Part B, feature sets on the two forests, from the saved validation scores of Stages 1-5.
Both rules are printed for every row. This is a re-reading of finished experiments: no Keep/Drop
decision is taken from it and nothing is selected.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, FinalPreprocessor, intraday_returns, top_half_by_day, training_target
from members.jianxuan.stage4.s4_4_mlp_blend import MLP_PARAMS, TARGET_SCALE
from shared.data_loader import KEYS, load_metadata
from shared.splits import E1_SEEDS, FOLDS, split_market

R = PROJECT_ROOT / "results"
YEARS = [2023, 2024, 2025]


def fit_linear_and_mlp(data_dir: Path) -> pd.DataFrame:
    """Validation scores of Ridge and the MLP with the regressor config (F0, clipped plain return)."""
    config = CONFIGS["regressor__top_half"]
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    out = []
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        train = join_features(train_rows, features, KEYS + ["etl:adj_open", "etl:adj_close"])
        valid = join_features(valid_rows, features, KEYS)
        target, _ = training_target(train, config)
        pre = FinalPreprocessor(config.extra, config.drop).fit(train)
        x, xv = pre.transform(train).to_numpy(), pre.transform(valid).to_numpy()
        ridge = Ridge(alpha=1.0).fit(x, target).predict(xv)
        for seed in E1_SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                mlp = MLPRegressor(**MLP_PARAMS, random_state=seed).fit(x, target * TARGET_SCALE).predict(xv) / TARGET_SCALE
            out.append(valid[KEYS].assign(fold=int(fold.name), seed=seed, ridge_return=ridge, mlp_return=mlp))
            print(f"{fold.name} seed {seed}: ridge share>0 {np.mean(ridge > 0):.3f}, mlp share>0 {np.mean(mlp > 0):.3f}", flush=True)
    return pd.concat(out, ignore_index=True)


def score_rows(frame: pd.DataFrame, column: str, threshold: float | None) -> dict:
    """Yearly official score (mean over seeds) for `column` under a threshold rule, or top_half if None."""
    f = frame.sort_values(["fold", "seed", "date", "stock_id"])
    if threshold is None:
        pred = np.concatenate([top_half_by_day(p["date"], p[column]) for _, p in f.groupby(["fold", "seed"], sort=False)])
    else:
        pred = (f[column].to_numpy() > threshold).astype(int)
    c = pd.Series((2 * pred - 1) * f["r"].to_numpy())
    by = c.groupby([f["fold"].to_numpy(), f["seed"].to_numpy()]).mean().unstack()        # fold x seed
    year = by.mean(axis=1)
    return {"by_year": year, "mean": float(year.mean()), "std": float(year.std(ddof=0)), "ratio": float(pred.mean()),
            "cells": by}


def row(name: str, frame: pd.DataFrame, column: str, threshold: float) -> dict:
    nat, half = score_rows(frame, column, threshold), score_rows(frame, column, None)
    return {"實驗名稱": name, **{str(y): nat["by_year"][y] for y in YEARS}, "3-Yr Mean": nat["mean"], "3-Yr Std": nat["std"],
            "Pred=1 Ratio": nat["ratio"], "top_half 3-Yr Mean (對照)": half["mean"], "_cells": nat["cells"]}


def show(title: str, rows: list[dict], baseline: dict[str, str] | None = None) -> pd.DataFrame:
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "_cells"} for r in rows])
    if baseline:                                              # paired difference vs the named baseline row, natural rule
        cells = {r["實驗名稱"]: r["_cells"] for r in rows}
        diffs, wins = [], []
        for r in rows:
            b = baseline.get(r["實驗名稱"])
            if b is None:
                diffs.append(np.nan); wins.append("")
            else:
                d = r["_cells"] - cells[b]
                diffs.append(float(d.mean(axis=1).mean())); wins.append(f"{int((d.to_numpy() > 0).sum())}/{d.size}")
        table["vs 基準"] = diffs
        table["勝場"] = wins
    shown = table.copy()
    for c in shown.columns:
        if c in ("實驗名稱", "勝場"):
            continue
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else (f"{v:.3f}" if c == "Pred=1 Ratio" else f"{v:+.6f}"))
    print(f"\n=== {title} ===\n{shown.to_string(index=False)}")
    return table


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    new = fit_linear_and_mlp(data_dir)
    from shared.data_loader import load_market
    market = load_market(data_dir)
    r = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    read = lambda p: pd.read_csv(p, dtype={"stock_id": str}, parse_dates=["date"])
    forest = read(R / "jianxuan_rf_e4_v1/scores.csv.gz").merge(r, on=KEYS)
    new = new.merge(r, on=KEYS)
    seeds = forest[["fold", "seed"]].drop_duplicates()

    def all_seeds(frame: pd.DataFrame) -> pd.DataFrame:      # deterministic models: repeat for the 5 seed labels
        return frame.drop(columns=[c for c in ("seed",) if c in frame]).merge(seeds, on="fold").merge(r, on=KEYS)

    ridge_a = read(R / "jianxuan_stage4_2_v1/validation_predictions.csv.gz").astype({"fold": int})[KEYS + ["fold", "score"]]
    mlp_a = read(R / "jianxuan_stage4_4_v1/mlp_validation_predictions.csv.gz").astype({"fold": int}).merge(r, on=KEYS)
    mate = read(PROJECT_ROOT / "members/zhenci/e12/outputs/validation_predictions.csv")[KEYS + ["fold", "p_up", "p_lstm", "e3"]]
    rows_a = [
        row("RF 迴歸 (F0, 預測報酬)", forest, "regressor", 0.0),
        row("Ridge (F0, 預測報酬)", new, "ridge_return", 0.0),
        row("MLP (F0, 預測報酬)", new, "mlp_return", 0.0),
        row("RF α (α 特徵, 預測超額報酬)", forest, "alpha", 0.0),
        row("Ridge α", all_seeds(ridge_a), "score", 0.0),
        row("MLP α", mlp_a, "score", 0.0),
        row("XGBoost E1 分類 (振慈, p>0.5)", all_seeds(mate), "p_up", 0.5),
        row("XGBoost E3 大盤規則 (振慈)", all_seeds(mate), "e3", 0.5),
        row("LSTM E12 分類 (振慈, p>0.5)", all_seeds(mate), "p_lstm", 0.5),
    ]
    tsfm_path = R / "jianxuan_stage4_6_v1/tsfm_scores.csv.gz"
    if tsfm_path.exists():
        rows_a.append(row("TSFM Chronos-Bolt 零樣本", all_seeds(read(tsfm_path)[KEYS + ["fold", "tsfm"]]), "tsfm", 0.0))
    e1 = pd.read_csv(R / "jianxuan_rf_e1_baseline_v1/fold_metrics.csv").astype({"fold": int}).groupby("fold")["official_score"].mean()
    all1 = forest.loc[forest["seed"] == 42].groupby("fold")["r"].mean()
    fixed = pd.DataFrame([
        {"實驗名稱": "All-0", **{str(y): -all1[y] for y in YEARS}, "3-Yr Mean": -all1.mean(), "3-Yr Std": all1.std(ddof=0), "Pred=1 Ratio": 0.0},
        {"實驗名稱": "All-1", **{str(y): all1[y] for y in YEARS}, "3-Yr Mean": all1.mean(), "3-Yr Std": all1.std(ddof=0), "Pred=1 Ratio": 1.0},
        {"實驗名稱": "RF 分類 E1 (F0, p>0.5)", **{str(y): e1[y] for y in YEARS}, "3-Yr Mean": e1.mean(), "3-Yr Std": e1.std(ddof=0)},
    ])
    print("\n=== 固定基準 ===\n", fixed.to_string(index=False, float_format=lambda v: f"{v:+.6f}"))
    table_a = show("A. 模型種類，不切一半 (預測值 > 0 填 1；分類模型 p > 0.5)", rows_a)

    sources = [("1-1 目標除以波動", "jianxuan_stage1_1_v1/validation_predictions.csv", {"vol_target__x_atr": "regressor"}),
               ("2-1 依重要性砍特徵", "jianxuan_stage2_1_v1/validation_predictions.csv.gz", None),
               ("2-2 砍重複特徵", "jianxuan_stage2_2_v1/validation_predictions.csv.gz", None),
               ("3-1 法人 5 日累計", "jianxuan_stage3_1_v1/validation_predictions.csv.gz", None),
               ("3-2 風險描述", "jianxuan_stage3_2_v1/validation_predictions.csv.gz", None),
               ("3-3 自營商", "jianxuan_stage3_3_v1/validation_predictions.csv.gz", None),
               ("3-4 期貨部位+韓股", "jianxuan_stage3_4_v1/validation_predictions.csv.gz", None),
               ("5-D 法人 t-1 (不符協議)", "jianxuan_stage5_d_v1/validation_predictions.csv.gz", None)]
    base_name = {"regressor": "RF 迴歸 基準 (F0)", "alpha": "RF α 基準"}
    rows_b = [row(base_name["regressor"], forest, "regressor", 0.0), row(base_name["alpha"], forest, "alpha", 0.0)]
    baseline = {}
    for label, path, mapping in sources:
        p = read(R / path).astype({"fold": int}).merge(r, on=KEYS)
        for config_id, part in p.groupby("config_id", sort=False):
            kind = mapping.get(config_id) if mapping else ("regressor" if "regressor" in config_id else "alpha" if "alpha" in config_id else None)
            if kind is None:
                continue
            name = f"{label} [{'迴歸' if kind == 'regressor' else 'α'}]"
            rows_b.append(row(name, part, "score", 0.0))
            baseline[name] = base_name[kind]
    table_b = show("B. 特徵實驗，不切一半 (預測值 > 0 填 1)", rows_b, baseline)

    output.mkdir(parents=True)
    new.drop(columns="r").to_csv(output / "ridge_mlp_plain_return_scores.csv.gz", index=False)
    fixed.to_csv(output / "fixed_baselines.csv", index=False)
    table_a.to_csv(output / "models_natural_rule.csv", index=False)
    table_b.to_csv(output / "features_natural_rule.csv", index=False)
    (output / "summary.json").write_text(json.dumps({"mlp_params": MLP_PARAMS, "ridge_alpha": 1.0}, indent=2, default=str) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage6_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
