"""Stage 1-1: volatility-scaled regression target (ONE change against `regressor__top_half`).

    uv run python -m members.jianxuan.stage1.s1_1_vol_target        # about 6 min -> results/jianxuan_stage1_1_v1/

Hypothesis (from Stage 0): the plain-return target is dominated by the large moves of volatile
stocks, so the forest mostly learns "volatile stocks fall" and stock selection is diluted.
Change: target = r[t] / atr_normalized[t] (ATR[t-1]/close[t-1], an F0 field known before 09:00),
clipped at the training 1st/99th percentiles of the scaled target. Decision score = predicted
scaled return x atr_normalized, i.e. back in return units; then the same `top_half` rule.
Features, preprocessing, forest parameters, folds and seeds are those of `regressor__top_half`.
A missing ATR (a stock's first sessions) uses the training rows' median atr_normalized.

Primary (pre-registered) rule: `x_atr`. `raw_z` (rank by the scaled prediction itself) is saved
as a diagnostic from the same forests; it is not a second candidate for selection.
Previous best: results/jianxuan_rf_final_cv_v2/regressor__top_half (0.000785).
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
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import RF_PARAMS, FinalPreprocessor, intraday_returns
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from shared.data_loader import KEYS, load_metadata

NAME, PRIMARY = "vol_target", "x_atr"
CLIP = 0.01
BEST = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2/regressor__top_half/fold_metrics.csv"


def atr_scale(frame: pd.DataFrame, fill: float) -> np.ndarray:
    atr = pd.to_numeric(frame["atr_normalized"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return atr.where(atr > 0).fillna(fill).to_numpy(dtype=float)


def vol_target(train: pd.DataFrame, valid: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    fill = float(pd.to_numeric(train["atr_normalized"], errors="coerce").where(lambda s: s > 0).median())  # training rows only
    z = intraday_returns(train) / atr_scale(train, fill)
    low, high = np.quantile(z, [CLIP, 1 - CLIP])                                                           # training rows only
    preprocessor = FinalPreprocessor().fit(train)
    forest = RandomForestRegressor(**RF_PARAMS, random_state=seed).fit(
        preprocessor.transform(train).to_numpy(), np.clip(z, low, high))
    z_hat = forest.predict(preprocessor.transform(valid).to_numpy())
    return {"x_atr": z_hat * atr_scale(valid, fill), "raw_z": z_hat}


def atr_quintile_share(predictions: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Share of 1-predictions by same-date ATR quintile among the evaluated stocks (1 = quietest)."""
    p = predictions.merge(features[KEYS + ["atr_normalized"]], on=KEYS, how="left")
    one = p.loc[(p["seed"] == 42)].copy()
    one["atr_q"] = one.groupby(["config_id", "date"])["atr_normalized"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    return one.groupby(["config_id", "atr_q"])["predicted_y"].mean().unstack().round(3)


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    metrics, predictions, base = run_cv(market, features, target_ids, {NAME: vol_target})
    best = pd.read_csv(BEST)
    rows = [("regressor__top_half (previous best)", best, "previous best")]
    info = {}
    for config_id, m in metrics.groupby("config_id", sort=False):
        decision, info[config_id] = decide(m, best)
        primary = config_id == f"{NAME}__{PRIMARY}"
        rows.append((config_id + ("" if primary else " (diagnostic)"), m, decision if primary else f"diagnostic ({decision})"))
    table = standard_table(rows, base)
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    share = atr_quintile_share(predictions, features)
    share.to_csv(output / "pick_share_by_atr_quintile.csv")
    (output / "summary.json").write_text(json.dumps(
        {"experiment": NAME, "primary_rule": PRIMARY, "clip_quantile": CLIP, "rf_params": RF_PARAMS,
         "previous_best": str(BEST.relative_to(PROJECT_ROOT)), "paired_vs_previous_best": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs previous best:", json.dumps(info, indent=1))
    print("\nshare of 1-predictions by ATR quintile (seed 42; 1 = quietest):\n", share.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage1_1_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
