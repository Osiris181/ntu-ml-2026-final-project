"""Stage 4-2: Ridge regression in place of the forest (ONE change against `alpha__top_half`).

    uv run python -m members.jianxuan.stage4.s4_2_ridge                 # about 1 min -> results/jianxuan_stage4_2_v1/

Hypothesis: a linear model reads the same inputs differently from trees, so its errors differ;
if its daily scores are much less correlated with the forest's than 0.87 (forest vs forest,
Stage 4-1) and it has a positive score of its own, it is a candidate for blending (next experiment).
Change: Ridge(alpha=1.0) replaces RandomForestRegressor. Inputs, preprocessing (training-row
median imputation + standardization, stock_id one-hot, no clipping), target (day-demeaned
return clipped +-0.04) and `top_half` are exactly those of `alpha__top_half`. alpha is not tuned.
Ridge is deterministic, so the five "seeds" give identical scores; they are kept only so the
paired rule has the usual 15 comparisons.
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
from sklearn.linear_model import Ridge

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, FinalPreprocessor, intraday_returns, training_target
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from shared.data_loader import KEYS, load_metadata

CONFIG = CONFIGS["alpha__top_half"]
RIDGE_ALPHA = 1.0
BEST = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2/alpha__top_half/fold_metrics.csv"
FOREST_SCORES = PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz"
_cache: dict = {}


def ridge(train: pd.DataFrame, valid: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    key = train["date"].max()
    if key not in _cache:                                   # deterministic: fit once per fold
        target, _ = training_target(train, CONFIG)
        preprocessor = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(train)
        model = Ridge(alpha=RIDGE_ALPHA).fit(preprocessor.transform(train).to_numpy(), target)
        names = preprocessor.feature_names_
        _cache[key] = (model.predict(preprocessor.transform(valid).to_numpy()),
                       pd.Series(model.coef_, index=names).loc[[n for n in names if not n.startswith("stock_id=")]])
    return {"top_half": _cache[key][0]}


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    metrics, predictions, base = run_cv(market, features, target_ids, {"ridge_alpha": ridge})
    best = pd.read_csv(BEST)
    decision, info = decide(metrics, best)
    table = standard_table([("alpha__top_half (previous best)", best, "previous best"),
                            ("Ridge on the alpha inputs/target", metrics, decision)], base)

    # Diversity versus the alpha forest (same seed rows; validation returns used for diagnosis only).
    forest = pd.read_csv(FOREST_SCORES, dtype={"stock_id": str}, parse_dates=["date"])
    r = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    both = predictions.merge(forest[KEYS + ["seed", "alpha"]], on=KEYS + ["seed"], validate="one_to_one").merge(r, on=KEYS)
    both = both.sort_values(["seed", "date", "stock_id"]).reset_index(drop=True)
    from members.jianxuan.final.model import top_half_by_day
    both["forest_y"] = np.concatenate([top_half_by_day(p["date"], p["alpha"]) for _, p in both.groupby("seed", sort=False)])
    daily = lambda col: ((2 * both[col] - 1) * both["r"]).groupby([both["seed"], both["date"]]).mean()
    d_ridge, d_forest = daily("predicted_y"), daily("forest_y")
    coef = pd.DataFrame({str(k.year + 1): v[1] for k, v in _cache.items()})
    diag = {"pick_agreement_with_alpha_forest": float((both["predicted_y"] == both["forest_y"]).mean()),
            "daily_score_corr_with_alpha_forest": float(d_ridge.corr(d_forest)),
            "score_rank_corr_with_alpha_forest": float(both.groupby(["seed", "date"]).apply(
                lambda d: d["score"].corr(d["alpha"], method="spearman"), include_groups=False).mean()),
            "daily_score_std": {"ridge": float(d_ridge.std()), "alpha_forest": float(d_forest.std())},
            "share_positive_days": {"ridge": float((d_ridge > 0).mean()), "alpha_forest": float((d_forest > 0).mean())}}
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.loc[predictions["seed"] == 42].to_csv(output / "validation_predictions.csv.gz", index=False)
    coef.to_csv(output / "coefficients_by_fold.csv")
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"ridge_alpha": RIDGE_ALPHA, "decision": decision, "paired_vs_alpha": info, "diagnostics": diag}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs alpha (previous best):", json.dumps(info))
    print("diagnostics:", json.dumps(diag, indent=1))
    print("\nstandardized coefficients x 1e4 (by fold):\n", (coef * 1e4).round(2).sort_values(coef.columns[-1]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_2_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
