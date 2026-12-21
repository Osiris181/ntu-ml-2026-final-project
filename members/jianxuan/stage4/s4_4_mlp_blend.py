"""Stage 4-4: a small MLP and its rank blend with the alpha forest (ONE hypothesis).

    uv run python -m members.jianxuan.stage4.s4_4_mlp_blend             # about 20 min -> results/jianxuan_stage4_4_v1/

Hypothesis (course-slide tip "start with linear / MLP"): a neural network learns smooth
interactions that trees approximate poorly, so its errors differ from the forest's more than
Ridge's did (Stage 4-2), and an equal-weight rank blend with the forest beats the forest alone.
Primary (pre-registered) candidate: rank blend alpha forest + MLP, weights 0.5/0.5, `top_half`.
The MLP alone is reported as a member.
MLP: scikit-learn MLPRegressor, hidden layers (64, 32), ReLU, Adam (lr 1e-3), L2 alpha 1e-3,
batch 512, exactly 20 epochs, no early stopping (so nothing is selected on a validation split).
Inputs, preprocessing, target and decision rule are those of `alpha__top_half`. Settings were
fixed before running and are not tuned.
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
from sklearn.neural_network import MLPRegressor

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, FinalPreprocessor, intraday_returns, top_half_by_day, training_target
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage4.s4_1_rank_blend import metrics_for, rank_blend
from shared.data_loader import KEYS, load_metadata

CONFIG = CONFIGS["alpha__top_half"]
MLP_PARAMS = {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "learning_rate_init": 1e-3,
              "alpha": 1e-3, "batch_size": 512, "max_iter": 20, "early_stopping": False, "shuffle": True}
TARGET_SCALE = 100.0          # train on returns in percent so the default initialization is well scaled
BEST = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2/alpha__top_half/fold_metrics.csv"
FOREST = PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz"


def mlp(train: pd.DataFrame, valid: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    target, _ = training_target(train, CONFIG)
    preprocessor = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)           # a fixed number of epochs is intended
        model = MLPRegressor(**MLP_PARAMS, random_state=seed).fit(preprocessor.transform(train).to_numpy(), target * TARGET_SCALE)
    return {"top_half": model.predict(preprocessor.transform(valid).to_numpy()) / TARGET_SCALE}


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    mlp_metrics, predictions, base = run_cv(market, features, target_ids, {"mlp_alpha": mlp})

    forest = pd.read_csv(FOREST, dtype={"stock_id": str}, parse_dates=["date"])
    s = predictions.rename(columns={"score": "mlp"})[KEYS + ["fold", "seed", "mlp"]].astype({"fold": int})
    s = s.merge(forest[KEYS + ["seed", "alpha"]], on=KEYS + ["seed"], validate="one_to_one")
    s = s.merge(market.assign(r=intraday_returns(market))[KEYS + ["r"]], on=KEYS)
    s = s.sort_values(["fold", "seed", "date", "stock_id"]).reset_index(drop=True)
    groups = lambda: s.groupby(["fold", "seed"], sort=False)
    s["blend"] = np.concatenate([rank_blend(p, ("alpha", "mlp")) for _, p in groups()])
    best = pd.read_csv(BEST).astype({"fold": str})
    blend = metrics_for(s, "blend", "alpha_mlp_rank_blend__top_half")
    decision, info = decide(blend, best)
    _, mlp_info = decide(mlp_metrics, best)
    table = standard_table([("MLP on the alpha inputs/target", mlp_metrics, "member"),
                            ("alpha__top_half (previous best)", best, "previous best"),
                            ("rank blend alpha forest + MLP (0.5/0.5)", blend, decision)], base)
    picks = {m: np.concatenate([top_half_by_day(p["date"], p[m]) for _, p in groups()]) for m in ("alpha", "mlp", "blend")}
    daily = {m: pd.Series((2 * picks[m] - 1) * s["r"].to_numpy()).groupby([s["seed"].to_numpy(), s["date"].to_numpy()]).mean()
             for m in picks}
    diag = {"pick_agreement_mlp_forest": float((picks["mlp"] == picks["alpha"]).mean()),
            "daily_score_corr_mlp_forest": float(daily["mlp"].corr(daily["alpha"])),
            "daily_score_std": {m: float(daily[m].std()) for m in daily},
            "share_positive_days": {m: float((daily[m] > 0).mean()) for m in daily},
            "worst_day": {m: float(daily[m].min()) for m in daily}}
    output.mkdir(parents=True)
    mlp_metrics.to_csv(output / "mlp_fold_metrics.csv", index=False)
    blend.to_csv(output / "blend_fold_metrics.csv", index=False)
    predictions.to_csv(output / "mlp_validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"mlp_params": MLP_PARAMS, "decision": decision, "blend_vs_alpha": info, "mlp_vs_alpha": mlp_info,
         "diagnostics": diag}, indent=2, default=str) + "\n")
    print_table(table)
    print("\nblend vs alpha forest:", json.dumps(info))
    print("MLP alone vs alpha forest:", json.dumps(mlp_info))
    print("diagnostics:", json.dumps(diag, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_4_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
