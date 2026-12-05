"""Random Forest E4: rank-within-day decision rule ("top half of each day's 50 stocks = 1").

Run from the repository root:
    uv run python -m members.jianxuan.e4.train_e4          # about 10 min on 8 cores

The rule was first seen as a post-hoc diagnostic in E3. This script re-implements it as an
explicit, fixed rule (no tuned share, no tuned threshold) for two score sources, together with
their usual "> 0" rules as paired references. Same folds, seeds, keys and scorer as E1-E3.
The Jan-May 2026 holdout is never read here.

Why the rule is market-neutral: with exactly half of the stocks predicted up each day, the
daily contribution is (sum of top-half returns - sum of bottom-half returns) / n, so any
common market move added to every stock cancels. The model only has to order stocks.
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

from members.jianxuan.e2.train_e2 import E1_PARAMS, join_rows
from members.jianxuan.e3.features_e3 import GLOBAL_F0, RELATIVE_FEATURES, VSA_KLINE_FEATURES, daily_mean_return
from members.jianxuan.e3.train_e3 import ALPHA_CLIP, FoldContext, build_features, clip_quantiles, fit_regressor
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market

MEMBER, MODEL = "龔建瑄", "RandomForest"
ALPHA_EXTRA = VSA_KLINE_FEATURES + RELATIVE_FEATURES
ALPHA_DROP = GLOBAL_F0 + ("day_of_week",)


def top_half_by_day(dates: pd.Series, scores: np.ndarray) -> np.ndarray:
    """1 for the floor(n/2) highest scores of each date, else 0.

    Uses only scores of the same date. Ties are broken by row order (rows are sorted
    by date, stock_id), so the result is deterministic.
    """
    frame = pd.DataFrame({"date": np.asarray(dates), "score": np.asarray(scores, dtype=float)})
    if frame["score"].isna().any():
        raise ValueError("Scores must not be missing")
    rank = frame.groupby("date")["score"].rank(method="first", ascending=False)
    size = frame.groupby("date")["score"].transform("size")
    return (rank <= size // 2).to_numpy().astype(int)


def score_sources(ctx: FoldContext, seed: int) -> dict[str, np.ndarray]:
    """The two score sources, each fitted exactly as in E2/E3."""
    x_tr, x_va = ctx.matrix(())
    _, r_hat = fit_regressor(x_tr, clip_quantiles(ctx.returns, 0.01), x_va, seed)
    xa_tr, xa_va = ctx.matrix(ALPHA_EXTRA, drop=ALPHA_DROP)
    rbar = daily_mean_return(ctx.train)
    alpha_target = np.clip(ctx.returns - ctx.train["date"].map(rbar).to_numpy(), -ALPHA_CLIP, ALPHA_CLIP)
    _, alpha_hat = fit_regressor(xa_tr, alpha_target, xa_va, seed)
    return {"regressor": r_hat, "alpha": alpha_hat}


def run(data_dir: Path, f0_path: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features, daily = build_features(data_dir, f0_path, market)
    output_dir.mkdir(parents=True)

    metric_rows, extra_rows, raw = [], [], []
    scores: dict[str, dict[int, dict[str, float]]] = {}
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        ctx = FoldContext(join_rows(train_rows, features, include_label=True),
                          join_rows(valid_rows, features, include_label=False), daily)
        prices = ctx.valid[KEYS].merge(valid_rows, on=KEYS, how="left", validate="one_to_one")
        realized = ((prices["etl:adj_close"] - prices["etl:adj_open"]) / prices["etl:adj_open"]).to_numpy()
        for seed in E1_SEEDS:
            start = time.perf_counter()
            sources = score_sources(ctx, seed)
            seconds = time.perf_counter() - start
            frame = ctx.valid[KEYS].assign(fold=fold.name, seed=seed, **sources)
            raw.append(frame)
            decisions = {}
            for name, s in sources.items():
                decisions[f"{name}__gt_0"] = (s > 0).astype(int)
                decisions[f"{name}__top_half"] = top_half_by_day(ctx.valid["date"], s)
            for config_id, predicted in decisions.items():
                p = ctx.valid[KEYS].assign(predicted_y=predicted)
                result = evaluate_predictions(valid_rows, p)
                scores.setdefault(config_id, {}).setdefault(seed, {})[fold.name] = result["official_score"]
                metric_rows.append({"member": MEMBER, "model": MODEL, "experiment": "E4", "config_id": config_id,
                                    "fold": fold.name, "seed": seed, **result,
                                    "train_seconds": seconds, "predict_seconds": float("nan")})
                contrib = pd.Series((2 * predicted - 1) * realized, index=ctx.valid["date"].to_numpy())
                daily_contrib = contrib.groupby(level=0).mean()   # for reporting only, never for decisions
                extra_rows.append({"config_id": config_id, "fold": fold.name, "seed": seed,
                                   "pred_pos_rate": float(predicted.mean()),
                                   "share_positive_days": float((daily_contrib > 0).mean())})
            print(f"{fold.name} seed {seed:3d} ({seconds:3.0f}s): "
                  + ", ".join(f"{c}={scores[c][seed][fold.name]:+.6f}" for c in decisions), flush=True)
    pd.concat(raw).to_csv(output_dir / "scores.csv.gz", index=False)

    metrics = pd.DataFrame(metric_rows, columns=METRIC_FIELDS)
    extra = pd.DataFrame(extra_rows)
    metrics.merge(extra, on=["config_id", "fold", "seed"]).to_csv(output_dir / "fold_metrics.csv", index=False)
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        ref = scores[config_id.split("__")[0] + "__gt_0"]
        rows = extra[extra.config_id == config_id]
        table.append({
            "config_id": config_id, "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
            **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
            "pred_pos_rate": float(rows["pred_pos_rate"].mean()),
            "share_positive_days": float(rows["share_positive_days"].mean()),
            "wins_vs_same_source_gt_0_of_15": int(sum(by_seed[sd][f.name] > ref[sd][f.name]
                                                      for sd in E1_SEEDS for f in FOLDS)),
        })
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)
    summary = {
        "member": MEMBER, "model": MODEL, "experiment": "E4", "version": output_dir.name,
        "base_params": E1_PARAMS, "alpha_features_added": ALPHA_EXTRA, "alpha_features_dropped": ALPHA_DROP,
        "rules": {"gt_0": "predict 1 when score > 0",
                  "top_half": "predict 1 for the floor(n/2) highest scores of each date (n = 50 target stocks)"},
        "comparison": table.to_dict(orient="records"),
        "note": "top_half was first observed post hoc in E3; this run fixes it as an explicit rule. "
                "Independent confirmation requires the one-time Jan-May 2026 holdout.",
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
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e4_v1")
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.output_dir)
