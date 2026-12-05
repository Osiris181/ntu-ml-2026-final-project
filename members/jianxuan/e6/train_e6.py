"""Random Forest E6: do last night's US sector moves and candle shapes help?

    uv run --with requests --with lxml python -m members.jianxuan.e5.fetch_industry   # once
    uv run --with yfinance python -m members.jianxuan.e6.fetch_us_sectors             # once
    uv run python -m members.jianxuan.e6.train_e6                                     # about 10 min

One change at a time on the E2 regressor (F0 + stock_id one-hot, target clipped at the
training 1st/99th percentiles), each scored with `gt_0` (r_hat > 0) and `top_half`
(top half of each day's 50 target stocks = 1, from E4):

- control            : E2 regressor rerun (paired reference)
- us_sector_returns  : + the mapped US sector's overnight return, open-to-close return, and
                       return minus SPY (features_e6.py; industry -> ^SOX/XLK/XLF/IYT, else SPY)
- us_sector_kline    : + the above and that session's signed body, upper/lower shadow, range

Same folds, seeds, keys and scorer as E1-E4. The holdout is never read.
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
from members.jianxuan.e3.train_e3 import FoldContext, build_features, clip_quantiles, fit_regressor
from members.jianxuan.e4.train_e4 import top_half_by_day
from members.jianxuan.e5.train_e5 import load_industry
from members.jianxuan.e6.features_e6 import US_KLINE_FEATURES, US_RETURN_FEATURES, us_sector_features
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market

MEMBER, MODEL = "龔建瑄", "RandomForest"


def run(data_dir: Path, f0_path: Path, industry_path: Path, us_path: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features, daily = build_features(data_dir, f0_path, market)
    industry = load_industry(industry_path, market["stock_id"].unique())
    us = pd.read_csv(us_path, parse_dates=["us_date"])
    features = features.merge(us_sector_features(features[KEYS], industry, us), on=KEYS, how="left", validate="one_to_one")
    arms = {"control": (), "us_sector_returns": US_RETURN_FEATURES, "us_sector_kline": US_RETURN_FEATURES + US_KLINE_FEATURES}
    output_dir.mkdir(parents=True)

    metric_rows, extra_rows = [], []
    scores: dict[str, dict[int, dict[str, float]]] = {}
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        ctx = FoldContext(join_rows(train_rows, features, include_label=True),
                          join_rows(valid_rows, features, include_label=False), daily)
        for arm, extra in arms.items():
            x_tr, x_va = ctx.matrix(extra)
            for seed in E1_SEEDS:
                start = time.perf_counter()
                _, r_hat = fit_regressor(x_tr, clip_quantiles(ctx.returns, 0.01), x_va, seed)
                seconds = time.perf_counter() - start
                decisions = {f"{arm}__gt_0": (r_hat > 0).astype(int),
                             f"{arm}__top_half": top_half_by_day(ctx.valid["date"], r_hat)}
                for config_id, predicted in decisions.items():
                    result = evaluate_predictions(valid_rows, ctx.valid[KEYS].assign(predicted_y=predicted))
                    scores.setdefault(config_id, {}).setdefault(seed, {})[fold.name] = result["official_score"]
                    metric_rows.append({"member": MEMBER, "model": MODEL, "experiment": "E6", "config_id": config_id,
                                        "fold": fold.name, "seed": seed, **result,
                                        "train_seconds": seconds, "predict_seconds": float("nan")})
                    extra_rows.append({"config_id": config_id, "fold": fold.name, "seed": seed,
                                       "pred_pos_rate": float(predicted.mean()), "n_columns": x_tr.shape[1]})
                print(f"{fold.name} {arm:18s} seed {seed:3d} ({seconds:3.0f}s): "
                      + ", ".join(f"{c}={scores[c][seed][fold.name]:+.6f}" for c in decisions), flush=True)

    metrics = pd.DataFrame(metric_rows, columns=METRIC_FIELDS)
    extra = pd.DataFrame(extra_rows)
    metrics.merge(extra, on=["config_id", "fold", "seed"]).to_csv(output_dir / "fold_metrics.csv", index=False)
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        ref = scores["control__" + config_id.split("__")[1]]
        diffs = [by_seed[sd][f.name] - ref[sd][f.name] for sd in E1_SEEDS for f in FOLDS]
        table.append({
            "config_id": config_id, "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
            **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
            "pred_pos_rate": float(extra.loc[extra.config_id == config_id, "pred_pos_rate"].mean()),
            "delta_vs_control_same_rule": float(np.mean(diffs)),
            "wins_vs_control_of_15": int(sum(d > 0 for d in diffs)),
        })
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)
    summary = {
        "member": MEMBER, "model": MODEL, "experiment": "E6", "version": output_dir.name,
        "base_params": E1_PARAMS, "industry_file": str(industry_path), "us_file": str(us_path),
        "arms": {k: list(v) for k, v in arms.items()}, "comparison": table.to_dict(orient="records"),
        "note": "US session dated strictly before the Taiwan date (closes before 09:00 Taipei); industry labels as of download date.",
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
    parser.add_argument("--industry-path", type=Path, default=PROJECT_ROOT / "data/processed/tw_stock_industry.csv")
    parser.add_argument("--us-path", type=Path, default=PROJECT_ROOT / "data/processed/us_sector_daily.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e6_v1")
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.industry_path, args.us_path, args.output_dir)
