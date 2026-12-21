"""Phase 1 CSVs for the two best Random Forest CV configurations (both with the E4 top-half rule).

    uv run python -m members.jianxuan.phase1.make_phase1

1. `alpha_top_half` (E4 `alpha__top_half`, CV 0.000812): RF regressor on the stock's return minus
   the training-day mean (clipped +-0.04), without global features or weekday, plus E3
   candlestick/VSA and cross-sectional relative features.
2. `industry_top_half` (E5 `industry_onehot__top_half`, CV 0.000802): E2 RF regressor (target
   clipped at training 1st/99th pct) plus one-hot of the official TWSE industry.

Each is refitted once on all 100 stocks, 2020-01-01 to 2025-12-31 (no 2026 labels; the Jan-May 2026
holdout is not read), with seed 42. Prediction rows are the 50 x 84 template keys. Features use the
original data plus updated_data_7_Nov (feature values only; updated labels are dropped by the shared
loader). Each date's 50 scores are ranked and the top 25 get 1. Nothing is uploaded.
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
import sklearn

from members.jianxuan.e2.features_e2 import add_derived_features
from members.jianxuan.e2.train_e2 import E1_PARAMS
from members.jianxuan.e3.features_e3 import daily_mean_return, stock_features_e3
from members.jianxuan.e3.train_e3 import ALPHA_CLIP, FoldContext, clip_quantiles, fit_regressor
from members.jianxuan.e4.train_e4 import ALPHA_DROP, ALPHA_EXTRA, top_half_by_day
from members.jianxuan.e5.train_e5 import add_industry_features, load_industry
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.features import build_f0_dataset
from shared.submission import load_submission_template, write_submission
from shared.updated_features import add_template_keys, combine_feature_history, load_updated_market

SEED = 42
TRAIN_START, TRAIN_END = "2020-01-01", "2025-12-31"
OPEN, CLOSE = "etl:adj_open", "etl:adj_close"


def build_all_features(data_dir: Path, update_dir: Path, template: Path, industry_path: Path):
    target_ids, stock_ids = load_metadata(data_dir)
    original = load_market(data_dir)
    market, global_data = combine_feature_history(original, load_updated_market(update_dir, stock_ids),
                                                  load_global(data_dir), load_global(update_dir))
    market = add_template_keys(market, template, target_ids)
    f0 = build_f0_dataset(market, global_data)
    features = add_derived_features(f0)
    features = features.merge(stock_features_e3(market, f0), on=KEYS, how="left", validate="one_to_one")
    industry = load_industry(industry_path, stock_ids)
    features, onehot, _ = add_industry_features(features, industry)
    return target_ids, original, features, onehot


def main(data_dir: Path, update_dir: Path, template: Path, industry_path: Path, out_dir: Path, log_dir: Path) -> None:
    target_ids, original, features, onehot = build_all_features(data_dir, update_dir, template, industry_path)
    ids, dates = load_submission_template(template, target_ids)
    keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    keys = keys.sort_values(["date", "stock_id"]).reset_index(drop=True)

    train_rows = original.loc[original["date"].between(TRAIN_START, TRAIN_END)]
    train = train_rows[KEYS + ["y", OPEN, CLOSE]].merge(features, on=KEYS, how="left", validate="one_to_one")
    pred = keys.merge(features, on=KEYS, how="left", validate="one_to_one")
    if len(pred) != 4200 or pred["intraday_return_1d"].isna().all():
        raise ValueError("Template keys lack features")
    ctx = FoldContext(train, pred, daily=None)

    outputs = {}
    xa_tr, xa_pr = ctx.matrix(ALPHA_EXTRA, drop=ALPHA_DROP)
    rbar = daily_mean_return(train)
    target = np.clip(ctx.returns - train["date"].map(rbar).to_numpy(), -ALPHA_CLIP, ALPHA_CLIP)
    _, outputs["alpha_top_half"] = fit_regressor(xa_tr, target, xa_pr, SEED)
    xi_tr, xi_pr = ctx.matrix(onehot)
    _, outputs["industry_top_half"] = fit_regressor(xi_tr, clip_quantiles(ctx.returns, 0.01), xi_pr, SEED)

    log_dir.mkdir(parents=True, exist_ok=True)
    long = pred[KEYS].copy()
    files = {}
    for name, score in outputs.items():
        long[f"score_{name}"] = score
        p = pred[KEYS].assign(predicted_y=top_half_by_day(pred["date"], score))
        long[f"pred_{name}"] = p["predicted_y"]
        files[name] = str(write_submission(p, template, out_dir / f"jianxuan_rf_{name}_phase1.csv", target_ids))
    long.to_csv(log_dir / "phase1_scores.csv", index=False)
    info = {"seed": SEED, "train_window": [TRAIN_START, TRAIN_END], "n_train_rows": len(train),
            "base_params": E1_PARAMS, "files": files,
            "pred_pos_rate": {n: float(long[f"pred_{n}"].mean()) for n in outputs},
            "agreement_between_files": float((long["pred_alpha_top_half"] == long["pred_industry_top_half"]).mean()),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}}
    (log_dir / "phase1_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "updated_data_7_Nov/data")
    parser.add_argument("--template", type=Path, default=PROJECT_ROOT / "sample_submission.csv")
    parser.add_argument("--industry-path", type=Path, default=PROJECT_ROOT / "data/processed/tw_stock_industry.csv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "submissions")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_phase1_v1")
    args = parser.parse_args()
    main(args.data_dir, args.update_dir, args.template, args.industry_path, args.out_dir, args.log_dir)
