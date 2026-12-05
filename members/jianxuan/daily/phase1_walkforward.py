"""Phase 1 file (2026-06-01 .. 09-30) with the daily-retrain setup, walk-forward by month.

    uv run python -m members.jianxuan.daily.phase1_walkforward --update-dir data_new \
        --output submissions/jianxuan_rf_daily_alpha_t1_phase1.csv                      # about 12 min

Same model as `daily_retrain.py` (alpha inputs/target, institutional at t-1, 5-seed mean, 1 if score > 0).
No prediction uses a label from its own month or later: before each month the forests are retrained on
every session up to the last day of the previous month, then predict every session of that month.
(Retraining every day would take about 4 hours; Stage 5-A found a few weeks of model age costs nothing.)
NOT protocol-compliant (institutional t-1, chosen after seeing Phase 2 period results).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.daily.daily_retrain import CONFIG, features_t1
from members.jianxuan.final.cv import join_features
from members.jianxuan.final.model import RF_PARAMS, FinalPreprocessor, intraday_returns, training_target
from members.jianxuan.stage7.live_period import load_inputs
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS
from shared.submission import load_submission_template, write_submission


def main(update_dir: Path, template: Path, output: Path, data_dir: Path) -> None:
    if output.exists():
        raise FileExistsError(f"輸出檔已存在：{output}")
    market, global_data, target_ids = load_inputs(data_dir, update_dir)
    ids, dates = load_submission_template(template, target_ids)
    dates = pd.to_datetime(dates)
    features = features_t1(market, global_data)
    prices = KEYS + ["etl:adj_open", "etl:adj_close"]
    keys = pd.MultiIndex.from_product([ids, dates], names=KEYS).to_frame(index=False)
    rows_all = join_features(keys, features, KEYS)                     # fails if any template key is missing

    out, log, start = [], [], time.perf_counter()
    for month, rows in rows_all.groupby(rows_all["date"].dt.to_period("M")):
        cutoff = month.start_time                                      # train on sessions strictly before the month
        train = join_features(market.loc[market["date"] < cutoff], features, prices)
        target, _ = training_target(train, CONFIG)
        pre = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(train)
        x, xt = pre.transform(train).to_numpy(), pre.transform(rows).to_numpy()
        score = np.mean([RandomForestRegressor(**RF_PARAMS, random_state=s).fit(x, target).predict(xt) for s in E1_SEEDS], axis=0)
        if not np.isfinite(score).all():
            raise ValueError(f"{month}: 預測分數有 NaN")
        out.append(rows[KEYS].assign(score=score, predicted_y=(score > 0).astype(int)))
        log.append({"month": str(month), "train_end": str(train["date"].max().date()), "train_rows": len(train),
                    "sessions": int(rows["date"].nunique()), "ones_ratio": float((score > 0).mean())})
        print(f"{month}: 訓練到 {train['date'].max().date()}，{rows['date'].nunique()} 天，填 1 比例 {(score > 0).mean():.2f} "
              f"({time.perf_counter() - start:.0f}s)", flush=True)

    predictions = pd.concat(out, ignore_index=True)
    path = write_submission(predictions[KEYS + ["predicted_y"]], template, output, target_ids)
    predictions.to_csv(output.with_suffix(".scores.csv"), index=False)
    r = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    scored = predictions.merge(r, on=KEYS)
    contribution = (2 * scored["predicted_y"] - 1) * scored["r"]
    summary = {"months": log, "rows": len(predictions), "rf_params": RF_PARAMS, "seeds": list(E1_SEEDS),
               "rule": "1 if mean seed score > 0", "protocol_compliant": False,
               "phase1_score_from_supplied_prices": float(contribution.mean()),
               "all_0_same_rows": float(-scored["r"].mean())}
    output.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"完成 -> {path}\n用已知價格算的 Phase 1 分數 {summary['phase1_score_from_supplied_prices']:+.6f}"
          f"（全填 0：{summary['all_0_same_rows']:+.6f}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "data_new")
    parser.add_argument("--template", type=Path, default=PROJECT_ROOT / "sample_submission.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    main(args.update_dir, args.template, args.output, args.data_dir)
