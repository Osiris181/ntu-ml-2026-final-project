"""Daily retrain-and-predict with the Stage 7 winner: alpha forest, institutional fields at t-1, natural rule.

    uv run python -m members.jianxuan.daily.daily_retrain --date 2026-11-18 --update-dir data_11_13 \
        --output submissions/jianxuan_rf_daily_alpha_t1_2026-11-18.csv                # about 2-3 min

*** NOT PROTOCOL-COMPLIANT, chosen by 龔建瑄 on 2026-11-17 after the Stage 7 live-period table. ***
It departs from the team protocol in three ways: institutional values at t-1 (locked: t-2), the model is
retrained every day (locked: frozen Phase 2 model), and the choice was made after seeing Phase 2 period
results. The frozen pipelines in `final/` are unchanged.

Each run:
  1. reads the original data plus the update folder; all-(-1) placeholder rows are dropped and other
     -1 placeholders (unpublished institutional values, ^TWII/TX_OI) are treated as missing;
  2. trains on every session up to the day before --date (all 100 stocks; labels = close > open from
     prices), with the `alpha__top_half` inputs/target/forest settings, institutional at t-1;
  3. averages the scores of forests with seeds 42, 64, 128, 256, 512 and writes 1 where the averaged
     predicted excess return is > 0 (the "natural" rule of Stage 6/7, not top_half).
Timing: session t-1's institutional net buying is published in the late afternoon of t-1 (it was present
in an 18:18 download, absent at 15:52). Download the update after it appears; the script stops if the
latest session's net-buy values are still missing. Foreign OWNERSHIP of t-1 appears about a day later,
so a missing t-1 ownership falls back to the t-2 value (a slow-moving field).
Live Stage 7 evidence (train to 2026-08-31, 51 sessions, natural rule): total +0.1555 vs +0.1184 for the
frozen alpha top_half; the difference is about one standard error, so it may be luck.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import add_all_stock_keys, add_alpha_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS, FinalPreprocessor, top_half_by_day, training_target
from members.jianxuan.stage5.s5_d_institutional_t1 import FIELDS, OWNERSHIP, institutional_at_lag
from members.jianxuan.stage7.live_period import load_inputs
from shared.data_loader import KEYS
from shared.features import build_f0_dataset
from shared.splits import E1_SEEDS
from shared.submission import write_submission

CONFIG = CONFIGS["alpha__top_half"]
FLOWS = ("institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
         "institutional_investors_trading_summary:投信買賣超股數")


def features_t1(market: pd.DataFrame, global_data: pd.DataFrame) -> pd.DataFrame:
    """F0 + alpha extras with the three institutional fields at t-1 (ownership falls back to t-2)."""
    f0 = build_f0_dataset(market, global_data)
    t1, t2 = institutional_at_lag(market, 1), institutional_at_lag(market, 2)
    t1 = t1.merge(t2[KEYS + ["foreign_ownership"]].rename(columns={"foreign_ownership": "_own_t2"}), on=KEYS)
    t1["foreign_ownership"] = t1["foreign_ownership"].fillna(t1.pop("_own_t2"))
    f0 = f0.drop(columns=list(FIELDS)).merge(t1, on=KEYS, how="left", validate="one_to_one")[f0.columns]
    return add_alpha_features(f0, market)


def check_inputs(market: pd.DataFrame, global_data: pd.DataFrame, target_ids: list[str], date: pd.Timestamp,
                 allow_missing: bool) -> pd.Timestamp:
    last = market["date"].max()
    if last >= date:
        raise ValueError(f"資料已包含 {last.date()}，不能預測 {date.date()}（不可用目標日當天或之後的資料）")
    if (date - last).days > 4:
        raise ValueError(f"最新資料是 {last.date()}，離 {date.date()} 太久；請先下載最新資料")
    latest = market.loc[(market["date"] == last) & market["stock_id"].isin(target_ids)]
    missing = latest[list(FLOWS)].isna().any(axis=1).sum()
    if missing:
        message = (f"{last.date()} 有 {missing} 檔目標股票的法人買賣超還沒公布（-1）。"
                   "法人資料大約傍晚才出來，請晚一點重新下載。")
        if not allow_missing:
            raise ValueError(message + " 若仍要預測，加 --allow-missing-institutional（缺值會用訓練資料中位數補）。")
        print("[警告] " + message, flush=True)
    g = global_data.loc[global_data["date"] == last]
    if g.empty or g["^TWII"].isna().any():
        print(f"[警告] global_data 沒有 {last.date()} 的加權指數（^TWII），excess_return_1d 會用較舊的大盤報酬。", flush=True)
    return last


def main(date: str, update_dir: Path, output: Path, like: Path, data_dir: Path, allow_missing: bool, rule: str) -> None:
    target_date = pd.Timestamp(date)
    if output.exists():
        raise FileExistsError(f"輸出檔已存在：{output}")
    market, global_data, target_ids = load_inputs(data_dir, update_dir)
    last = check_inputs(market, global_data, target_ids, target_date, allow_missing)

    ids = pd.read_csv(like, dtype=str).iloc[:, 0].tolist()            # official stock order of a previous file
    if sorted(ids) != sorted(target_ids):
        raise ValueError(f"{like} 的股票代號和 Top50 不一致")
    template = output.with_suffix(".template.csv")
    pd.DataFrame({"id": ids, date: 0}).to_csv(template, index=False)

    stock_ids = sorted(market["stock_id"].unique())
    extended = add_all_stock_keys(market, [date], stock_ids)
    features = features_t1(extended, global_data)
    prices = KEYS + ["etl:adj_open", "etl:adj_close"]
    train = join_features(market, features, prices)
    rows = features.loc[(features["date"] == target_date) & features["stock_id"].isin(target_ids)]
    rows = rows.sort_values(["date", "stock_id"]).reset_index(drop=True)
    if len(rows) != len(target_ids):
        raise ValueError(f"{date} 只有 {len(rows)} 檔目標股票的特徵")

    target, _ = training_target(train, CONFIG)
    pre = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(train)
    x, xt = pre.transform(train).to_numpy(), pre.transform(rows).to_numpy()
    start, per_seed = time.perf_counter(), []
    for seed in E1_SEEDS:
        per_seed.append(RandomForestRegressor(**RF_PARAMS, random_state=seed).fit(x, target).predict(xt))
        print(f"seed {seed}: 完成 ({time.perf_counter() - start:.0f}s)", flush=True)
    score = np.mean(per_seed, axis=0)
    if not np.isfinite(score).all():
        raise ValueError("預測分數有 NaN 或無限大")
    predicted = top_half_by_day(rows["date"], score) if rule == "top_half" else (score > 0).astype(int)
    predictions = rows[KEYS].assign(predicted_y=predicted)
    path = write_submission(predictions, template, output, target_ids)
    template.unlink()
    rows[KEYS].assign(score=score, predicted_y=predictions["predicted_y"]).to_csv(output.with_suffix(".scores.csv"), index=False)
    log = {"target_date": date, "train_end": str(last.date()), "train_rows": len(train), "seeds": list(E1_SEEDS),
           "ones": int(predictions["predicted_y"].sum()), "rule": "top_half: 25 highest mean scores" if rule == "top_half" else "1 if mean seed score > 0",
           "config": "alpha__top_half inputs/target, institutional t-1", "rf_params": RF_PARAMS,
           "update_dir": str(update_dir), "protocol_compliant": False}
    output.with_suffix(".json").write_text(json.dumps(log, ensure_ascii=False, indent=2, default=str) + "\n")
    print(f"完成：{date} 預測 50 檔，其中 {log['ones']} 檔填 1，訓練資料到 {last.date()} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", required=True, help="要預測的交易日 YYYY-MM-DD")
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "data_11_13")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--like", type=Path, default=PROJECT_ROOT / "submissions/jianxuan_rf_final_alpha_2026-11-17.csv",
                        help="之前的提交檔，用來取官方股票順序")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--allow-missing-institutional", action="store_true")
    parser.add_argument("--rule", choices=["natural", "top_half"], default="natural",
                        help="natural: 分數 > 0 填 1；top_half: 每天分數最高的 25 檔填 1")
    args = parser.parse_args()
    main(args.date, args.update_dir, args.output, args.like, args.data_dir, args.allow_missing_institutional, args.rule)
