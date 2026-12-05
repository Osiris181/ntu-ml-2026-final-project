"""Daily retrain-and-predict = daily/daily_retrain.py + Stage 8-A margin/day-trade features (session t-1).

    uv run python -m members.jianxuan.stage8.fetch_finmind --end YYYY-MM-DD   # FinMind data through t-1
    uv run python -m members.jianxuan.stage8.daily_retail --date 2026-11-19 --update-dir data_new \
        --output submissions/jianxuan_rf_daily_retail_2026-11-19.csv

Everything (input checks, training on all sessions before --date, 5-seed mean, file export) is
daily_retrain.main; only the feature builder and the config's extra fields are replaced.
NOT protocol-compliant (institutional t-1, daily retraining).
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.daily import daily_retrain
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from shared.data_loader import KEYS

FINMIND = PROJECT_ROOT / "data_finmind"
_base_features = daily_retrain.features_t1


def features_with_retail(market: pd.DataFrame, global_data: pd.DataFrame) -> pd.DataFrame:
    features = _base_features(market, global_data).merge(retail_features(market, FINMIND), on=KEYS,
                                                         how="left", validate="one_to_one")
    latest = features.loc[features["date"] == features["date"].max(), list(MARGIN + DAYTRADE)]
    print(f"{features['date'].max().date()} 新特徵缺值比例（各欄最大）：{latest.isna().mean().max():.3f}", flush=True)
    return features


daily_retrain.features_t1 = features_with_retail
daily_retrain.CONFIG = replace(daily_retrain.CONFIG, extra=daily_retrain.CONFIG.extra + MARGIN + DAYTRADE)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", required=True)
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "data_new")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--like", type=Path, default=PROJECT_ROOT / "submissions/jianxuan_rf_final_alpha_2026-11-17.csv")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--allow-missing-institutional", action="store_true")
    parser.add_argument("--rule", choices=["natural", "top_half"], default="natural")
    a = parser.parse_args()
    daily_retrain.main(a.date, a.update_dir, a.output, a.like, a.data_dir, a.allow_missing_institutional, a.rule)
