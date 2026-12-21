"""Daily retrain-and-predict = stage8/daily_retail.py + Stage 8-C Wyckoff fields (session t-1, price data only).

    uv run python -m members.jianxuan.stage8.daily_retail_wyckoff --date 2026-11-24 --update-dir data_new \
        --output submissions/jianxuan_rf_daily_retail_wyckoff_2026-11-24.csv

Stage 9 candidate "+ Wyckoff": CV natural +0.000043 (12/15), live 9/1-11/18 +0.0117 (SE 0.0080) vs daily_retail.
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
from members.jianxuan.stage8 import daily_retail  # noqa: F401  (patches daily_retrain with 8-A margin/day-trade)
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS

_retail_features = daily_retrain.features_t1


def features_with_wyckoff(market: pd.DataFrame, global_data: pd.DataFrame) -> pd.DataFrame:
    return _retail_features(market, global_data).merge(wyckoff_features(market), on=KEYS, how="left",
                                                       validate="one_to_one")


daily_retrain.features_t1 = features_with_wyckoff
daily_retrain.CONFIG = replace(daily_retrain.CONFIG, extra=daily_retrain.CONFIG.extra + WYCKOFF)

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
