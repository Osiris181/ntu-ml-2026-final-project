"""US-sector overnight features for each Taiwan stock.

Timing: a US session dated d (US local date) closes at 04:00-05:00 Taipei time on d+1,
before Taiwan opens at 09:00. For Taiwan date t we use the latest US session dated
strictly before t (calendar), at most five days old. That is the session that closed
just before Taiwan's open on t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from shared.features import GLOBAL_MAX_AGE_DAYS

SECTOR_OF_INDUSTRY = {
    "半導體業": "^SOX",
    "電腦及週邊設備業": "XLK", "電子零組件業": "XLK", "其他電子業": "XLK", "通信網路業": "XLK",
    "光電業": "XLK", "電子通路業": "XLK", "資訊服務業": "XLK",
    "金融保險業": "XLF",
    "航運業": "IYT",
}
DEFAULT_SECTOR = "SPY"
US_RETURN_FEATURES = ("us_sec_return", "us_sec_intraday", "us_sec_excess_return")
US_KLINE_FEATURES = ("us_sec_signed_body", "us_sec_upper_shadow", "us_sec_lower_shadow", "us_sec_range")


def session_features(us: pd.DataFrame) -> pd.DataFrame:
    """Per ticker and US date: return, intraday return, candle shape; plus excess return vs SPY."""
    us = us.sort_values(["ticker", "us_date"]).copy()
    prev = us.groupby("ticker")["close"].shift(1)
    rng = (us["high"] - us["low"]).where(lambda s: s > 0)
    us["us_sec_return"] = us["close"] / prev - 1
    us["us_sec_intraday"] = us["close"] / us["open"] - 1
    us["us_sec_signed_body"] = (us["close"] - us["open"]) / rng
    us["us_sec_upper_shadow"] = (us["high"] - np.maximum(us["open"], us["close"])) / rng
    us["us_sec_lower_shadow"] = (np.minimum(us["open"], us["close"]) - us["low"]) / rng
    us["us_sec_range"] = (us["high"] - us["low"]) / prev
    spy = us.loc[us["ticker"] == DEFAULT_SECTOR].set_index("us_date")["us_sec_return"]
    us["us_sec_excess_return"] = us["us_sec_return"] - us["us_date"].map(spy)
    return us


def us_sector_features(keys: pd.DataFrame, industry: pd.Series, us: pd.DataFrame) -> pd.DataFrame:
    """keys: stock_id, date. Returns keys + US_RETURN_FEATURES + US_KLINE_FEATURES."""
    sessions = session_features(us)
    out = keys[["stock_id", "date"]].copy()
    out["ticker"] = out["stock_id"].map(industry).map(SECTOR_OF_INDUSTRY).fillna(DEFAULT_SECTOR)
    cols = list(US_RETURN_FEATURES + US_KLINE_FEATURES)
    parts = []
    for ticker, rows in out.groupby("ticker"):
        s = sessions.loc[sessions["ticker"] == ticker, ["us_date", *cols]].sort_values("us_date")
        rows = rows.sort_values("date")
        aligned = pd.merge_asof(rows, s, left_on="date", right_on="us_date", direction="backward",
                                allow_exact_matches=False, tolerance=pd.Timedelta(days=GLOBAL_MAX_AGE_DAYS))
        parts.append(aligned.drop(columns="us_date"))
    return pd.concat(parts).drop(columns="ticker").sort_values(["date", "stock_id"]).reset_index(drop=True)
