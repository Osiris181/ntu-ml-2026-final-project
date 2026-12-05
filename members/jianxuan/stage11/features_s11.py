"""Lagged adjusted-price features for the Stage 11 overnight/intraday experiment."""
import numpy as np
import pandas as pd

from members.jianxuan.stage11.ema.features import geometry
from shared.data_loader import KEYS, validate_keys

TUG = ("overnight_ret_1d", "cum_overnight_5d", "cum_overnight_20d",
       "cum_intraday_5d", "cum_intraday_20d", "tug_of_war_20d", "rank_tug_of_war_20d")
STRUCTURE = ("stock_ema21_bear_reject", "trendline_break_zscore_20d")
OHLC = {f"etl:adj_{name}": name for name in ("open", "high", "low", "close")}


def make_features(market):
    """Calculate each stock's end-of-session values and shift once to its next session."""
    validate_keys(market)
    raw = market[KEYS + list(OHLC)].rename(columns=OHLC).sort_values(["stock_id", "date"])
    parts = []
    for _, group in raw.groupby("stock_id", sort=False):
        prices = group[list(OHLC.values())].where(group[list(OHLC.values())] > 0)
        overnight = prices.open.div(prices.close.shift(1))
        intraday = prices.close.div(prices.open)
        values = pd.DataFrame({"overnight_ret_1d": overnight - 1}, index=group.index)
        for window in (5, 20):
            for name, gross in (("overnight", overnight), ("intraday", intraday)):
                values[f"cum_{name}_{window}d"] = np.expm1(np.log(gross).rolling(window).sum().to_numpy())
        values["tug_of_war_20d"] = values.cum_intraday_20d - values.cum_overnight_20d
        chart = geometry(prices)
        values["stock_ema21_bear_reject"] = chart.taiex_ema21_rejection
        values["trendline_break_zscore_20d"] = chart.trendline_break_zscore
        parts.append(pd.concat([group[KEYS], values.shift(1)], axis=1))
    panel = pd.concat(parts, ignore_index=True)
    panel["rank_tug_of_war_20d"] = panel.groupby("date").tug_of_war_20d.rank(pct=True)
    return panel[KEYS + list(TUG + STRUCTURE)].sort_values(["date", "stock_id"]).reset_index(drop=True)
