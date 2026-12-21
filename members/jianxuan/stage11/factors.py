"""Stage 11 causal factor panel. Build across the entire stock universe before scoring Top50."""
from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loader import KEYS

EXTRA = ("rank_margin_foreign_divergence", "rank_daytrade_clv", "rank_down_up_vol20",
         "rank_sbl_excess_momentum")
SBL_PREV = "SBLShortSalesPreviousDayBalance"
SBL_CUR = "SBLShortSalesCurrentDayBalance"
SUPPLEMENT = Path(__file__).resolve().parents[3] / "results/jianxuan_stage11_inputs/sbl_supplement.csv"


def enrich(features, market, finmind_dir):
    """Retain input key order; every factor at t uses market observations ending at t−1."""
    sbl = pd.read_csv(Path(finmind_dir) / "sbl.csv", usecols=KEYS + [SBL_PREV, SBL_CUR],
                      dtype={"stock_id": str}, parse_dates=["date"])
    if SUPPLEMENT.exists():
        extra = pd.read_csv(SUPPLEMENT, dtype={"stock_id": str}, parse_dates=["date"])
        missing = ~pd.MultiIndex.from_frame(extra[KEYS]).isin(pd.MultiIndex.from_frame(sbl[KEYS]))
        sbl = pd.concat([sbl, extra.loc[missing, sbl.columns]], ignore_index=True)
    cols = ["etl:adj_close", "etl:adj_high", "etl:adj_low", "price:成交股數"]
    m = market[KEYS + cols].merge(sbl, on=KEYS, how="left", validate="one_to_one")
    m = m.sort_values(["stock_id", "date"]).reset_index(drop=True)
    stock = m.stock_id
    close, high, low, volume = (m[c] for c in cols)
    m["clv"] = (2 * close - high - low) / (high - low).where(high > low)
    m["sbl_change"] = (m[SBL_CUR] - m[SBL_PREV]) / m[SBL_PREV].where(m[SBL_PREV] > 0)
    daily_return = close.groupby(stock).pct_change(fill_method=None)
    # Conditional sample standard deviations over exactly the prior 20 stock sessions.
    def conditional_sd(series):
        return series.groupby(stock).transform(lambda x: x.rolling(20, min_periods=2).std())
    down = conditional_sd(daily_return.where(daily_return < 0))
    up = conditional_sd(daily_return.where(daily_return > 0))
    full = daily_return.notna().groupby(stock).transform(lambda x: x.rolling(20).sum()).eq(20)
    m["asym"] = (down / up.where(up > 0)).where(full)
    total_volume = volume.groupby(m.date).sum(min_count=1)
    gate = pd.DataFrame({"gate_volume": total_volume / total_volume.rolling(20).mean(),
                         "gate_breadth": np.sign(daily_return).groupby(m.date).mean()}).shift(1)
    cols_to_lag = ["clv", "sbl_change", "asym"]
    m[cols_to_lag] = m.groupby("stock_id")[cols_to_lag].shift(1)
    out = features.merge(m[KEYS + cols_to_lag], on=KEYS, how="left", validate="one_to_one")
    out = out.sort_values(["stock_id", "date"])
    momentum = out.groupby("stock_id").excess_return_1d.transform(lambda x: x.rolling(5).sum())
    values = (out.rank_margin_change_ratio - out.rank_foreign_net_buy_ratio, out.daytrade_ratio * out.clv,
              out.asym, out.sbl_change * momentum)
    for col, value in zip(EXTRA, values):
        out[col] = value.replace([np.inf, -np.inf], np.nan).groupby(out.date).rank(pct=True)
    additions = out[KEYS + list(EXTRA)].merge(gate, left_on="date", right_index=True, validate="many_to_one")
    return features.merge(additions, on=KEYS, how="left", validate="one_to_one")
