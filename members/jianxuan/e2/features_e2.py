"""Member-owned E2 features and preprocessing for the Random Forest track.

All extra features are built from the shared F0 file (itself causal) or from
global rows whose timing was checked in this folder's README. Nothing here
changes the shared F0 definition.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loader import KEYS
from shared.features import GLOBAL_MAX_AGE_DAYS
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor

DERIVED_FEATURES = (
    "excess_return_1d",          # stock daily return minus TAIEX daily return, both t-1
    "overnight_gap_1d",          # open[t-1] / close[t-2] - 1, recovered from two F0 fields
    "rank_intraday_return_1d",   # same-date percentile rank across all stocks
    "rank_relative_volume_20d",
    "rank_foreign_net_buy_ratio",
    "vix_diff_1d",               # change between the two latest eligible VIX observations
    "inst_sync",                 # foreign + investment-trust net-buy ratio (t-2)
    "foreign_net_buy_ma3", "foreign_net_buy_ma5",
    "trust_net_buy_ma3", "trust_net_buy_ma5",
)
US_OVERNIGHT_FEATURES = ("us_nasdaq_overnight", "us_sp500_overnight", "us_vix_overnight", "us_vix_change_overnight")
US_SERIES = {"us_nasdaq_overnight": "^IXIC", "us_sp500_overnight": "^GSPC"}


def _divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b).replace([np.inf, -np.inf], np.nan)


def add_derived_features(f0: pd.DataFrame) -> pd.DataFrame:
    """Add features computed only from F0 values of the same or earlier rows of a stock."""
    out = f0.sort_values(["stock_id", "date"]).copy()
    out["excess_return_1d"] = out["daily_return_1d"] - out["taiex_return"]
    out["overnight_gap_1d"] = _divide(1 + out["daily_return_1d"], 1 + out["intraday_return_1d"]) - 1
    for column in ("intraday_return_1d", "relative_volume_20d", "foreign_net_buy_ratio"):
        # Every stock's F0 row for date t uses only pre-t data, so a same-date rank is causal.
        out[f"rank_{column}"] = out.groupby("date")[column].rank(pct=True)
    by_stock = out.groupby("stock_id", sort=False)
    out["vix_diff_1d"] = out["vix_normalized"] - by_stock["vix_normalized"].shift(1)
    out["inst_sync"] = out["foreign_net_buy_ratio"] + out["trust_net_buy_ratio"]
    for source, name in (("foreign_net_buy_ratio", "foreign_net_buy"), ("trust_net_buy_ratio", "trust_net_buy")):
        for window in (3, 5):
            out[f"{name}_ma{window}"] = by_stock[source].transform(
                lambda s, w=window: s.rolling(w, min_periods=w).mean()
            )
    return out.sort_values(["date", "stock_id"]).reset_index(drop=True)


KLINE_FEATURES = (
    "upper_shadow_ratio",       # (high - max(open, close)) / (high - low), session t-1
    "lower_shadow_ratio",       # (min(open, close) - low) / (high - low), session t-1
    "vol_spike_lower_shadow",   # relative_volume_20d (t-1) x lower_shadow_ratio (t-1)
    "dist_to_20d_high",         # close[t-1] / max(high[t-20..t-1]) - 1
    "dist_to_20d_low",          # close[t-1] / min(low[t-20..t-1]) - 1
)
VSA_FEATURES = (
    "churn_body",               # relative_volume_20d x (1 - |close-open| / (high-low)), t-1
    "vsa_absorption",           # relative_volume_20d / ((high-low)/open + 0.005), t-1
)


def add_kline_features(features: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Candlestick-shape and 20-session range features from each stock's previous sessions only."""
    m = market.sort_values(["stock_id", "date"]).loc[:, KEYS].copy()
    by = market.sort_values(["stock_id", "date"]).groupby("stock_id", sort=False)
    o, c, h, l = (by[col].shift(1) for col in ("etl:adj_open", "etl:adj_close", "etl:adj_high", "etl:adj_low"))
    span = (h - l).where(lambda s: s > 0)  # zero range -> undefined ratio -> missing
    m["upper_shadow_ratio"] = (h - np.maximum(o, c)) / span
    m["lower_shadow_ratio"] = (np.minimum(o, c) - l) / span
    high20 = h.groupby(m["stock_id"]).transform(lambda s: s.rolling(20, min_periods=20).max())
    low20 = l.groupby(m["stock_id"]).transform(lambda s: s.rolling(20, min_periods=20).min())
    m["dist_to_20d_high"] = _divide(c, high20) - 1
    m["dist_to_20d_low"] = _divide(c, low20) - 1
    m["body_ratio"] = (c - o).abs() / span
    m["range_pct"] = _divide(h - l, o)
    out = features.merge(m, on=KEYS, how="left", validate="one_to_one")
    out["vol_spike_lower_shadow"] = out["relative_volume_20d"] * out["lower_shadow_ratio"]
    # VSA "effort vs. result": heavy volume with a small candle body / narrow range.
    out["churn_body"] = out["relative_volume_20d"] * (1 - out["body_ratio"])
    out["vsa_absorption"] = out["relative_volume_20d"] / (out["range_pct"] + 0.005)
    return out.drop(columns=["body_ratio", "range_pct"])


def us_overnight_features(dates: pd.Series, global_data: pd.DataFrame) -> pd.DataFrame:
    """US values from the latest global row dated on or before t.

    In the supplied global CSV a row dated t holds the US session that closed
    before Taiwan's open on t (README: correlation and spot checks). Same-date
    TAIEX/KOSPI in that row are *not* used here because they close after 09:00.
    """
    source = global_data.sort_values("date")
    frame = pd.DataFrame({"date": sorted(pd.Series(dates).unique())})
    series = dict(US_SERIES)
    for feature, column in {**series, "us_vix_overnight": "^VIX"}.items():
        values = pd.to_numeric(source[column], errors="raise")
        obs = pd.DataFrame({"source_date": source["date"], "value": values}).dropna()
        if feature == "us_vix_overnight":
            obs["feature"] = obs["value"] / 100
            obs["change"] = obs["feature"].diff()
        else:
            obs["feature"] = _divide(obs["value"], obs["value"].shift(1)) - 1
        aligned = pd.merge_asof(
            frame[["date"]], obs, left_on="date", right_on="source_date", direction="backward",
            allow_exact_matches=True, tolerance=pd.Timedelta(days=GLOBAL_MAX_AGE_DAYS),
        )
        frame[feature] = aligned["feature"].to_numpy()
        if feature == "us_vix_overnight":
            frame["us_vix_change_overnight"] = aligned["change"].to_numpy()
    return frame


def build_e2_features(f0: pd.DataFrame, global_path: Path, market: pd.DataFrame | None = None) -> pd.DataFrame:
    global_data = pd.read_csv(global_path, parse_dates=["date"])
    out = add_derived_features(f0)
    if market is not None:
        out = add_kline_features(out, market)
    out = out.merge(us_overnight_features(out["date"], global_data), on="date", how="left", validate="many_to_one")
    if out[KEYS].duplicated().any():
        raise ValueError("Duplicate stock/date keys after E2 feature build")
    return out


def code_prefix(stock_ids: pd.Series) -> pd.Series:
    """First two digits of the stock code: a rough industry grouping, not an official sector."""
    return stock_ids.astype(str).str[:2]


class E2Preprocessor:
    """Shared F0 preprocessing plus fold-fitted median/scale for extra numeric fields.

    stock_mode: "onehot" (E1 behaviour), "drop" (no stock identity), or
    "prefix" (one-hot of the two-digit code prefix learned from training rows).
    """

    def __init__(self, extra_numeric: tuple[str, ...] = (), stock_mode: str = "onehot"):
        if stock_mode not in {"onehot", "drop", "prefix"}:
            raise ValueError(f"Unknown stock_mode {stock_mode}")
        self.extra_numeric = tuple(extra_numeric)
        self.stock_mode = stock_mode

    def fit(self, train: pd.DataFrame) -> "E2Preprocessor":
        self.base_ = BaselinePreprocessor().fit(train.loc[:, list(F0_FEATURES)])
        if self.extra_numeric:
            extra = self._extra(train)
            self.medians_ = extra.median()
            if self.medians_.isna().any():
                raise ValueError(f"All-missing extra feature(s): {self.medians_.index[self.medians_.isna()].tolist()}")
            filled = extra.fillna(self.medians_)
            self.means_ = filled.mean()
            self.scales_ = filled.std(ddof=0).replace(0, 1)
        if self.stock_mode == "prefix":
            self.prefixes_ = tuple(sorted(code_prefix(train["stock_id"]).unique()))
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = self.base_.transform(frame.loc[:, list(F0_FEATURES)])
        if self.stock_mode != "onehot":
            out = out.loc[:, [c for c in out.columns if not c.startswith("stock_id=")]]
        parts = [out]
        if self.stock_mode == "prefix":
            prefix = code_prefix(frame["stock_id"])
            parts.append(pd.DataFrame(
                {f"code_prefix={p}": prefix.eq(p).to_numpy(dtype=float) for p in self.prefixes_}, index=frame.index
            ))
        if self.extra_numeric:
            parts.append((self._extra(frame).fillna(self.medians_) - self.means_) / self.scales_)
        return pd.concat(parts, axis=1)

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)

    def _extra(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[:, list(self.extra_numeric)].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
