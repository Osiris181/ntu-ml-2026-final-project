"""E3 features: candlestick/VSA, choppiness/volume dry-up, and daily market features.

Every stock feature for prediction date t uses only that stock's sessions
t-1 and earlier: each raw series is shifted by one session *within stock*
before any rolling window. Nothing here changes shared/ or E1/E2 code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from shared.data_loader import KEYS
from shared.features import GLOBAL_MAX_AGE_DAYS

OPEN, HIGH, LOW, CLOSE, VOLUME = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close", "price:成交股數"
EPS = 1e-8

# Part 1 of the task. VolRatio is F0 `relative_volume_20d` (volume[t-1] / mean(volume[t-20..t-1])),
# which is exactly the requested definition. The requested `avg_trade_size_ratio` is identical to
# F0 `trade_size_ratio_20d`, which every model already has, so it is not added twice.
VSA_KLINE_FEATURES = (
    "body_ratio", "signed_body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
    "churn_body", "vsa_absorption", "vol_lower_pinbar",
    "intraday_return_mag", "vol_marubozu_thrust",
    "dist_20d_high", "dist_20d_low",
)
# Corrected, lagged versions of the "choppiness + volume dry-up" idea.
CHOPPY_FEATURES = (
    "choppiness_5d",          # direction reversals among the last 5 close-to-close changes (0..4)
    "vol_dry_up_ratio",       # mean(volume[t-5..t-1]) / mean(volume[t-20..t-1])
    "vol_shrinking_3d",       # 1 if volume fell three sessions in a row: v[t-4] > v[t-3] > v[t-2] > v[t-1]
    "bottom_dry_up_signal",   # (2 of last 3 changes down) & vol_shrinking_3d, times max(0, 1 - vol_dry_up_ratio)
    "choppy_rally_warning",   # (2 of last 3 changes up) & vol_shrinking_3d
)
# Cross-sectional relative features reused from E2 for the stock-alpha model.
RELATIVE_FEATURES = ("excess_return_1d", "rank_intraday_return_1d", "rank_relative_volume_20d", "rank_foreign_net_buy_ratio")
GLOBAL_F0 = ("vix_normalized", "nasdaq_return", "sp500_return", "taiex_return")
BETA_FEATURES = (
    *GLOBAL_F0, "kospi_return", "tx_oi_change",
    "xs_mean_intraday_return_1d", "xs_mean_daily_return_1d",
    "xs_mean_relative_volume_20d", "xs_mean_lower_shadow_ratio",
)


def _lagged(market: pd.DataFrame) -> pd.DataFrame:
    """Per-stock previous-session OHLCV, aligned to prediction date t."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m.groupby("stock_id", sort=False)
    out = m[KEYS].copy()
    for name, col in (("o", OPEN), ("h", HIGH), ("l", LOW), ("c", CLOSE), ("v", VOLUME)):
        out[name] = by[col].shift(1)
    return out


def _roll(values: pd.Series, stock: pd.Series, window: int, how: str) -> pd.Series:
    return values.groupby(stock, sort=False).transform(lambda s: getattr(s.rolling(window, min_periods=window), how)())


def stock_features_e3(market: pd.DataFrame, relative_volume: pd.DataFrame) -> pd.DataFrame:
    """Return KEYS + VSA_KLINE_FEATURES + CHOPPY_FEATURES.

    `relative_volume` holds KEYS + F0 `relative_volume_20d` (already lagged by the shared builder).
    """
    x = _lagged(market)
    o, h, l, c, v, sid = x["o"], x["h"], x["l"], x["c"], x["v"], x["stock_id"]
    rng = (h - l) + EPS
    x["body_ratio"] = (c - o).abs() / rng
    x["signed_body_ratio"] = (c - o) / rng
    x["upper_shadow_ratio"] = (h - np.maximum(o, c)) / rng
    x["lower_shadow_ratio"] = (np.minimum(o, c) - l) / rng
    x["intraday_return_mag"] = (c - o).abs() / (o + EPS)
    x["_range_pct"] = (h - l) / (o + EPS)
    high20, low20 = _roll(h, sid, 20, "max"), _roll(l, sid, 20, "min")
    x["dist_20d_high"] = (c - high20) / (high20 + EPS)
    x["dist_20d_low"] = (c - low20) / (low20 + EPS)

    # Choppiness / dry-up. d is the close-to-close change ending at t-1 (c[t-1] - c[t-2]).
    d = c - c.groupby(sid, sort=False).shift(1)
    sign = np.sign(d)
    reversal = (sign * sign.groupby(sid, sort=False).shift(1) < 0).astype(float)
    reversal[sign.isna() | sign.groupby(sid, sort=False).shift(1).isna()] = np.nan
    x["choppiness_5d"] = _roll(reversal, sid, 4, "sum")      # 4 adjacent pairs = last 5 changes
    down3 = _roll((d < 0).astype(float).where(d.notna()), sid, 3, "sum")
    up3 = _roll((d > 0).astype(float).where(d.notna()), sid, 3, "sum")
    x["vol_dry_up_ratio"] = _roll(v, sid, 5, "mean") / (_roll(v, sid, 20, "mean") + EPS)
    dv = v - v.groupby(sid, sort=False).shift(1)
    falls = _roll((dv < 0).astype(float).where(dv.notna()), sid, 3, "sum")
    x["vol_shrinking_3d"] = (falls == 3).astype(float).where(falls.notna())
    x["bottom_dry_up_signal"] = ((down3 == 2) & (x["vol_shrinking_3d"] == 1)).astype(float) * (1 - x["vol_dry_up_ratio"]).clip(lower=0)
    x["choppy_rally_warning"] = ((up3 == 2) & (x["vol_shrinking_3d"] == 1)).astype(float)
    x.loc[down3.isna() | falls.isna(), ["bottom_dry_up_signal", "choppy_rally_warning"]] = np.nan

    x = x.merge(relative_volume[KEYS + ["relative_volume_20d"]], on=KEYS, how="left", validate="one_to_one")
    vr = x["relative_volume_20d"]
    x["churn_body"] = vr * (1 - x["body_ratio"])
    x["vsa_absorption"] = vr / (x["_range_pct"] + 0.005)
    x["vol_lower_pinbar"] = vr * x["lower_shadow_ratio"]
    x["vol_marubozu_thrust"] = vr * x["signed_body_ratio"] * x["intraday_return_mag"]
    cols = list(VSA_KLINE_FEATURES + CHOPPY_FEATURES)
    x[cols] = x[cols].replace([np.inf, -np.inf], np.nan)
    return x[KEYS + cols].sort_values(["date", "stock_id"]).reset_index(drop=True)


def strict_prior_return(dates: pd.Series, global_data: pd.DataFrame, column: str) -> np.ndarray:
    """Latest observation dated strictly before t (max five days old), as a change vs. the previous observation.

    Same rule as shared F0 globals: ^KS11 and TX_OI rows dated t are never used for t.
    """
    source = global_data.sort_values("date")
    obs = pd.DataFrame({"source_date": source["date"], "value": pd.to_numeric(source[column], errors="raise")}).dropna()
    obs["feature"] = (obs["value"] / obs["value"].shift(1) - 1).replace([np.inf, -np.inf], np.nan)
    frame = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates))}).reset_index(drop=True)
    order = frame.sort_values("date")
    aligned = pd.merge_asof(order, obs, left_on="date", right_on="source_date", direction="backward",
                            allow_exact_matches=False, tolerance=pd.Timedelta(days=GLOBAL_MAX_AGE_DAYS))
    result = np.empty(len(frame))
    result[order.index.to_numpy()] = aligned["feature"].to_numpy()
    return result


def daily_market_features(features: pd.DataFrame, global_data: pd.DataFrame) -> pd.DataFrame:
    """One row per date: strict-prior globals plus cross-sectional means of lagged stock features.

    `features` must contain every stock's row for each date (all 100 stocks, not just
    the training or target subset), each already using only pre-t data.
    """
    by_date = features.groupby("date")
    daily = by_date[list(GLOBAL_F0)].first()
    for name in ("intraday_return_1d", "daily_return_1d", "relative_volume_20d", "lower_shadow_ratio"):
        daily[f"xs_mean_{name}"] = by_date[name].mean()
    daily = daily.reset_index()
    daily["kospi_return"] = strict_prior_return(daily["date"], global_data, "^KS11")
    daily["tx_oi_change"] = strict_prior_return(daily["date"], global_data, "TX_OI")
    return daily[["date", *BETA_FEATURES]]


def daily_mean_return(train: pd.DataFrame) -> pd.Series:
    """Equal-weight mean intraday return of the *training* rows on each training date."""
    r = (train[CLOSE] - train[OPEN]) / train[OPEN]
    return r.groupby(train["date"]).mean()


class DailyScaler:
    """Median-impute and standardize daily features, fitted on training dates only."""

    def fit(self, frame: pd.DataFrame) -> "DailyScaler":
        x = frame.loc[:, list(BETA_FEATURES)]
        self.medians_ = x.median()
        if self.medians_.isna().any():
            raise ValueError("All-missing daily feature in training")
        filled = x.fillna(self.medians_)
        self.means_, self.scales_ = filled.mean(), filled.std(ddof=0).replace(0, 1)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame.loc[:, list(BETA_FEATURES)].fillna(self.medians_)
        return ((x - self.means_) / self.scales_).to_numpy()
