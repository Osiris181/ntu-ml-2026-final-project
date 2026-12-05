"""Extra features for `alpha__top_half` and the shared-data assembly used by every final config.

The 15 extra features copy the E2/E3 formulas exactly (members/jianxuan/e2/features_e2.py,
e3/features_e3.py) so CV and the Phase 1 file are reproduced bit for bit. Every value for date t
uses only sessions t-1 and earlier of each stock (or the F0 values of date t, which are already
lagged), so a same-date cross-stock rank is causal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loader import KEYS, load_global, load_market, load_metadata, validate_keys
from shared.features import build_f0_dataset
from shared.submission import load_submission_template
from shared.updated_features import combine_feature_history, load_updated_market

OPEN, HIGH, LOW, CLOSE, VOLUME = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close", "price:成交股數"
EPS = 1e-8
VSA_KLINE_FEATURES = (
    "body_ratio", "signed_body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
    "churn_body", "vsa_absorption", "vol_lower_pinbar",
    "intraday_return_mag", "vol_marubozu_thrust",
    "dist_20d_high", "dist_20d_low",
)
RELATIVE_FEATURES = ("excess_return_1d", "rank_intraday_return_1d", "rank_relative_volume_20d", "rank_foreign_net_buy_ratio")
ALPHA_EXTRA = VSA_KLINE_FEATURES + RELATIVE_FEATURES
GLOBAL_F0 = ("vix_normalized", "nasdaq_return", "sp500_return", "taiex_return")


def _roll(values: pd.Series, stock: pd.Series, window: int, how: str) -> pd.Series:
    return values.groupby(stock, sort=False).transform(lambda s: getattr(s.rolling(window, min_periods=window), how)())


def vsa_kline_features(market: pd.DataFrame, f0: pd.DataFrame) -> pd.DataFrame:
    """KEYS + VSA_KLINE_FEATURES from each stock's previous session (t-1) and 20-session window."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m.groupby("stock_id", sort=False)
    x = m[KEYS].copy()
    o, h, l, c = (by[col].shift(1) for col in (OPEN, HIGH, LOW, CLOSE))
    sid = x["stock_id"]
    rng = (h - l) + EPS
    x["body_ratio"] = (c - o).abs() / rng
    x["signed_body_ratio"] = (c - o) / rng
    x["upper_shadow_ratio"] = (h - np.maximum(o, c)) / rng
    x["lower_shadow_ratio"] = (np.minimum(o, c) - l) / rng
    x["intraday_return_mag"] = (c - o).abs() / (o + EPS)
    range_pct = (h - l) / (o + EPS)
    high20, low20 = _roll(h, sid, 20, "max"), _roll(l, sid, 20, "min")
    x["dist_20d_high"] = (c - high20) / (high20 + EPS)
    x["dist_20d_low"] = (c - low20) / (low20 + EPS)
    x["_range_pct"] = range_pct
    x = x.merge(f0[KEYS + ["relative_volume_20d"]], on=KEYS, how="left", validate="one_to_one")
    vr = x["relative_volume_20d"]
    x["churn_body"] = vr * (1 - x["body_ratio"])
    x["vsa_absorption"] = vr / (x["_range_pct"] + 0.005)
    x["vol_lower_pinbar"] = vr * x["lower_shadow_ratio"]
    x["vol_marubozu_thrust"] = vr * x["signed_body_ratio"] * x["intraday_return_mag"]
    cols = list(VSA_KLINE_FEATURES)
    x[cols] = x[cols].replace([np.inf, -np.inf], np.nan)
    return x[KEYS + cols]


def relative_features(f0: pd.DataFrame) -> pd.DataFrame:
    """KEYS + RELATIVE_FEATURES. Ranks are over every stock present on the date (must be all 100)."""
    out = f0[KEYS].copy()
    out["excess_return_1d"] = f0["daily_return_1d"] - f0["taiex_return"]
    for column in ("intraday_return_1d", "relative_volume_20d", "foreign_net_buy_ratio"):
        out[f"rank_{column}"] = f0.groupby("date")[column].rank(pct=True)
    return out


def add_alpha_features(f0: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    out = f0.merge(relative_features(f0), on=KEYS, how="left", validate="one_to_one")
    out = out.merge(vsa_kline_features(market, f0), on=KEYS, how="left", validate="one_to_one")
    return out.sort_values(["date", "stock_id"]).reset_index(drop=True)


def add_all_stock_keys(market: pd.DataFrame, dates: list[str], stock_ids: list[str]) -> pd.DataFrame:
    """Add an empty future row for EVERY stock (not only the 50 targets) on each template date.

    Lagged features of date t only need sessions before t; the empty row just carries the key.
    All stocks get one so same-date ranks are over the same universe as in training.
    """
    required = pd.MultiIndex.from_product([stock_ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    present = pd.MultiIndex.from_frame(market[KEYS])
    missing = required.loc[~pd.MultiIndex.from_frame(required).isin(present)].copy()
    if missing.empty:
        return market
    latest = market.groupby("stock_id")["date"].max()
    # A date inside a stock's observed history without a row (e.g. a trading halt) stays absent,
    # exactly as in training; target stocks are checked separately by predict.template_rows.
    missing = missing.loc[missing["date"] > missing["stock_id"].map(latest)]
    if missing.empty:
        return market
    if missing["stock_id"].duplicated().any():
        raise ValueError("Several future dates for one stock need the intervening real sessions first")
    placeholders = pd.DataFrame({column: np.nan for column in market.columns}, index=missing.index)
    placeholders[KEYS] = missing[KEYS]
    extended = pd.concat([market, placeholders], ignore_index=True)
    validate_keys(extended)
    return extended


PRICE_INDEXES = ("^VIX", "^IXIC", "^GSPC", "^TWII", "^KS11")


def clean_update(market: pd.DataFrame, global_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treat placeholder values in a data update as missing (prediction inputs only).

    `updated_data_7_Nov` has one date (2026-10-23) where every column of every stock is -1, and
    `^TWII`/`TX_OI` are -1 in the global file. A stock row whose values are all -1 is removed, so
    that session is skipped like a halt; a non-positive price index becomes NaN, which the shared
    strict-prior rule then skips. Any other non-positive price is an error, not silently dropped.
    """
    values = market.drop(columns=KEYS)
    market = market.loc[~values.eq(-1).all(axis=1)].reset_index(drop=True)
    if (market[[OPEN, HIGH, LOW, CLOSE, VOLUME]] <= 0).any().any():
        raise ValueError("Update has non-positive prices or volume outside all-(-1) placeholder rows")
    global_data = global_data.copy()
    columns = [c for c in PRICE_INDEXES if c in global_data.columns]
    global_data[columns] = global_data[columns].where(global_data[columns] > 0)
    return market, global_data


def training_features(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(market with labels, F0 + alpha extras) from the original supplied data only."""
    market = load_market(data_dir)
    f0 = build_f0_dataset(market, load_global(data_dir))
    return market, add_alpha_features(f0, market)


def prediction_features(data_dir: Path, update_dir: Path, template: Path) -> pd.DataFrame:
    """F0 + alpha extras for every stock on the template dates, from original + updated inputs."""
    target_ids, stock_ids = load_metadata(data_dir)
    _, dates = load_submission_template(template, target_ids)
    updated_market, updated_global = clean_update(load_updated_market(update_dir, stock_ids), load_global(update_dir))
    market, global_data = combine_feature_history(load_market(data_dir), updated_market,
                                                  load_global(data_dir), updated_global)
    market = add_all_stock_keys(market, dates, stock_ids)
    f0 = build_f0_dataset(market, global_data)
    return add_alpha_features(f0, market)
