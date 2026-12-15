"""Stock-session validation for the isolated W3 extension."""

import numpy as np
import pandas as pd

from audit import CLOSED, GLOBAL_COLUMNS, KEYS, clean_stock, intraday, validate_keys


def fix_sessions(stock, global_data):
    """Remove verified exchange closures without discarding their real global observations."""
    validate_keys(stock)
    if global_data.date.isna().any() or global_data.date.duplicated().any():
        raise ValueError("Expected unique global observation dates")
    placeholders, _, invalid = clean_stock(stock)
    closed = stock.date.isin(CLOSED)
    if not placeholders.equals(closed) or (invalid & ~closed).any():
        raise ValueError("Unexpected non-session row or invalid OHLC; resolve its provenance before rebuilding")
    if global_data[GLOBAL_COLUMNS].eq(-1).all(axis=1).any():
        raise ValueError("Unexpected all-field global placeholder inside the eligible source window")
    return stock.loc[~closed].copy(), global_data.copy()


def outcomes(stock):
    r = intraday(stock)
    if r.isna().any() or not np.isfinite(r).all():
        raise ValueError("A training outcome requires a valid completed candle")
    binary = r.gt(0).astype(int)
    if "y" in stock and not stock.y.eq(binary).all():
        raise ValueError("Supplied label and adjusted return direction disagree")
    return stock[KEYS].assign(realized_return=r, y=binary)
