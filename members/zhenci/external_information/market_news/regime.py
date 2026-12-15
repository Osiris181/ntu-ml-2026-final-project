"""Derive and encode the prespecified N4 features from supplied index levels."""

import numpy as np
import pandas as pd

from common import BASE, GLOBAL_FILE, TX_CALENDAR
from shared.features import GLOBAL_MAX_AGE_DAYS
from shared.preprocessing import BaselinePreprocessor

FIELDS = ("taiex_cumulative_return_5", "taiex_cumulative_return_20", "taiex_return_std_20", "taiex_drawdown_20")


def taiwan_calendar(universe, *directories):
    audited = pd.read_csv(TX_CALENDAR, parse_dates=["trade_date"], usecols=["trade_date", "calendar_mismatch"])
    if len(audited) != 1459 or not audited.calendar_mismatch.eq(False).all() or audited.trade_date.duplicated().any():
        raise ValueError("Historical Taiwan session audit is incomplete")
    cutoff = audited.trade_date.max()
    # Read date keys only. Prediction features never need outcome prices here.
    parts = [pd.read_csv(folder / "market" / f"{stock}.csv", usecols=["date"], parse_dates=["date"]).date
             for folder in (BASE, *directories) for stock in universe]
    observed = pd.DatetimeIndex(pd.concat(parts).unique()).sort_values()
    if not observed[observed <= cutoff].equals(pd.DatetimeIndex(audited.trade_date).sort_values()):
        raise ValueError("Original stock-session dates differ from the independent historical audit")
    return observed


def levels(*directories):
    columns = ["date", "^TWII", "^VIX"]
    table = pd.concat([pd.read_csv(folder / GLOBAL_FILE, usecols=columns, parse_dates=["date"])
                       for folder in (BASE, *directories)], ignore_index=True).sort_values("date")
    if table.date.isna().any() or table.date.duplicated().any():
        raise ValueError("N4 expects concrete, non-overlapping daily global source dates")
    return table


def build_regime(dates, source, calendar):
    requested = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    calendar = pd.DatetimeIndex(calendar).sort_values()
    if (calendar.empty or calendar.hasnans or calendar.has_duplicates or calendar.tz is not None
            or requested.hasnans or requested.tz is not None or not requested.equals(requested.normalize())
            or source.date.isna().any() or source.date.duplicated().any()):
        raise ValueError("Invalid index, session or prediction date keys")
    price = pd.to_numeric(source.set_index("date")["^TWII"], errors="raise").reindex(calendar)
    price = price.where(np.isfinite(price) & price.gt(0))
    daily_return = price.div(price.shift()).sub(1)
    historical = pd.DataFrame(index=calendar)
    historical["latest_level"] = price
    historical["valid_levels_6"] = price.rolling(6, min_periods=0).count().astype(int)
    historical["valid_levels_21"] = price.rolling(21, min_periods=0).count().astype(int)
    historical["valid_levels_20"] = price.rolling(20, min_periods=0).count().astype(int)
    for window, count, field in ((5, 6, FIELDS[0]), (20, 21, FIELDS[1])):
        historical[field] = price.div(price.shift(window)).sub(1).where(historical[f"valid_levels_{count}"].eq(count))
    historical[FIELDS[2]] = daily_return.rolling(20, min_periods=20).std(ddof=0)
    historical[FIELDS[3]] = price.div(price.rolling(20, min_periods=20).max()).sub(1)
    source_values = historical.rename_axis("expected_source_date").reset_index()
    result = pd.merge_asof(pd.DataFrame({"date": requested}), source_values,
                           left_on="date", right_on="expected_source_date", direction="backward",
                           allow_exact_matches=False)
    result["index_age_days"] = (result.date - result.expected_source_date).dt.days
    result["anchor_eligible"] = result.index_age_days.le(GLOBAL_MAX_AGE_DAYS) & result.latest_level.notna()
    result["eligible_source_date"] = result.expected_source_date.where(result.anchor_eligible)
    result.loc[~result.anchor_eligible, list(FIELDS)] = np.nan
    return result.drop(columns="latest_level")


def append_block(raw, regime):
    block = regime.set_index("date")
    if not block.index.is_unique or not raw.date.isin(block.index).all():
        raise ValueError("Missing or repeated dates in the regime matrix")
    return pd.concat([raw, block.loc[raw.date, list(FIELDS)].set_axis(raw.index)], axis=1, verify_integrity=True)


def fit_state(train, baseline):
    pre = BaselinePreprocessor().fit(train)
    if pre.to_state() != baseline:
        raise ValueError("New fitting rows do not reproduce the archived F0 preprocessing")
    values = train[list(FIELDS)]
    medians = values.median()
    fields = medians.dropna().index.tolist()
    filled = values[fields].fillna(medians[fields])
    return {"f0": pre.to_state(), "fields": fields, "dropped_all_missing": list(medians[medians.isna()].index),
            "medians": medians[fields].to_dict(), "means": filled.mean().to_dict(),
            "scales": filled.std(ddof=0).replace(0, 1).to_dict()}


def transform(raw, state):
    fields = state["fields"]
    excluded = state["dropped_all_missing"]
    if (fields != [field for field in FIELDS if field not in excluded]
            or len(set(fields + excluded)) != len(FIELDS) or set(fields + excluded) != set(FIELDS)):
        raise ValueError("Frozen regime feature order differs")
    medians, means, scales = (pd.Series(state[name], dtype=float).reindex(fields)
                              for name in ("medians", "means", "scales"))
    if not np.isfinite(np.stack([medians, means, scales])).all() or scales.le(0).any():
        raise ValueError("Invalid frozen N4 preprocessing")
    f0 = BaselinePreprocessor.from_state(state["f0"]).transform(raw)
    added = (raw[fields].replace([np.inf, -np.inf], np.nan).fillna(medians) - means) / scales
    return pd.concat([f0, added], axis=1, verify_integrity=True)
