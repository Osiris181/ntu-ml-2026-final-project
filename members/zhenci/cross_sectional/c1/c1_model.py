"""Causal target-roster F0 representations, labels and frozen component inference."""

import numpy as np
import pandas as pd

from c1_common import ARMS, KEYS, align
from members.zhenci.ridge_regression.l3.train_l3 import taiex_thresholds
from shared.data_loader import validate_keys
from shared.features import build_f0_dataset
from shared.preprocessing import F0_FEATURES, NUMERIC_FEATURES

GLOBAL = ("vix_normalized", "nasdaq_return", "sp500_return", "taiex_return")
STOCK = tuple(c for c in NUMERIC_FEATURES if c not in GLOBAL)
MEANS = tuple("roster_mean_" + c for c in STOCK)
RELATIVE = tuple("roster_relative_" + c for c in STOCK)
SCHEMA = {"market": (GLOBAL + MEANS, "day_of_week"), "stock": (RELATIVE, "stock_id")}


def complete_roster(existing, dates, ids, market, globals_):
    """Create feature-only snapshots when the stored F0 lacks an expected roster key."""
    keys = pd.MultiIndex.from_product([sorted(pd.to_datetime(dates).unique()), ids], names=["date", "stock_id"]).to_frame(index=False)
    validate_keys(existing)
    expected = pd.MultiIndex.from_frame(keys[KEYS])
    present = pd.MultiIndex.from_frame(existing[KEYS])
    missing = keys.loc[~expected.isin(present), KEYS]
    observed = existing.loc[present.isin(expected), [*KEYS, *(c for c in F0_FEATURES if c != "stock_id")]]
    broadcast = [*GLOBAL, "day_of_week"]
    shared = observed[["date", *broadcast]].drop_duplicates().set_index("date")
    if not shared.index.is_unique:
        raise ValueError("The stored roster contains conflicting global or weekday values")
    rebuilt = []
    for (sid, day) in missing.itertuples(index=False, name=None):
        history = market.loc[market.stock_id.eq(sid) & market.date.lt(day)].sort_values("date").tail(20)
        one = pd.DataFrame({"stock_id": [sid], "date": [day]})
        snapshot = build_f0_dataset(pd.concat([history, one], ignore_index=True), globals_.loc[globals_.date.lt(day)])
        row = snapshot.loc[snapshot.date.eq(day)].copy()
        if day in shared.index:
            control = shared.loc[day]
            # Stored F0 passed through CSV serialization. Check the date-level
            # values within float tolerance before reusing their stored precision.
            np.testing.assert_allclose(row[list(GLOBAL)].iloc[0].to_numpy(dtype=float),
                                       control[list(GLOBAL)].to_numpy(dtype=float), rtol=1e-10, atol=1e-12, equal_nan=True)
            if row.day_of_week.item() != control.day_of_week:
                raise ValueError("Reconstructed weekday differs from stored F0")
            row[broadcast] = control.to_list()
        rebuilt.append(row)
    matrix = align(keys, pd.concat([observed, *rebuilt], ignore_index=True), exact=True)
    return matrix, missing


def representations(raw, roster_raw, ids):
    validate_keys(raw)
    validate_keys(roster_raw)
    if set(roster_raw.stock_id) != set(ids) or not roster_raw.groupby("date").size().eq(len(ids)).all():
        raise ValueError("C1 needs all feature snapshots for the fixed target roster")
    if set(raw.date) != set(roster_raw.date):
        raise ValueError("Stock and market feature dates disagree")
    broadcast = [*GLOBAL, "day_of_week"]
    if roster_raw.groupby("date")[broadcast].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting global or weekday values on the same date")
    stock = roster_raw[list(STOCK)].replace([np.inf, -np.inf], np.nan)
    averages = stock.groupby(roster_raw.date).mean().set_axis(MEANS, axis=1)
    counts = stock.groupby(roster_raw.date).count().add_prefix("available_")
    globals_ = roster_raw[["date", *broadcast]].drop_duplicates().set_index("date")
    market = globals_.join(averages, validate="one_to_one").reset_index()
    out = raw[KEYS].copy()
    center = averages.reindex(raw.date).to_numpy(dtype=float)
    value = raw[list(STOCK)].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float) - center
    out[list(RELATIVE)] = value
    return market, out, counts.reset_index()


def components(targets, ids):
    validate_keys(targets)
    if not np.isfinite(targets.realized_return).all():
        raise ValueError("Target data must contain only genuine finite outcomes")
    basket = targets.loc[targets.stock_id.isin(ids)].groupby("date").realized_return.agg(mu="mean", target_outcomes="size")
    coverage = basket.reindex(sorted(targets.date.unique())).rename_axis("date")
    coverage["target_outcomes"] = coverage.target_outcomes.fillna(0).astype(int)
    rows = targets.join(coverage.mu, on="date")
    eligible = rows.loc[rows.mu.notna()].copy()
    eligible["residual"] = eligible.realized_return - eligible.mu
    np.testing.assert_allclose(eligible.mu + eligible.residual, eligible.realized_return, atol=1e-14, rtol=0)
    return eligible, coverage.reset_index()


class Preprocessor:
    """The shared L3 median, population-scaling and one-hot rules on a component's schema."""

    def __init__(self, component, state=None):
        self.component = component
        self.fields, self.categorical = SCHEMA[component]
        self.state = state

    def numbers(self, frame):
        return frame[list(self.fields)].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)

    def fit(self, frame):
        numbers = self.numbers(frame)
        medians = numbers.median()
        if medians.isna().any():
            raise ValueError("A C1 component has an all-missing training feature")
        filled = numbers.fillna(medians)
        categories = sorted(frame[self.categorical].fillna("Unknown").astype(str).unique())
        self.state = {"component": self.component, "fields": list(self.fields), "categorical": self.categorical,
                      "medians": medians.tolist(), "means": filled.mean().tolist(),
                      "scales": filled.std(ddof=0).replace(0, 1).tolist(), "categories": categories}
        return self

    def transform(self, frame):
        state = self.state
        if state is None or (state["component"], state["fields"], state["categorical"]) != (self.component, list(self.fields), self.categorical):
            raise ValueError("Incompatible frozen C1 component preprocessor")
        median, mean, scale = [pd.Series(state[k], index=self.fields) for k in ("medians", "means", "scales")]
        numerical = (self.numbers(frame).fillna(median) - mean) / scale
        labels = frame[self.categorical].fillna("Unknown").astype(str)
        category = {f"{self.categorical}={k}": labels.eq(k).to_numpy(dtype=float) for k in state["categories"]}
        data = pd.concat([numerical, pd.DataFrame(category, index=frame.index)], axis=1).reset_index(drop=True)
        if not np.isfinite(data.to_numpy()).all():
            raise ValueError("Nonfinite transformed component inputs")
        return data


def compose(roster_raw, ids, fitted, delta):
    market, stock, coverage = representations(roster_raw, roster_raw, ids)
    x, z = (fitted[component]["pre"].transform(raw) for component, raw in (("market", market), ("stock", stock)))
    yhat = {}
    for part, matrix in (("market", x), ("stock", z)):
        for weight in ("uniform", "recent"):
            estimator = fitted[part][weight]
            if matrix.columns.tolist() != list(estimator.feature_names_in_):
                raise ValueError("Frozen component encoded feature order differs")
            yhat[part, weight] = estimator.predict(matrix)
    results = []
    threshold = taiex_thresholds(roster_raw.taiex_return.to_numpy(), delta)
    for arm, (mw, sw) in ARMS.items():
        market_return = stock.date.map(pd.Series(yhat["market", mw], index=market.date))
        relative_raw = pd.Series(yhat["stock", sw], index=stock.index)
        relative = relative_raw - relative_raw.groupby(stock.date).transform("mean")
        reconstructed = market_return + relative
        np.testing.assert_allclose(relative.groupby(stock.date).mean(), 0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(reconstructed.groupby(stock.date).mean(), market_return.groupby(stock.date).first(), rtol=0, atol=1e-14)
        fields = stock[KEYS].assign(predicted_market=market_return, relative_raw=relative_raw, predicted_relative=relative,
                                    predicted_return=reconstructed)
        for rule, limit in (("B", threshold), ("A", 0.)):
            results.append(fields.assign(arm=f"{arm}-{rule}", decision_threshold=limit, predicted_y=(reconstructed > limit).astype(int)))
    return pd.concat(results, ignore_index=True), coverage
