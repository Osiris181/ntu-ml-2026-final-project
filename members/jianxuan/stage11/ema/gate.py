"""EMA21 regime gate with a rejection-day long cap calibrated inside each training period."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shared.data_loader import load_metadata
from shared.evaluation import OPEN, CLOSE

ROOT = Path(__file__).resolve().parents[4]
REJECTION = "taiex_ema21_rejection"
FIELDS = ["gate_volume", "gate_breadth", "vix_normalized", "sp500_return", "nasdaq_return",
          "taiex_below_ema21", "taiex_distance", "taiex_ema21_slope", REJECTION]


def daily(frame):
    grouped = frame.groupby("date", sort=True)[FIELDS]
    if grouped.nunique(dropna=False).gt(1).any().any():
        raise ValueError("EMA gate requires one market observation per day")
    return grouped.first().replace([np.inf, -np.inf], np.nan)


def probabilities(train, labels, valid):
    if labels.nunique() == 1:
        return np.full(len(valid), float(labels.iloc[0]))
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=1., max_iter=300))
    model.fit(train, labels)
    return model.predict_proba(valid)[:, 1]


def counts(probability):
    return np.select([probability < .45, probability > .55], [15, 32], default=25)


def rejection_cap(train, market, label, target_ids):
    """Compare two capped policies using a fixed lagged momentum expert on the inner dates."""
    split = int(len(market) * .8)
    if split <= 5:
        raise ValueError("Insufficient history for purged inner split")
    inner_valid = market.iloc[split:]
    prob = probabilities(market.iloc[:split-5], label.iloc[:split-5], inner_valid)
    limit = pd.Series(counts(prob), index=inner_valid.index)
    days = inner_valid.index[inner_valid[REJECTION].eq(1)]
    sample = train.loc[train.date.isin(days) & train.stock_id.isin(target_ids)].copy()
    # Days with trading halts lack an official 50-stock comparison.
    sample = sample[sample.groupby("date").stock_id.transform("size").eq(len(target_ids))]
    if sample.empty:
        return 15
    sample = sample.sort_values(["date", "momentum_5d", "stock_id"], ascending=[True, False, True],
                                na_position="last")
    rank = sample.groupby("date").cumcount() + 1
    realized = sample[CLOSE] / sample[OPEN] - 1
    gain = {}
    for cap in (12, 15):
        up = rank.le(sample.date.map(limit).clip(upper=cap))
        gain[cap] = ((2 * up.astype(int) - 1) * realized).groupby(sample.date).mean().mean()
    return 12 if gain[12] > gain[15] else 15


def predict(train, valid):
    """Return row-aligned long counts with market inputs strictly prior to each forecast."""
    if train.date.max() >= valid.date.min() or train.duplicated(["date", "stock_id"]).any():
        raise ValueError("Overlapping date windows or duplicate training keys")
    market, future = daily(train), daily(valid)
    realized = train[CLOSE] / train[OPEN] - 1
    if not np.isfinite(realized).all() or train[OPEN].le(0).any():
        raise ValueError("Invalid training return")
    label = realized.groupby(train.date).mean().reindex(market.index).gt(0)
    target_ids, _ = load_metadata(ROOT / "data")
    cap = rejection_cap(train, market, label, target_ids)
    base = counts(probabilities(market, label, future))
    limited = np.where(future[REJECTION].eq(1), np.minimum(base, cap), base)
    return valid.date.map(pd.Series(limited, index=future.index)).to_numpy(dtype=int)
