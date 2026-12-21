"""The two frozen Random Forest configurations of 龔建瑄 (both use the `top_half` decision rule).

Self-contained: depends only on `shared/`, `final/features.py` and scikit-learn.

regressor__top_half (CV 0.000785)
  inputs  : the 21 shared F0 fields
  target  : intraday return, clipped at the training rows' 1st/99th percentiles
alpha__top_half (CV 0.000812)
  inputs  : F0 without the 4 global-market fields and day_of_week, plus 11 candlestick/VSA and
            4 cross-stock relative features (features.ALPHA_EXTRA)
  target  : intraday return minus that training date's mean over all training stocks, clipped +-0.04

Shared by both: training-row median imputation + standardization, stock_id one-hot,
RandomForestRegressor(**RF_PARAMS), and `top_half`: per date, the floor(n/2) highest
predicted values get 1, the rest 0.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.features import ALPHA_EXTRA, GLOBAL_F0
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor

RF_PARAMS = {
    "n_estimators": 300, "max_depth": None, "min_samples_leaf": 100,
    "max_features": "sqrt", "bootstrap": True, "n_jobs": -1,
}
OPEN, CLOSE = "etl:adj_open", "etl:adj_close"
DECISION_RULE = "top_half: per date, 1 for the floor(n/2) highest predicted values (ties by row order), else 0"


@dataclass(frozen=True)
class Config:
    config_id: str
    extra: tuple[str, ...]
    drop: tuple[str, ...]
    target: str                      # "clipped_return" | "alpha"
    clip: float                      # quantile for clipped_return, absolute bound for alpha
    cv: float                        # recorded mean CV (E4), for documentation and checks


CONFIGS = {
    "regressor__top_half": Config("regressor__top_half", (), (), "clipped_return", 0.01, 0.000785),
    "alpha__top_half": Config("alpha__top_half", ALPHA_EXTRA, GLOBAL_F0 + ("day_of_week",), "alpha", 0.04, 0.000812),
}


def config_state(config_id: str) -> dict:
    """JSON-normalized configuration, as stored in summaries and manifests."""
    return json.loads(json.dumps(asdict(CONFIGS[config_id])))


def intraday_returns(frame: pd.DataFrame) -> np.ndarray:
    return ((frame[CLOSE] - frame[OPEN]) / frame[OPEN]).to_numpy(dtype=float)


def top_half_by_day(dates, scores) -> np.ndarray:
    """1 for the floor(n/2) highest scores of each date, else 0. Rows should be sorted by (date, stock_id)."""
    frame = pd.DataFrame({"date": np.asarray(dates), "score": np.asarray(scores, dtype=float)})
    if frame["score"].isna().any():
        raise ValueError("Scores must not be missing")
    rank = frame.groupby("date")["score"].rank(method="first", ascending=False)
    size = frame.groupby("date")["score"].transform("size")
    return (rank <= size // 2).to_numpy().astype(int)


class FinalPreprocessor:
    """Shared BaselinePreprocessor on F0, plus training-row median/scale for extra numeric fields,
    then dropping the listed fields (and their one-hot columns). Column order matches E3/E4."""

    def __init__(self, extra: tuple[str, ...] = (), drop: tuple[str, ...] = ()):
        self.extra, self.drop = tuple(extra), tuple(drop)

    def _keep(self, column: str) -> bool:
        return column not in self.drop and not any(column.startswith(f"{d}=") for d in self.drop)

    def _extra(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[:, list(self.extra)].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)

    def fit(self, train: pd.DataFrame) -> "FinalPreprocessor":
        self.base_ = BaselinePreprocessor().fit(train.loc[:, list(F0_FEATURES)])
        if self.extra:
            extra = self._extra(train)
            self.medians_ = extra.median()
            if self.medians_.isna().any():
                raise ValueError(f"All-missing extra feature(s): {self.medians_.index[self.medians_.isna()].tolist()}")
            filled = extra.fillna(self.medians_)
            self.means_, self.scales_ = filled.mean(), filled.std(ddof=0).replace(0, 1)
        self._set_names()
        return self

    def _set_names(self) -> None:
        self.feature_names_ = [c for c in (*self.base_.feature_names_, *self.extra) if self._keep(c)]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        parts = [self.base_.transform(frame.loc[:, list(F0_FEATURES)])]
        if self.extra:
            parts.append((self._extra(frame).fillna(self.medians_) - self.means_) / self.scales_)
        return pd.concat(parts, axis=1).loc[:, self.feature_names_]

    def to_state(self) -> dict:
        state = {"format_version": 1, "base": self.base_.to_state(), "extra": list(self.extra),
                 "drop": list(self.drop), "feature_names": list(self.feature_names_)}
        if self.extra:
            for key, attr in (("medians", "medians_"), ("means", "means_"), ("scales", "scales_")):
                state[key] = [float(getattr(self, attr)[name]) for name in self.extra]
        return state

    @classmethod
    def from_state(cls, state: dict) -> "FinalPreprocessor":
        if state.get("format_version") != 1:
            raise ValueError("Unsupported preprocessing state version")
        p = cls(tuple(state["extra"]), tuple(state["drop"]))
        p.base_ = BaselinePreprocessor.from_state(state["base"])
        if p.extra:
            for key, attr in (("medians", "medians_"), ("means", "means_"), ("scales", "scales_")):
                values = np.asarray(state[key], dtype=float)
                if values.shape != (len(p.extra),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid preprocessing {key}")
                setattr(p, attr, pd.Series(values, index=list(p.extra)))
        p._set_names()
        if p.feature_names_ != state["feature_names"]:
            raise ValueError("Preprocessing output columns changed")
        return p


@dataclass
class FittedModel:
    config: Config
    preprocessor: FinalPreprocessor
    forest: RandomForestRegressor
    target_info: dict

    def scores(self, rows: pd.DataFrame) -> np.ndarray:
        return self.forest.predict(self.preprocessor.transform(rows).to_numpy())

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Binary predictions; `rows` must hold every target stock of each date."""
        return top_half_by_day(rows["date"], self.scores(rows))


def training_target(train: pd.DataFrame, config: Config) -> tuple[np.ndarray, dict]:
    returns = intraday_returns(train)
    if not np.isfinite(returns).all():
        raise ValueError("Training rows need finite adjusted open/close")
    if config.target == "clipped_return":
        low, high = np.quantile(returns, [config.clip, 1 - config.clip])          # training rows only
        return np.clip(returns, low, high), {"clip_low": float(low), "clip_high": float(high)}
    if config.target == "alpha":
        r = pd.Series(returns, index=train.index)
        day_mean = r.groupby(train["date"]).mean()                                 # training dates only
        alpha = returns - train["date"].map(day_mean).to_numpy()
        return np.clip(alpha, -config.clip, config.clip), {"clip_low": -config.clip, "clip_high": config.clip}
    raise ValueError(config.target)


def fit(train: pd.DataFrame, seed: int, config_id: str) -> FittedModel:
    """Fit preprocessing, target transform and forest on `train` only (rows sorted by date, stock_id)."""
    config = CONFIGS[config_id]
    target, info = training_target(train, config)
    preprocessor = FinalPreprocessor(config.extra, config.drop).fit(train)
    x = preprocessor.transform(train).to_numpy()
    forest = RandomForestRegressor(**RF_PARAMS, random_state=seed).fit(x, target)
    return FittedModel(config, preprocessor, forest, info)
