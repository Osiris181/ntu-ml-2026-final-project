"""Stage 9 shared code: extra feature groups, model specs, and a CV runner that saves per-row scores.

Base = the deployed daily model (Stage 8-A): alpha target, institutional fields at t-1, + MARGIN + DAYTRADE,
RandomForestRegressor(RF_PARAMS). NOT protocol-compliant (institutional t-1), same as the deployed model.
Every spec changes ONE thing against that base. Scores of each spec are saved per (fold, seed, row) so that
decision rules and ensembles can be evaluated afterwards without retraining (s9_eval.py).

Feature timing (all per stock, by trading-session index; publication times not independently verified):
  VOL       rank_atr        same-date percentile of atr_normalized (ATR[t-1]/close[t-1])
            atr_rel60       atr_normalized / its mean over the 60 rows ending at t (all values are t-1 based)
            rank_abs_ret    same-date percentile of |daily_return_1d| (t-1)
            gap_1d          open[t-1] / close[t-2] - 1
            rank_abs_gap    same-date percentile of |gap_1d|
  REVENUE   monthly revenue of month M is treated as known from the 11th of M+1 (legal deadline: the 10th);
            rev_yoy, rev_mom, rev_yoy_3m (3-month sum vs a year earlier), rev_yoy_accel (yoy - previous yoy),
            rank_rev_yoy, rev_fresh (1 within 7 calendar days after the assumed availability date)
  FUTURES   stock futures day session t-1 (92 of 100 stocks; others missing -> median imputed):
            fut_oi_change (total OI t-1 vs t-2), fut_oi_rel20, fut_volume_ratio (contracts x 2000 / stock volume),
            fut_basis_change (max-volume contract's return t-1 minus the stock's daily_return_1d)
  NIGHT     stock futures night session ending 05:00 on t (FinMind data from 2024-01-23 only):
            night_return (max-volume contract, vs previous day close), night_return_rel (minus same-date mean)
  NEWS      GDELT DOC 2.0 (English-name query per company; fetch_gdelt.py). Window = UTC calendar days from the
            previous session's date through t-1 (UTC day t-1 ends 08:00 Taiwan time on t):
            news_volume_rel30 (articles per day in the window / mean per day over the 30 days before it),
            news_tone (article-weighted tone in the window, missing without articles), news_tone_rel90 (minus the
            stock's 90-day weighted tone), news_any (any article), rank_news_volume_rel30
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.daily.daily_retrain import CONFIG as DAILY, features_t1
from members.jianxuan.final.cv import join_features
from members.jianxuan.final.model import RF_PARAMS, FinalPreprocessor, intraday_returns, training_target
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from members.jianxuan.stage8.s8_b_twse_groups import GROUPS as TWSE_GROUPS, twse_features
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS, FOLDS, split_market

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FINMIND = PROJECT_ROOT / "data_finmind"
BASE = replace(DAILY, extra=DAILY.extra + MARGIN + DAYTRADE)
SBL = TWSE_GROUPS["sbl"]
VOL = ("rank_atr", "atr_rel60", "rank_abs_ret", "gap_1d", "rank_abs_gap")
REVENUE = ("rev_yoy", "rev_mom", "rev_yoy_3m", "rev_yoy_accel", "rank_rev_yoy", "rev_fresh")
FUTURES = ("fut_oi_change", "fut_oi_rel20", "fut_volume_ratio", "fut_basis_change")
NIGHT = ("night_return", "night_return_rel")
NEWS = ("news_volume_rel30", "news_tone", "news_tone_rel90", "news_any", "rank_news_volume_rel30")


def _rank(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("date")[column].rank(pct=True)


def _ratio(a, b):
    return (a / b.where(b != 0)).replace([np.inf, -np.inf], np.nan)


def vol_features(market: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    m = market[KEYS + ["etl:adj_open", "etl:adj_close"]].sort_values(["stock_id", "date"])
    gap = m["etl:adj_open"] / m.groupby("stock_id")["etl:adj_close"].shift(1) - 1
    m = m[KEYS].assign(gap_1d=gap.groupby(m["stock_id"]).shift(1))           # session t-1 gap -> row t
    out = base[KEYS + ["atr_normalized", "daily_return_1d"]].merge(m, on=KEYS, how="left", validate="one_to_one")
    out = out.sort_values(["stock_id", "date"])
    out["atr_rel60"] = _ratio(out["atr_normalized"], out.groupby("stock_id")["atr_normalized"]
                              .transform(lambda s: s.rolling(60, min_periods=20).mean()))
    out["abs_ret"], out["abs_gap"] = out["daily_return_1d"].abs(), out["gap_1d"].abs()
    out["rank_atr"] = _rank(out, "atr_normalized")
    out["rank_abs_ret"], out["rank_abs_gap"] = _rank(out, "abs_ret"), _rank(out, "abs_gap")
    return out[KEYS + list(VOL)]


def revenue_features(market: pd.DataFrame, finmind_dir: Path = FINMIND) -> pd.DataFrame:
    rev = pd.read_csv(finmind_dir / "revenue.csv", dtype={"stock_id": str})
    rev = rev.sort_values(["stock_id", "revenue_year", "revenue_month"]).drop_duplicates(
        ["stock_id", "revenue_year", "revenue_month"], keep="last")
    month = pd.to_datetime(dict(year=rev["revenue_year"], month=rev["revenue_month"], day=1))
    rev = rev.assign(month=month).set_index(["stock_id", "month"])["revenue"].astype(float)
    full = rev.groupby(level=0).apply(lambda s: s.droplevel(0).asfreq("MS")).rename("revenue").reset_index()
    by = full.groupby("stock_id")["revenue"]
    full["rev_yoy"] = _ratio(full["revenue"], by.shift(12)) - 1
    full["rev_mom"] = _ratio(full["revenue"], by.shift(1)) - 1
    s3 = by.transform(lambda s: s.rolling(3, min_periods=3).sum())
    full["rev_yoy_3m"] = _ratio(s3, s3.groupby(full["stock_id"]).shift(12)) - 1
    full["rev_yoy_accel"] = full["rev_yoy"] - full.groupby("stock_id")["rev_yoy"].shift(1)
    full["available"] = full["month"] + pd.offsets.MonthBegin(1) + pd.Timedelta(days=10)    # the 11th of M+1
    full = full.dropna(subset=["revenue"]).sort_values("available")
    keys = market[KEYS].sort_values("date")
    out = pd.merge_asof(keys, full[["stock_id", "available", "rev_yoy", "rev_mom", "rev_yoy_3m", "rev_yoy_accel"]],
                        left_on="date", right_on="available", by="stock_id", direction="backward",
                        allow_exact_matches=True)
    out["rev_fresh"] = ((out["date"] - out["available"]).dt.days <= 7).astype(float).where(out["available"].notna())
    out["rank_rev_yoy"] = _rank(out, "rev_yoy")
    return out[KEYS + list(REVENUE)]


def _futures(finmind_dir: Path, session: str) -> pd.DataFrame:
    f = pd.read_csv(finmind_dir / "futures.csv", dtype={"stock_id": str, "contract_date": str}, parse_dates=["date"])
    f = f.loc[f["trading_session"] == session]
    f = f.loc[(f["volume"] > 0) | (f["open_interest"] > 0)]
    top = f.sort_values("volume").groupby(KEYS).tail(1).set_index(KEYS)          # max-volume contract
    total = f.groupby(KEYS)[["volume", "open_interest"]].sum()
    return pd.DataFrame({"spread_per": top["spread_per"], "volume": total["volume"],
                         "oi": total["open_interest"]}).reset_index()


def futures_features(market: pd.DataFrame, base: pd.DataFrame, finmind_dir: Path = FINMIND) -> pd.DataFrame:
    day = _futures(finmind_dir, "position")
    m = market[KEYS + ["price:成交股數", "etl:adj_close"]].sort_values(["stock_id", "date"]).reset_index(drop=True)
    m = m.merge(day, on=KEYS, how="left", validate="one_to_one")
    by = m.groupby("stock_id", sort=False)
    stock_ret = m["etl:adj_close"] / by["etl:adj_close"].shift(1) - 1
    s = pd.DataFrame(index=m.index)
    s["fut_oi_change"] = _ratio(m["oi"], by["oi"].shift(1)) - 1
    s["fut_oi_rel20"] = _ratio(m["oi"], by["oi"].transform(lambda x: x.rolling(20, min_periods=10).mean()))
    s["fut_volume_ratio"] = _ratio(m["volume"] * 2000, m["price:成交股數"])
    s["fut_basis_change"] = m["spread_per"] / 100 - stock_ret
    out = m[KEYS].copy()
    out[list(FUTURES)] = s.groupby(m["stock_id"], sort=False).shift(1).replace([np.inf, -np.inf], np.nan)
    return out


def night_features(market: pd.DataFrame, finmind_dir: Path = FINMIND) -> pd.DataFrame:
    """Night session ENDING on date t (05:00), i.e. known before 09:00 on t: joined on the same date."""
    night = _futures(finmind_dir, "after_market")
    out = market[KEYS].merge(night[KEYS + ["spread_per"]], on=KEYS, how="left", validate="one_to_one")
    out["night_return"] = out.pop("spread_per") / 100
    out["night_return_rel"] = out["night_return"] - out.groupby("date")["night_return"].transform("mean")
    return out[KEYS + list(NIGHT)]


def news_features(market: pd.DataFrame, finmind_dir: Path = FINMIND) -> pd.DataFrame:
    g = pd.read_csv(finmind_dir / "gdelt.csv", dtype={"stock_id": str}, parse_dates=["date"])
    g["volume"] = g["volume"].fillna(0)
    g["tv"] = g["tone"].fillna(0) * g["volume"]
    days = pd.date_range("2019-10-01", market["date"].max())
    cum = {}
    for s_id, x in g.groupby("stock_id"):
        x = x.set_index("date")[["volume", "tv"]].reindex(days, fill_value=0).cumsum()
        cum[s_id] = x
    keys = market[KEYS].sort_values(["stock_id", "date"]).copy()
    keys["prev"] = keys.groupby("stock_id")["date"].shift(1)
    out = []
    for s_id, k in keys.groupby("stock_id"):
        if s_id not in cum:
            out.append(k[KEYS])
            continue
        c = cum[s_id]
        end = k["date"] - pd.Timedelta(days=1)                       # UTC day t-1
        start = k["prev"] - pd.Timedelta(days=1)                     # sum over days prev .. t-1
        def at(d, col):
            return c[col].reindex(d).to_numpy()
        vol = at(end, "volume") - at(start, "volume")
        tv = at(end, "tv") - at(start, "tv")
        ndays = (end - start).dt.days.to_numpy()
        base_vol = (at(start, "volume") - at(start - pd.Timedelta(days=30), "volume")) / 30
        tv90 = at(end, "tv") - at(end - pd.Timedelta(days=90), "tv")
        v90 = at(end, "volume") - at(end - pd.Timedelta(days=90), "volume")
        f = k[KEYS].copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            f["news_volume_rel30"] = (vol / ndays) / np.where(base_vol > 0, base_vol, np.nan)
            f["news_tone"] = np.where(vol > 0, tv / vol, np.nan)
            f["news_tone_rel90"] = f["news_tone"] - np.where(v90 > 0, tv90 / v90, np.nan)
        f["news_any"] = (vol > 0).astype(float)
        out.append(f)
    out = pd.concat(out, ignore_index=True)
    out["rank_news_volume_rel30"] = _rank(out, "news_volume_rel30")
    return out[KEYS + list(NEWS)].replace([np.inf, -np.inf], np.nan)


GROUP_FIELDS = {"wyckoff": WYCKOFF, "sbl": SBL, "vol": VOL, "revenue": REVENUE, "futures": FUTURES, "night": NIGHT,
                "news": NEWS}


def build_features(market: pd.DataFrame, global_data: pd.DataFrame, groups: set[str],
                   finmind_dir: Path = FINMIND) -> pd.DataFrame:
    base = features_t1(market, global_data).merge(retail_features(market, finmind_dir), on=KEYS, how="left",
                                                   validate="one_to_one")
    parts = []
    if "wyckoff" in groups:
        parts.append(wyckoff_features(market))
    if "sbl" in groups:
        parts.append(twse_features(market, finmind_dir)[KEYS + list(SBL)])
    if "vol" in groups:
        parts.append(vol_features(market, base))
    if "revenue" in groups:
        parts.append(revenue_features(market, finmind_dir))
    if "futures" in groups:
        parts.append(futures_features(market, base, finmind_dir))
    if "night" in groups:
        parts.append(night_features(market, finmind_dir))
    if "news" in groups:
        parts.append(news_features(market, finmind_dir))
    for p in parts:
        base = base.merge(p, on=KEYS, how="left", validate="one_to_one")
    return base.sort_values(["date", "stock_id"]).reset_index(drop=True)


@dataclass(frozen=True)
class Spec:
    """One change against BASE. model: rf | lgbm | cat; target: alpha | volnorm; weight: none | inv_atr."""
    groups: tuple[str, ...] = ()
    model: str = "rf"
    params: dict = field(default_factory=dict)
    clip: float = 0.04
    target: str = "alpha"
    volnorm_clip: float = 3.0
    weight: str = "none"

    def extra(self) -> tuple[str, ...]:
        return tuple(f for g in self.groups for f in GROUP_FIELDS[g])


LGBM_A = dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=400, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0)
LGBM_B = dict(n_estimators=800, learning_rate=0.02, num_leaves=7, min_child_samples=1000, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0)
CAT_A = dict(iterations=800, depth=6, learning_rate=0.03, l2_leaf_reg=5.0, rsm=0.5)

SPECS = {
    "base": Spec(),
    # 9-A hyperparameters (base = min_samples_leaf 100, max_features sqrt)
    **{f"rf_l{leaf}_{name}": Spec(params={"min_samples_leaf": leaf, "max_features": mf})
       for leaf in (25, 50, 100, 200, 400) for name, mf in (("sqrt", "sqrt"), ("f02", 0.2), ("f04", 0.4))
       if not (leaf == 100 and name == "sqrt")},
    "rf_l100_ms03": Spec(params={"max_samples": 0.3}),
    # 9-C/9-D volatility tilt and tail rows (target / weight / features)
    "vol": Spec(groups=("vol",)),
    "clip02": Spec(clip=0.02),
    "clip08": Spec(clip=0.08),
    "volnorm": Spec(target="volnorm"),
    "w_invatr": Spec(weight="inv_atr"),
    # 9-F other learners on the same inputs and target
    "lgbm_a": Spec(model="lgbm", params=LGBM_A),
    "lgbm_b": Spec(model="lgbm", params=LGBM_B),
    "cat_a": Spec(model="cat", params=CAT_A),
    # 9-G ensemble members (feature-set variants)
    "wyckoff": Spec(groups=("wyckoff",)),
    "sbl_wyckoff": Spec(groups=("sbl", "wyckoff")),
    # 9-H other free data
    "revenue": Spec(groups=("revenue",)),
    "futures": Spec(groups=("futures",)),
    "news": Spec(groups=("news",)),
}


def _model(spec: Spec, seed: int):
    if spec.model == "rf":
        return RandomForestRegressor(**{**RF_PARAMS, **spec.params}, random_state=seed)
    if spec.model == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**spec.params, random_state=seed, n_jobs=8, verbose=-1)
    if spec.model == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**spec.params, random_seed=seed, thread_count=8, verbose=0, allow_writing_files=False)
    raise ValueError(spec.model)


def _atr(frame: pd.DataFrame, fill: float) -> np.ndarray:
    return frame["atr_normalized"].astype(float).fillna(fill).clip(lower=1e-3).to_numpy()


def fit_predict(spec: Spec, train: pd.DataFrame, valid: pd.DataFrame, seed: int) -> np.ndarray:
    config = replace(BASE, extra=BASE.extra + spec.extra(), clip=spec.clip if spec.target == "alpha" else 1.0)
    target, _ = training_target(train, config)
    fill = float(train["atr_normalized"].median())
    if spec.target == "volnorm":
        target = np.clip(target / _atr(train, fill), -spec.volnorm_clip, spec.volnorm_clip)
    weight = None
    if spec.weight == "inv_atr":
        weight = 1 / _atr(train, fill)
        weight = weight / weight.mean()
    pre = FinalPreprocessor(config.extra, config.drop).fit(train)
    model = _model(spec, seed)
    model.fit(pre.transform(train).to_numpy(), target, sample_weight=weight)
    scores = model.predict(pre.transform(valid).to_numpy())
    return scores * _atr(valid, fill) if spec.target == "volnorm" else scores


def run_spec(name: str, spec: Spec, market, features, target_ids, folds=FOLDS, seeds=E1_SEEDS) -> pd.DataFrame:
    out = []
    for fold in folds:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        train = join_features(train_rows, features, KEYS + ["etl:adj_open", "etl:adj_close"])
        valid = join_features(valid_rows, features, KEYS)                               # no prices or labels
        for seed in seeds:
            start = time.perf_counter()
            scores = fit_predict(spec, train, valid, seed)
            out.append(valid[KEYS].assign(fold=fold.name, seed=seed, score=scores))
            print(f"{name:16s} {fold.name} seed {seed:3d}  {time.perf_counter() - start:6.1f}s", flush=True)
    return pd.concat(out, ignore_index=True)


def realized(market: pd.DataFrame) -> pd.DataFrame:
    return market.assign(r=intraday_returns(market))[KEYS + ["r"]]
