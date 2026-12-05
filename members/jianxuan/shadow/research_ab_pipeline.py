"""Round-1 pipeline for PREREG_RESEARCH_ABCD: method A (flip-value corrector) and method B (recalibrator).

    .venv/bin/python -m members.jianxuan.shadow.research_ab_pipeline run-method-a --model ridge
    .venv/bin/python -m members.jianxuan.shadow.research_ab_pipeline run-method-b --model logit
    (--dry-run builds and checks every panel without fitting any second-layer model)

Rules fixed by the pre-registration, enforced here:
  * deploy-first only: 5 RF seeds are averaged before the 0/1 decision (seed-level numbers are diagnostics only);
  * inputs are cut at 2025-12-31 (see abcd_inner.load); only 2023-2025 CV is read, never 2026;
  * the registered hash of PREREG_RESEARCH_ABCD.md is checked before anything runs.
Outputs: results/jianxuan_shadow/research_abcd/method_{a,b}/<tag>/<protocol>/ ; cache: results/jianxuan_shadow/cache/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # must happen before numpy is imported

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge

from members.jianxuan.final.model import FinalPreprocessor
from members.jianxuan.shadow import abcd_inner as inner
from members.jianxuan.stage9.common9 import BASE
from members.jianxuan.stage11.common import CLOSE, KEYS, OPEN, ROOT
from shared.preprocessing import F0_FEATURES
from shared.splits import E1_SEEDS

BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
OUT = inner.OUT
CACHE = ROOT / "results/jianxuan_shadow/cache"
YEARS = inner.YEARS
GAP = inner.EMBARGO
ALPHA_GRID = (0.1, 1, 10, 100, 1000)
C_GRID = (0.01, 0.1, 1)
FAMILY_M = 3
LEVELS = {"95": 0.05, "bonf9833": 0.05 / FAMILY_M}          # two-sided
PROMOTABLE = {"A_ridge", "A_shallow_tree_d2", "B3"}
GLOBAL = ("vix_normalized", "nasdaq_return", "sp500_return", "taiex_return")
A_FEATURES = ["rf_margin", "rf_conf", "rf_seed_instab", "atr_rank", "ret_1d", "dispersion", "breadth", "taiex_ret",
              "vix", "bear", "margin_rank", "daytrade_rank", "daytrade_x_atr"]
STOCK_NUMERIC = [c for c in F0_FEATURES if c not in GLOBAL and c not in ("stock_id", "day_of_week")] + [
    c for c in BASE.extra if not c.startswith("rank_")]
B_CELLS = {"B1": (False, False), "B2": (True, False), "B3": (True, True), "B4": (False, True)}   # (rank view, capped weight)


# ───────────────────────────── environment guard ─────────────────────────────

def blas_status():
    return {v: os.environ.get(v) for v in BLAS_VARS}


def blas_check(allow=False):
    bad = {k: v for k, v in blas_status().items() if v != "1"}
    if bad and not allow:
        raise SystemExit(f"BLAS/OpenMP not single-threaded: {bad}. Run with e.g. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                         "MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ...` or pass --allow-threads.")
    print("BLAS threads:", blas_status(), flush=True)


# ─────────────────────────── transforms (pure, tested) ───────────────────────────

def pit_rank(values, dates):
    """2*(rank_t(x)/(N_t+1) - 0.5) using only that date's non-missing cross-section."""
    rank = values.groupby(dates).rank(method="average")
    n = values.groupby(dates).transform("count")
    return 2 * (rank / (n + 1) - 0.5)


def cap_weights(r_train, q=0.95):
    """w = min(|r|, c) with c = q-quantile of |r| over the training rows only."""
    a = np.abs(np.asarray(r_train, float))
    c = float(np.quantile(a[np.isfinite(a)], q))
    return np.minimum(a, c), c


def apply_flip(d0, qhat, tau=0.0):
    """Flip RF's decision only where the predicted flip value exceeds tau. tau=inf returns d0 unchanged."""
    d0 = np.asarray(d0, float)
    return np.where(np.asarray(qhat, float) > tau, -d0, d0)


def blocked_splits(dates, k=3, gap=GAP):
    """k contiguous date blocks as held-out sets; training excludes `gap` sessions on each side of the block."""
    dates = pd.Series(np.asarray(dates))
    days = np.array(sorted(dates.unique()))
    pos = pd.Series(np.arange(len(days)), index=days)
    di = dates.map(pos).to_numpy()
    for chunk in np.array_split(np.arange(len(days)), k):
        lo, hi = chunk[0], chunk[-1]
        yield (di < lo - gap) | (di > hi + gap), (di >= lo) & (di <= hi)


def decompose(date, d, r):
    """Per-date S, net exposure, market part r_bar*net and selection part mean(d*(r-r_bar)); identity checked."""
    f = pd.DataFrame({"date": np.asarray(date), "d": np.asarray(d, float), "r": np.asarray(r, float)})
    f["rbar"] = f.groupby("date").r.transform("mean")
    f["dr"], f["sel"] = f.d * f.r, f.d * (f.r - f.rbar)
    out = f.groupby("date").agg(S=("dr", "mean"), net=("d", "mean"), rbar=("rbar", "first"), sel=("sel", "mean"), n=("d", "size"))
    out["market"] = out.rbar * out.net
    if (out.S - out.market - out.sel).abs().max() > 1e-12:
        raise ValueError("score decomposition identity violated")
    return out


def flip_only(date, d0, d, r):
    """D_t = -(2/n_t) * sum_{i in F_t} d0*r over the flipped set F_t (d != d0)."""
    f = pd.DataFrame({"date": np.asarray(date), "x": np.where(np.asarray(d) != np.asarray(d0), np.asarray(d0, float) * np.asarray(r, float), 0.0)})
    g = f.groupby("date").x
    return -2 * g.sum() / g.size()


# ─────────────────────────────── statistics ───────────────────────────────

def moving_idx(n, length, b, rng):
    blocks = -(-n // length)
    starts = rng.integers(n, size=(b, blocks))
    return ((starts[:, :, None] + np.arange(length)) % n).reshape(b, -1)[:, :n]


def stationary_idx(n, length, b, rng):
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(n, size=b)
    restart = rng.random((b, n)) < 1 / length
    starts = rng.integers(n, size=(b, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def year_mean(d, n):
    return np.average(d, weights=n, axis=0)


def pooled_mean(years):
    """Equal-weight mean over years of each year's stock-day-weighted mean. years = [(D[days,k], n[days])]."""
    return np.mean([year_mean(d, n) for d, n in years], axis=0)


def bootstrap(years, length, kind, b, seed=42):
    """Paired date-block bootstrap inside each year; the same dates are drawn for every candidate column."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((b, years[0][0].shape[1]))
    make = moving_idx if kind == "moving" else stationary_idx
    for d, n in years:
        idx = make(len(n), length, b, rng)
        contrib = d * n[:, None]
        for j in range(0, b, 1000):
            ix = idx[j:j + 1000]
            draws[j:j + 1000] += contrib[ix].sum(axis=1) / n[ix].sum(axis=1)[:, None] / len(years)
    return draws


def hac_se(years, lag=10):
    """Newey-West (Bartlett) SE of the equal-weight three-year mean; z_t = D_t * n_t / mean(n) has mean = weighted mean."""
    var = np.zeros(years[0][0].shape[1])
    for d, n in years:
        z = d * n[:, None] / n.mean()
        z = z - z.mean(axis=0)
        m = len(z)
        s = (z * z).sum(axis=0) / m
        for l in range(1, min(lag, m - 1) + 1):
            s += 2 * (1 - l / (lag + 1)) * (z[l:] * z[:-l]).sum(axis=0) / m
        var += s / m / len(years) ** 2
    return np.sqrt(var)


def ci_table(names, years, b, blocks=(10, 5, 20)):
    point = pooled_mean(years)
    rows = []

    def add(label, lo95, hi95, lob, hib, se):
        for i, name in enumerate(names):
            rows.append(dict(candidate=name, method=label, mean=point[i], lo95=lo95[i], hi95=hi95[i],
                             lo9833=lob[i], hi9833=hib[i], se=se[i]))

    for kind, length in [("moving", L) for L in blocks] + [("stationary", 10)]:
        dr = bootstrap(years, length, kind, b)
        q = lambda a: np.quantile(dr, [a / 2, 1 - a / 2], axis=0)
        (lo, hi), (lob, hib) = q(LEVELS["95"]), q(LEVELS["bonf9833"])
        add(f"{kind}_L{length}", lo, hi, lob, hib, dr.std(axis=0, ddof=1))
    se = hac_se(years)
    z95, zb = norm.ppf(1 - LEVELS["95"] / 2), norm.ppf(1 - LEVELS["bonf9833"] / 2)
    add("hac_nw_lag10", point - z95 * se, point + z95 * se, point - zb * se, point + zb * se, se)
    return pd.DataFrame(rows)


# ───────────────────────────── diagnostics ─────────────────────────────

def candidate_daily(frame, d_cand, d0):
    """Per-date table for a candidate against RF, with the four required diagnostics' building blocks."""
    c, b = decompose(frame.date, d_cand, frame.r), decompose(frame.date, d0, frame.r)
    f = flip_only(frame.date, d0, d_cand, frame.r)
    out = pd.DataFrame(dict(S_cand=c.S, S_rf=b.S, D=c.S - b.S, market_diff=c.market - b.market, selection_diff=c.sel - b.sel,
                            net_cand=c.net, net_rf=b.net, n=c.n))
    out["D_flip"] = f.reindex(out.index)
    if (out.D - out.D_flip).abs().max() > 1e-12:
        raise ValueError("flip-only contribution differs from the daily difference")
    out["flips"] = pd.Series((np.asarray(d_cand) != np.asarray(d0)).astype(int), index=frame.index).groupby(frame.date.to_numpy()).sum()
    return out


def stock_slices(frame, d_cand, d0):
    """Mean stock-day contribution difference (d - d0)*r in volatility / regime slices."""
    gain = (np.asarray(d_cand, float) - np.asarray(d0, float)) * frame.r.to_numpy()
    net_rf = pd.Series(np.asarray(d0, float), index=frame.index).groupby(frame.date.to_numpy()).transform("mean").to_numpy()
    masks = {"all": np.ones(len(frame), bool), "low_atr": frame.rank_atr.le(.25).to_numpy(), "high_atr": frame.rank_atr.gt(.75).to_numpy(),
             "bear1": frame.bear.eq(1).to_numpy(), "bear0": frame.bear.eq(0).to_numpy(), "bear_missing": frame.bear.isna().to_numpy(),
             "rf_net_long_day": net_rf > 0, "rf_net_short_day": net_rf <= 0}
    return {k: (int(m.sum()), float(gain[m].sum())) for k, m in masks.items()}


def diagnostics(name, year_frames):
    """Rows: (candidate, scope, metric, value). year_frames = {year: (frame, d_cand, d0)}."""
    rows, pooled_days, pooled_slices = [], [], {}
    flips = []
    for year, (frame, d, d0) in year_frames.items():
        day = candidate_daily(frame, d, d0)
        w = day.n
        q = -2 * np.asarray(d0, float) * frame.r.to_numpy()
        flipped = np.asarray(d) != np.asarray(d0)
        scope = str(year)
        vals = dict(D_mean=np.average(day.D, weights=w), market_diff=np.average(day.market_diff, weights=w),
                    selection_diff=np.average(day.selection_diff, weights=w), flips_per_day=day.flips.mean(),
                    flips_p10=day.flips.quantile(.1), flips_p90=day.flips.quantile(.9), n_flips=int(flipped.sum()),
                    flip_hit_rate=float((q[flipped] > 0).mean()) if flipped.any() else np.nan,
                    flip_mean_q=float(q[flipped].mean()) if flipped.any() else np.nan,
                    S_cand=np.average(day.S_cand, weights=w), S_rf=np.average(day.S_rf, weights=w))
        rows += [dict(candidate=name, scope=scope, metric=k, value=v) for k, v in vals.items()]
        pooled_days.append(day)
        flips.append(vals)
        for k, (n, s) in stock_slices(frame, d, d0).items():
            old = pooled_slices.get(k, (0, 0.0))
            pooled_slices[k] = (old[0] + n, old[1] + s)
    pooled = pd.concat(pooled_days)
    for k in ("D_mean", "market_diff", "selection_diff", "flips_per_day", "flip_hit_rate", "flip_mean_q", "S_cand", "S_rf"):
        rows.append(dict(candidate=name, scope="pooled", metric=k, value=float(np.nanmean([v[k] for v in flips]))))
    k = max(1, int(np.ceil(0.1 * len(pooled))))
    worst = pooled.nsmallest(k, "S_cand")
    rows += [dict(candidate=name, scope="pooled", metric="worst_decile_S_cand", value=worst.S_cand.mean()),
             dict(candidate=name, scope="pooled", metric="worst_decile_S_rf_same_days", value=worst.S_rf.mean()),
             dict(candidate=name, scope="pooled", metric="worst_decile_S_rf_own", value=pooled.nsmallest(k, "S_rf").S_rf.mean())]
    for sl, (n, s) in pooled_slices.items():
        rows += [dict(candidate=name, scope="pooled", metric=f"slice_{sl}_stock_days", value=n),
                 dict(candidate=name, scope="pooled", metric=f"slice_{sl}_D_sum_per_stockday", value=s / n if n else np.nan),
                 dict(candidate=name, scope="pooled", metric=f"slice_{sl}_gain_sum", value=s)]
    return rows


# ─────────────────────────── data assembly ───────────────────────────

def prepare():
    full, targets, digest = inner.load()
    t = full[full.stock_id.astype(str).isin(targets)].copy()
    t["stock_id"] = t.stock_id.astype(str)
    t["date"] = pd.to_datetime(t.date).astype("datetime64[ns]")
    t["r"] = (t[CLOSE] - t[OPEN]) / t[OPEN]
    t["rank_atr"] = t.groupby("date").atr_normalized.rank(pct=True)
    idx = pd.read_csv(ROOT / "results/jianxuan_stage11_ema/index_features.csv", parse_dates=["date"])
    idx = idx[idx.date <= inner.CUTOFF].set_index("date")
    t["bear"] = t.date.map(idx.taiex_below_ema21)
    ret = t.intraday_return_1d
    t["dispersion"] = ret.groupby(t.date).transform(lambda s: s.std(ddof=0))
    t["breadth"] = (ret > 0).groupby(t.date).transform("mean") - 0.5
    assert t.date.max() <= inner.CUTOFF
    return full, t, [str(x) for x in targets], digest


def outer_rf(year, protocol, targets):
    if protocol == "purged":
        parts = [pd.read_pickle(ROOT / f"results/jianxuan_stage11/parts/{year}/controls_{s}.pkl")[KEYS + ["rf"]].assign(seed=s)
                 for s in E1_SEEDS]
        f = pd.concat(parts)
    else:
        f = pd.read_csv(ROOT / "results/jianxuan_stage9_cv_v1/preds/base.csv.gz", parse_dates=["date"], dtype={"stock_id": str})
        f = f.rename(columns={"score": "rf"})[KEYS + ["rf", "seed"]]
        f = f[f.date.dt.year.eq(year)]
    f = f.assign(stock_id=f.stock_id.astype(str), date=pd.to_datetime(f.date).astype("datetime64[ns]"))
    f = f[f.stock_id.isin(targets)]
    wide = f.pivot_table(index=KEYS, columns="seed", values="rf", aggfunc="first")
    if wide.shape[1] != len(E1_SEEDS) or wide.isna().any().any():
        raise ValueError(f"Incomplete outer RF seeds for {protocol} {year}")
    wide.columns = [f"rf_{s}" for s in wide.columns]
    return rf_summary(wide.reset_index())


def rf_summary(f):
    cols = [f"rf_{s}" for s in E1_SEEDS]
    f = f.copy()
    f["rf_mean"] = f[cols].mean(axis=1)                       # deploy-first
    f["rf_seed_sd"] = f[cols].std(axis=1, ddof=0)
    f["d0"] = np.where(f.rf_mean > 0, 1.0, -1.0)
    return f


ATTRS = ["r", "rank_atr", "bear", "intraday_return_1d", "taiex_return", "vix_normalized", "dispersion", "breadth",
         "rank_margin_change_ratio", "rank_daytrade_ratio"]


def attach(frame, table):
    out = frame.merge(table[KEYS + [c for c in ATTRS if c not in frame]], on=KEYS, how="left", validate="one_to_one")
    if len(out) != len(frame) or out.r.isna().any():
        raise ValueError("Missing realized returns after attaching table")
    return out.sort_values(["date", "stock_id"]).reset_index(drop=True)


def protocol_end(year, days, protocol):
    ends = inner.outer_ends(days)
    return ends[year] if protocol == "purged" else days[days < days[days.year == year].min()][-1]


def inner_panel(year, protocol, days, digest, targets, table):
    end = protocol_end(year, days, protocol)
    parts = []
    for label, cutoff, pred in inner.blocks(days):
        if pred.min() > end:
            continue
        seeds = []
        for seed in E1_SEEDS:
            f = pd.read_pickle(inner.CACHE / f"{label}_seed{seed}.pkl")
            if f.attrs["key"]["input_sha256"] != digest or pd.Timestamp(f.attrs["key"]["cutoff"]) != cutoff:
                raise SystemExit(f"Inner cache {label} seed {seed} does not match current inputs")
            seeds.append(f.rename(columns={"rf": f"rf_{seed}"}).assign(stock_id=lambda x: x.stock_id.astype(str)).set_index(KEYS))
        block = pd.concat(seeds, axis=1).reset_index()
        block["date"] = pd.to_datetime(block.date).astype("datetime64[ns]")
        parts.append(block[block.date.le(end) & block.stock_id.isin(targets)].assign(train_end=cutoff))
    panel = rf_summary(pd.concat(parts, ignore_index=True))
    panel = attach(panel, table)
    panel["q"] = -2 * panel.d0 * panel.r
    check_inner(panel, days)
    return panel, end


def check_inner(panel, days):
    """No inner OOF row may be predicted by a model trained on that date or later, and a 5-session embargo must hold."""
    pos = pd.Series(np.arange(len(days)), index=days)
    gap = panel.date.map(pos) - panel.train_end.map(pos)
    if (gap <= GAP).any():
        raise ValueError(f"Inner OOF violates the {GAP}-session embargo (min gap {gap.min()})")
    return int(gap.min())


# ─────────────────────────── method A design and models ───────────────────────────

def a_design(df):
    d = df.d0.astype(float)
    date = df.date
    abs_mean = df.rf_mean.abs()
    atr = df.rank_atr
    x = pd.DataFrame(index=df.index)
    x["rf_margin"] = d * pit_rank(df.rf_mean, date)
    x["rf_conf"] = pit_rank(abs_mean, date)
    x["rf_seed_instab"] = pit_rank(df.rf_seed_sd / (abs_mean + 1e-6), date)
    x["atr_rank"] = d * atr
    x["ret_1d"] = d * df.intraday_return_1d
    x["dispersion"] = df.dispersion
    x["breadth"] = d * df.breadth
    x["taiex_ret"] = d * df.taiex_return
    x["vix"] = d * df.vix_normalized
    x["bear"] = d * df.bear
    x["margin_rank"] = d * df.rank_margin_change_ratio
    x["daytrade_rank"] = d * df.rank_daytrade_ratio
    x["daytrade_x_atr"] = d * df.rank_daytrade_ratio * atr
    return x[A_FEATURES].replace([np.inf, -np.inf], np.nan)


class Prep:
    """Median imputation + one any-missing indicator + standardization, fitted on training rows only."""

    def fit(self, x):
        miss = x.isna().mean()
        self.dropped = list(miss.index[miss > .5])
        self.cols = [c for c in x.columns if c not in self.dropped]
        x = x[self.cols]
        self.med = x.median().fillna(0.0)
        filled = self._fill(x)
        self.mu, self.sd = filled.mean(), filled.std(ddof=0).replace(0, 1.0)
        return self

    def _fill(self, x):
        flag = x.isna().any(axis=1).astype(float).rename("any_missing")
        return pd.concat([x.fillna(self.med), flag], axis=1)

    def transform(self, x):
        return ((self._fill(x[self.cols]) - self.mu) / self.sd).to_numpy()


def fit_regressor(kind, x, y, alpha, seed=0, depth=2, n_jobs=4):
    if kind == "ridge":
        return Ridge(alpha=alpha).fit(x, y)
    if kind == "enet":
        return ElasticNet(alpha=alpha / len(x), l1_ratio=.5, max_iter=5000).fit(x, y)   # same penalty scale as ridge alpha
    raise ValueError(kind)


def lgbm_params(depth, seed, n_jobs):
    return dict(n_estimators=200, learning_rate=.03, max_depth=depth, num_leaves=4, min_child_samples=500, subsample=.8,
                subsample_freq=1, colsample_bytree=.8, random_state=seed, n_jobs=n_jobs, verbose=-1)


def select_alpha(kind, x, y, dates):
    best = None
    for a in ALPHA_GRID:
        err = []
        for tr, te in blocked_splits(dates):
            m = fit_regressor(kind, x[tr], y[tr], a)
            err.append(np.mean((m.predict(x[te]) - y[te]) ** 2))
        if best is None or np.mean(err) < best[1]:
            best = (a, float(np.mean(err)))
    return best[0]


def method_a_predict(kind, train, valid, depth=2, n_jobs=4):
    """Fit q-hat on inner OOF rows, predict outer validation rows. Returns (frame with qhat[, q_<seed>], info)."""
    lo, hi = np.quantile(train.q, [.01, .99])
    y = train.q.clip(lo, hi).to_numpy()
    xt, xv = a_design(train), a_design(valid)
    prep = Prep().fit(xt)
    xt, xv = prep.transform(xt), prep.transform(xv)
    out = valid[KEYS].copy()
    info = dict(kind=kind, depth=depth if kind == "shallow_tree" else None, dropped_features=prep.dropped,
                train_rows=len(train), clip=[float(lo), float(hi)])
    if kind in ("ridge", "enet"):
        a = select_alpha(kind, xt, y, train.date.to_numpy())
        out["qhat"] = fit_regressor(kind, xt, y, a).predict(xv)
        info["alpha"] = a
    else:
        from lightgbm import LGBMRegressor
        for s in E1_SEEDS:
            out[f"q_{s}"] = LGBMRegressor(**lgbm_params(depth, s, n_jobs)).fit(xt, y).predict(xv)
        out["qhat"] = out[[f"q_{s}" for s in E1_SEEDS]].mean(axis=1)               # deploy-first
    return out, info


# ─────────────────────────── method B design and models ───────────────────────────

def rank_view(frame):
    cols = {f"rk_{c}": pit_rank(pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan), frame.date)
            for c in STOCK_NUMERIC}
    return pd.DataFrame(cols, index=frame.index).fillna(0.0)


def b_design(train, test, use_rank, capped):
    """Everything is fitted on `train` only: preprocessing medians/scales, rank view (per-day, no fitting), cap c."""
    pre = FinalPreprocessor(BASE.extra, BASE.drop).fit(train)
    xt, xe = pre.transform(train).to_numpy(float), pre.transform(test).to_numpy(float)
    if use_rank:
        xt, xe = np.hstack([xt, rank_view(train).to_numpy(float)]), np.hstack([xe, rank_view(test).to_numpy(float)])
    if capped:
        w, c = cap_weights(train.r)
    else:
        w, c = np.ones(len(train)), np.nan
    return xt, xe, w, c


def weighted_logloss(z, p, w):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(w * (z * np.log(p) + (1 - z) * np.log(1 - p))).sum() / w.sum())


def method_b_predict(cell, train, valid, kind="logit", depth=2, n_jobs=4):
    use_rank, capped = B_CELLS[cell]
    train = train.reset_index(drop=True)
    z = (train.r > 0).astype(int).to_numpy()
    out = valid[KEYS].copy()
    info = dict(cell=cell, kind=kind, train_rows=len(train))
    if kind == "logit":
        best = None
        for C in C_GRID:
            loss = []
            for tr, te in blocked_splits(train.date.to_numpy()):
                xa, xb, w, c = b_design(train[tr], train[te], use_rank, capped)
                wb = np.minimum(np.abs(train.r[te].to_numpy()), c) if capped else np.ones(te.sum())
                m = LogisticRegression(C=C, max_iter=500).fit(xa, z[tr], sample_weight=w)
                loss.append(weighted_logloss(z[te], m.predict_proba(xb)[:, 1], wb))
            if best is None or np.mean(loss) < best[1]:
                best = (C, float(np.mean(loss)))
        xa, xb, w, c = b_design(train, valid, use_rank, capped)
        out["p"] = LogisticRegression(C=best[0], max_iter=500).fit(xa, z, sample_weight=w).predict_proba(xb)[:, 1]
        info.update(C=best[0], cap=None if not capped else float(c))
    else:
        from lightgbm import LGBMClassifier
        xa, xb, w, c = b_design(train, valid, use_rank, capped)
        for s in E1_SEEDS:
            out[f"p_{s}"] = LGBMClassifier(**lgbm_params(depth, s, n_jobs)).fit(xa, z, sample_weight=w).predict_proba(xb)[:, 1]
        out["p"] = out[[f"p_{s}" for s in E1_SEEDS]].mean(axis=1)
        info.update(cap=None if not capped else float(c))
    return out, info


# ───────────────────────────── evaluation ─────────────────────────────

def random_control(frames, flips_by_year, draws=1000, seed=42):
    """Random flips with the same number per day as the candidate. Returns (pooled mean D per draw, expected daily D)."""
    rng = np.random.default_rng(seed)
    per_year, daily = [], []
    for year, frame in frames.items():
        d0, r = frame.d0.to_numpy(), frame.r.to_numpy()
        k_day = flips_by_year[year]
        total = np.zeros(draws)
        weights = 0
        for date, ix in frame.groupby("date").indices.items():
            n, k = len(ix), int(k_day.get(date, 0))
            if k:
                order = rng.random((draws, n)).argsort(axis=1).argsort(axis=1)
                flipped = order < k
                D = -2 / n * (flipped * (d0[ix] * r[ix])).sum(axis=1)
            else:
                D = np.zeros(draws)
            total += D * n
            weights += n
            daily.append(dict(year=year, date=date, expected_D=float(D.mean()), n=n))
        per_year.append(total / weights)
    return np.mean(per_year, axis=0), pd.DataFrame(daily)


def evaluate(out_dir, protocol, data, b, seed_decisions=None, random_for=None):
    """data = {year: (frame, {candidate: decision array})}. Writes daily/ci/diagnostics/facts under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(next(iter(data.values()))[1])
    daily, years, diag, checks = [], [], [], []
    for year, (frame, dec) in data.items():
        tables = {n: candidate_daily(frame, d, frame.d0.to_numpy()) for n, d in dec.items()}
        for n, t in tables.items():
            daily.append(t.reset_index().assign(candidate=n, year=year))
        years.append((np.column_stack([tables[n].D.to_numpy() for n in names]), tables[names[0]].n.to_numpy(float)))
        base = decompose(frame.date, frame.d0, frame.r)
        checks.append(dict(year=year, rf_score=float(np.average(base.S, weights=base.n)), days=len(base),
                           stock_days=int(base.n.sum()), max_date=str(frame.date.max().date())))
    daily = pd.concat(daily)
    daily.to_csv(out_dir / "daily.csv", index=False)
    ci = ci_table(names, years, b)
    ci.to_csv(out_dir / "ci.csv", index=False)
    for n in names:
        diag += diagnostics(n, {y: (f, dec[n], f.d0.to_numpy()) for y, (f, dec) in data.items()})
    diag = pd.DataFrame(diag)
    diag.to_csv(out_dir / "diagnostics.csv", index=False)
    rf = pd.DataFrame(checks)
    rf.to_csv(out_dir / "rf_checks.csv", index=False)

    facts = []
    for i, n in enumerate(names):
        g = diag[diag.candidate.eq(n)]
        get = lambda scope, m: float(g[(g.scope == str(scope)) & (g.metric == m)].value.iloc[0])
        main = ci[(ci.candidate == n) & (ci.method == "moving_L10")].iloc[0]
        row = dict(candidate=n, protocol=protocol, D_mean=main["mean"], lo95=main.lo95, hi95=main.hi95, lo9833=main.lo9833,
                   selection_diff=get("pooled", "selection_diff"), market_diff=get("pooled", "market_diff"),
                   flips_mean=get("pooled", "flips_per_day"),
                   flips_min_year=min(get(y, "flips_per_day") for y in data), flips_max_year=max(get(y, "flips_per_day") for y in data),
                   gain_bear1=get("pooled", "slice_bear1_gain_sum"), gain_bear0=get("pooled", "slice_bear0_gain_sum"),
                   gain_all=get("pooled", "slice_all_gain_sum"),
                   **{f"D_{y}": get(y, "D_mean") for y in data})
        if seed_decisions and n in seed_decisions:
            signs = []
            for s in E1_SEEDS:
                yrs = [(candidate_daily(f, seed_decisions[n][y][s], f.d0.to_numpy())) for y, (f, _) in data.items()]
                signs.append(float(np.mean([np.average(t.D, weights=t.n) for t in yrs])))
            row["seed_D_means"] = json.dumps(signs)
            row["seed_sign_flip"] = bool(any(np.sign(x) != np.sign(row["D_mean"]) for x in signs))
        facts.append(row)
    if random_for:
        name, frames, flips = random_for
        pooled, rdaily = random_control({y: f for y, (f, _) in data.items()}, flips)
        rdaily.to_csv(out_dir / "random_daily.csv", index=False)
        pd.DataFrame([dict(candidate=name, random_mean=pooled.mean(), random_p025=np.quantile(pooled, .025),
                           random_p975=np.quantile(pooled, .975), draws=len(pooled))]).to_csv(out_dir / "random.csv", index=False)
        for r in facts:
            if r["candidate"] == name:
                r["random_mean"] = float(pooled.mean())
    pd.DataFrame(facts).to_csv(out_dir / "facts.csv", index=False)
    return pd.DataFrame(facts), ci


def judge(tag_dir, promotable=PROMOTABLE):
    """§6.3 gates and §6.4 elimination rules from facts of both protocols (rule 6 is procedural, not coded)."""
    paths = {p: tag_dir / p / "facts.csv" for p in ("purged", "original")}
    if not paths["purged"].exists():
        return None
    purged = pd.read_csv(paths["purged"]).set_index("candidate")
    original = pd.read_csv(paths["original"]).set_index("candidate") if paths["original"].exists() else None
    rows = []
    for name, f in purged.iterrows():
        years = [f[f"D_{y}"] for y in YEARS]
        rule = {1: f.hi95 <= 0,
                2: bool(f.D_mean > 0 and f.selection_diff < 0),
                3: bool(sum(v > 0 for v in years) <= 1 or (f.gain_bear1 > f.gain_all and f.gain_bear0 < 0)),
                4: bool((abs(f.D_mean) < 1e-5 and f.flips_mean < .5) or (pd.notna(f.get("random_mean")) and f.D_mean <= f.random_mean)),
                5: bool((f.flips_min_year <= 0 or f.flips_max_year / f.flips_min_year > 3) or (f.get("seed_sign_flip", False) == True))}
        gates = {"g1_purged_D_pos_and_bonf_lower_pos": bool(f.D_mean > 0 and f.lo9833 > 0),
                 "g2_original_D_pos": None if original is None or name not in original.index else bool(original.loc[name, "D_mean"] > 0),
                 "g3_selection_diff_pos": bool(f.selection_diff > 0), "g4_no_elimination_rule": not any(rule.values())}
        gate_vals = list(gates.values())
        if name not in promotable:
            status = "diagnostic_only"
        elif any(v is None for v in gate_vals):
            status = "incomplete_original_not_run"
        else:
            status = "PROMOTE" if all(gate_vals) else ("eliminated" if any(rule.values()) else "not_promoted")
        rows.append(dict(candidate=name, status=status, **{f"elim_rule_{k}": v for k, v in rule.items()}, **gates))
    out = pd.DataFrame(rows)
    out.to_csv(tag_dir / "judge.csv", index=False)
    return out


# ───────────────────────────── run commands ─────────────────────────────

def cached(path, digest, build):
    if path.exists():
        saved = pd.read_pickle(path)
        if saved.attrs.get("digest") == digest:
            return saved, saved.attrs["info"]
    frame, info = build()
    frame.attrs.update(digest=digest, info=info)
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(path)
    return frame, info


def ridge_gate_ok():
    f = OUT / "method_a/ridge/purged/facts.csv"
    if not f.exists():
        return False, "run `run-method-a --model ridge` first"
    row = pd.read_csv(f).query("candidate == 'A_ridge'").iloc[0]
    ok = row.D_mean > 0 and sum(row[f"D_{y}"] > 0 for y in YEARS) >= 2
    return bool(ok), f"A_ridge purged D_mean={row.D_mean:.6g}, years>0={sum(row[f'D_{y}'] > 0 for y in YEARS)}"


def run(method, args):
    blas_check(args.allow_threads)
    inner.check_prereg()
    full, table, targets, digest = prepare()
    days = inner.sessions(full)
    protocols = ["purged", "original"] if args.protocol == "both" else [args.protocol]
    kind = args.model
    if method == "a" and kind == "shallow_tree" and not args.dry_run:
        ok, why = ridge_gate_ok()
        if not ok:
            raise SystemExit(f"Pre-registered gate for the shallow-tree corrector not met: {why}")
    tag = {"a": {"ridge": "ridge", "enet": "enet", "shallow_tree": f"shallow_tree_d{args.depth}"},
           "b": {"logit": "logit", "shallow_tree": f"shallow_tree_d{args.depth}"}}[method][kind]
    for protocol in protocols:
        start = time.perf_counter()
        data, seed_dec, flips = {}, {}, {}
        for year in YEARS:
            va = attach(outer_rf(year, protocol, targets), table)
            end = protocol_end(year, days, protocol)
            assert va.date.min() > end and va.date.max() <= inner.CUTOFF and va.date.dt.year.eq(year).all()
            if method == "a":
                tr, _ = inner_panel(year, protocol, days, digest, targets, table)
                gap = check_inner(tr, days)
                print(f"{protocol} {year}: inner rows {len(tr)}, min embargo gap {gap}, outer rows {len(va)}", flush=True)
                if args.dry_run:
                    continue
                path = CACHE / f"A_{tag}_{protocol}_{year}_{digest[:10]}.pkl"
                pred, info = cached(path, digest, lambda: method_a_predict(kind, tr, va, args.depth, args.n_jobs))
                pred = va[KEYS].merge(pred, on=KEYS, validate="one_to_one")
                dec = {"rf": va.d0.to_numpy(), f"A_{tag}": apply_flip(va.d0, pred.qhat), "A_noop": apply_flip(va.d0, pred.qhat, np.inf)}
                if np.abs(dec["A_noop"] - dec["rf"]).max() > 1e-12:
                    raise ValueError("no-op control differs from RF")
                if kind == "shallow_tree":
                    seed_dec.setdefault(f"A_{tag}", {})[year] = {s: apply_flip(va.d0, pred[f"q_{s}"]) for s in E1_SEEDS}
                print(f"  {year}: {info}", flush=True)
            else:
                train = table[table.date.le(end)]
                print(f"{protocol} {year}: B train rows {len(train)} (<= {end.date()}), outer rows {len(va)}", flush=True)
                if args.dry_run:
                    continue
                dec = {"rf": va.d0.to_numpy()}
                rows = va[KEYS].merge(table, on=KEYS, how="left", validate="one_to_one")     # full feature rows, same order as va
                if len(rows) != len(va) or rows.r.isna().any():
                    raise ValueError("Validation feature rows incomplete")
                cells =["B3"] if kind == "shallow_tree" else list(B_CELLS)
                for cell in cells:
                    path = CACHE / f"B_{cell}_{tag}_{protocol}_{year}_{digest[:10]}.pkl"
                    pred, info = cached(path, digest, lambda: method_b_predict(cell, train, rows, kind, args.depth, args.n_jobs))
                    pred = va[KEYS].merge(pred, on=KEYS, validate="one_to_one")
                    name = cell if kind == "logit" else f"{cell}_gbdt_d{args.depth}"
                    dec[name] = np.where(pred.p > .5, 1.0, -1.0)
                    if kind == "shallow_tree":
                        seed_dec.setdefault(name, {})[year] = {s: np.where(pred[f"p_{s}"] > .5, 1.0, -1.0) for s in E1_SEEDS}
                    print(f"  {year} {name}: {info}", flush=True)
            data[year] = (va, dec)
        if args.dry_run:
            continue
        out_dir = OUT / f"method_{method}" / tag / protocol
        random_for = None
        if method == "a":
            name = f"A_{tag}"
            flips = {y: candidate_daily(f, d[name], f.d0.to_numpy()).flips.to_dict() for y, (f, d) in data.items()}
            random_for = (name, None, flips)
        facts, ci = evaluate(out_dir, protocol, data, args.bootstrap_b, seed_dec or None, random_for)
        ref = pd.read_csv(ROOT / "results/jianxuan_stage11_v1/summary.csv").query("model == 'rf' and protocol == @protocol")
        rf_mean = float(pd.read_csv(out_dir / "rf_checks.csv").rf_score.mean())
        verdict = "OK" if abs(rf_mean - float(ref.ensemble_mean.iloc[0])) < 1e-6 else "MISMATCH"
        pd.DataFrame([dict(protocol=protocol, rf_deploy_first_cv=rf_mean, stage11_v1_ensemble_mean=float(ref.ensemble_mean.iloc[0]),
                           check=verdict, seconds=round(time.perf_counter() - start, 1))]).to_csv(out_dir / "rf_reproduction.csv", index=False)
        print(f"{protocol}: RF deploy-first CV {rf_mean:.6f} vs Stage 11 {float(ref.ensemble_mean.iloc[0]):.6f} -> {verdict}")
        print(facts.drop(columns=[c for c in facts if c.startswith(("gain", "seed_D"))]).round(7).to_string(index=False), flush=True)
    if not args.dry_run:
        res = judge(OUT / f"method_{method}" / tag)
        print(res.to_string(index=False) if res is not None else "judge: needs purged results")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd, models in (("run-method-a", ["ridge", "enet", "shallow_tree"]), ("run-method-b", ["logit", "shallow_tree"])):
        s = sub.add_parser(cmd)
        s.add_argument("--model", choices=models, default=models[0])
        s.add_argument("--depth", type=int, choices=[2, 3], default=2, help="shallow_tree depth; 3 is the registered sensitivity only")
        s.add_argument("--protocol", choices=["purged", "original", "both"], default="both")
        s.add_argument("--n-jobs", type=int, default=4)
        s.add_argument("--bootstrap-b", type=int, default=10000)
        s.add_argument("--allow-threads", action="store_true", help="skip the single-thread BLAS check")
        s.add_argument("--dry-run", action="store_true", help="build and check all panels, fit nothing")
    a = p.parse_args(argv)
    run("a" if a.cmd == "run-method-a" else "b", a)


if __name__ == "__main__":
    main()
