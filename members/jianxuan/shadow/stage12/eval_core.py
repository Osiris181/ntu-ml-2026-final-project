"""Stage 12 statistics and screening core (PREREG_STAGE12_ALPHA §4, §6, §7). No model fitting here.

All headline numbers are deploy-first: the 5 seeds' continuous scores are averaged, then 1 if > 0.
Seed-level decisions are used only for elimination rule E5.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from members.jianxuan.shadow import research_ab_pipeline as rab
from members.jianxuan.shadow.stage12.features_s12 import CUTOFF, ROOT, assert_cutoff
from shared.splits import E1_SEEDS

HERE = Path(__file__).resolve().parent
YEARS = (2023, 2024, 2025)
FAMILY_M = 3                                       # 12B, 12C, 12D
SCREEN_START, SCREEN_END = pd.Timestamp("2021-01-04"), pd.Timestamp("2022-12-23")
PRIOR_TRIALS = 137 + 12                            # §6 metric 10
SEED_COLS = [f"rf_{s}" for s in E1_SEEDS]


def check_prereg():
    """Both registered files must match their hashes; v2 (in force) must carry v1 verbatim. Returns the v2 hash."""
    for name in ("PREREG_STAGE12_ALPHA", "PREREG_STAGE12_ALPHA_v2"):
        expected = (HERE / f"{name}.sha256").read_text().split()[0]
        if hashlib.sha256((HERE / f"{name}.md").read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name}.md differs from its registered hash; write a new version first.")
    if not (HERE / "PREREG_STAGE12_ALPHA_v2.md").read_bytes().endswith((HERE / "PREREG_STAGE12_ALPHA.md").read_bytes()):
        raise SystemExit("PREREG_STAGE12_ALPHA_v2.md no longer carries the v1 text verbatim.")
    return expected


def deploy_first(wide):
    """(mean continuous score, +-1 decision) from the five seed columns rf_<seed>."""
    if wide[SEED_COLS].isna().any().any():
        raise ValueError("Missing seed scores")
    mean = wide[SEED_COLS].mean(axis=1).to_numpy()
    return mean, np.where(mean > 0, 1.0, -1.0)


def decompose(date, d, r):
    """S_t = pbar_t * m_t + (1/N) sum p_it * alpha_it, with m_t = mean r and alpha = r - m_t; checked per date."""
    return rab.decompose(date, d, r)               # raises if the daily identity error exceeds 1e-12


def official_score(date, d, r):
    s = decompose(date, d, r)
    return float(np.average(s.S, weights=s.n))


def daily_rank_ic(date, x, y, min_names=10):
    """Per-date Spearman correlation of x with y over rows where both are finite; NaN if x or y is constant."""
    f = pd.DataFrame({"date": np.asarray(date), "x": np.asarray(x, float), "y": np.asarray(y, float)})
    out = {}
    for d, g in f.groupby("date"):
        g = g[np.isfinite(g.x) & np.isfinite(g.y)]
        ok = len(g) >= min_names and g.x.nunique() > 1 and g.y.nunique() > 1
        out[d] = np.corrcoef(g.x.rank(), g.y.rank())[0, 1] if ok else np.nan
    return pd.Series(out, dtype=float)


def nw_t(series, lag=10):
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return np.nan, np.nan
    se = float(rab.hac_se([(x[:, None], np.ones(len(x)))], lag)[0])
    return se, float(x.mean() / se) if se > 0 else np.nan


# ─────────────────────────── incremental IC screen (§4) ───────────────────────────

def align_slope(frame):
    """No-intercept OLS slope of demeaned r on demeaned RF mean score (floored at 0) and the residual."""
    x = frame.rf_mean - frame.groupby("date").rf_mean.transform("mean")
    y = frame.r - frame.groupby("date").r.transform("mean")
    xx = float((x * x).sum())
    b = max(0.0, float((x * y).sum()) / xx) if xx > 0 else 0.0
    return b, y - b * x


def incremental_ic(panel, features, columns):
    """Daily Spearman IC of each new feature with the demeaned RF residual, on the 2021-2022 inner OOF only.

    panel: date, stock_id, r, rf_mean (target stocks). features: stock_id, date, <columns>.
    """
    if panel.date.min() < SCREEN_START or panel.date.max() > SCREEN_END:
        raise ValueError(f"Screen window is {SCREEN_START.date()}..{SCREEN_END.date()}; got "
                         f"{panel.date.min().date()}..{panel.date.max().date()}")
    f = panel[["stock_id", "date", "r", "rf_mean"]].merge(features[["stock_id", "date", *columns]],
                                                          on=["stock_id", "date"], how="left", validate="one_to_one")
    b, resid = align_slope(f)
    e = resid - resid.groupby(f.date).transform("mean")
    rows, daily = [], {}
    for c in columns:
        ic = daily_rank_ic(f.date, f[c], e)
        daily[c] = ic
        by = {y: float(ic[ic.index.year == y].mean()) for y in (2021, 2022)}
        se, t = nw_t(ic.dropna())
        sd = ic.std(ddof=1)
        same = bool(np.isfinite(list(by.values())).all() and np.sign(by[2021]) == np.sign(by[2022]) != 0)
        rows.append(dict(feature=c, mean_ic=float(ic.mean()), icir=float(ic.mean() / sd) if sd > 0 else np.nan,
                         nw_se=se, nw_t=t, ic_2021=by[2021], ic_2022=by[2022],
                         positive_years=int(sum(v > 0 for v in by.values())), same_sign=same,
                         days=int(ic.notna().sum()), coverage=float(f[c].notna().mean()), slope_b=b,
                         passes=bool(np.isfinite(t) and abs(t) >= 2.0 and same)))
    return pd.DataFrame(rows), pd.DataFrame(daily)


# ─────────────────────────── paired evaluation (§6) ───────────────────────────

def day_table(frame, cand, rf):
    """Per-date table for one year. frame: date, r; cand / rf: DataFrames with rf_<seed> columns, same row order."""
    sc, dc = deploy_first(cand)
    s0, d0 = deploy_first(rf)
    c, b = decompose(frame.date, dc, frame.r), decompose(frame.date, d0, frame.r)
    out = pd.DataFrame(dict(S_cand=c.S, S_rf=b.S, D=c.S - b.S, market_cand=c.market, market_rf=b.market,
                            market_diff=c.market - b.market, selection_cand=c.sel, selection_rf=b.sel,
                            selection_diff=c.sel - b.sel, net_cand=c.net, net_rf=b.net, n=c.n))
    out["ic_cand"] = daily_rank_ic(frame.date, sc, frame.r).reindex(out.index)
    out["ic_rf"] = daily_rank_ic(frame.date, s0, frame.r).reindex(out.index)
    return out, dc, d0


def paired_ci(years, b, family_m=FAMILY_M):
    """years = [(values[days, k], n[days])] -> rows per method with 95% and Bonferroni two-sided intervals."""
    point = rab.pooled_mean(years)
    alpha = {"95": 0.05, "bonf": 0.05 / family_m}
    rows = []

    def add(method, lo, hi, se):
        for i in range(len(point)):
            rows.append(dict(k=i, method=method, mean=point[i], lo95=lo["95"][i], hi95=hi["95"][i],
                             lo_bonf=lo["bonf"][i], hi_bonf=hi["bonf"][i], bonf_level=1 - alpha["bonf"], se=se[i]))

    for kind, length in (("moving", 10), ("moving", 5), ("moving", 20), ("stationary", 10)):
        draws = rab.bootstrap(years, length, kind, b)
        add(f"{kind}_L{length}", {k: np.quantile(draws, a / 2, axis=0) for k, a in alpha.items()},
            {k: np.quantile(draws, 1 - a / 2, axis=0) for k, a in alpha.items()}, draws.std(axis=0, ddof=1))
    se = rab.hac_se(years)
    add("hac_nw_lag10", {k: point - norm.ppf(1 - a / 2) * se for k, a in alpha.items()},
        {k: point + norm.ppf(1 - a / 2) * se for k, a in alpha.items()}, se)
    return pd.DataFrame(rows)


def deflated_sharpe(scores, trials, variance):
    """Approximate DSR of a non-annualised daily Sharpe; `variance` = variance of historical trial Sharpes."""
    x = np.asarray(scores, float)
    sr = x.mean() / x.std(ddof=1)
    g, k = skew(x, bias=False), kurtosis(x, fisher=False, bias=False)
    star = np.sqrt(variance) * ((1 - np.euler_gamma) * norm.ppf(1 - 1 / trials)
                                + np.euler_gamma * norm.ppf(1 - 1 / (trials * np.e)))
    denom = 1 - g * sr + (k - 1) * sr ** 2 / 4
    dsr = norm.cdf((sr - star) * np.sqrt(len(x) - 1) / np.sqrt(denom)) if denom > 0 else np.nan
    return dict(sharpe=float(sr), sr0=float(star), dsr=float(dsr), trials=int(trials), n_days=len(x))


def historical_sharpe_variance():
    f = pd.read_csv(ROOT / "results/jianxuan_stage11_v1/dsr.csv")
    return float(f.historical_sharpe_variance.iloc[0])


def evaluate(data, b, trials, variance, family_m=FAMILY_M):
    """data = {year: (frame, cand_wide, rf_wide)}; frame: date, stock_id, r, rank_atr, bear (one row per scored key).

    Returns dict(daily, ci, diagnostics (long), facts (one-row dict)).
    """
    daily, official, selection, stock_days, seed_days = [], [], [], [], {s: [] for s in E1_SEEDS}
    for year, (frame, cand, rf) in data.items():
        assert_cutoff(frame.date)
        if not (frame.date.dt.year == year).all() or not (len(frame) == len(cand) == len(rf)):
            raise ValueError(f"Misaligned inputs for {year}")
        t, dc, d0 = day_table(frame, cand, rf)
        daily.append(t.reset_index().assign(year=year))
        n = t.n.to_numpy(float)
        official.append((t[["D"]].to_numpy(), n))
        selection.append((t[["selection_diff"]].to_numpy(), n))
        r = frame.r.to_numpy()
        alpha = r - frame.groupby("date").r.transform("mean").to_numpy()
        stock_days.append(pd.DataFrame(dict(year=year, gain=(dc - d0) * r, sel=(dc - d0) * alpha, sel_cand=dc * alpha,
                                            sel_rf=d0 * alpha, bear=frame.bear.to_numpy(),
                                            rank_atr=frame.rank_atr.to_numpy())))
        for s in E1_SEEDS:
            a = decompose(frame.date, np.where(cand[f"rf_{s}"] > 0, 1.0, -1.0), r)
            c = decompose(frame.date, np.where(rf[f"rf_{s}"] > 0, 1.0, -1.0), r)
            seed_days[s].append(np.average(a.S - c.S, weights=a.n))
    daily = pd.concat(daily, ignore_index=True)
    sd = pd.concat(stock_days, ignore_index=True)
    ci = pd.concat([paired_ci(official, b, family_m).assign(series="official"),
                    paired_ci(selection, b, family_m).assign(series="selection")], ignore_index=True).drop(columns="k")

    def yearly(column, frame=daily):
        return {y: float(np.average(g[column], weights=g.n)) for y, g in frame.groupby("year")}

    diag = []

    def add(scope, metric, value):
        diag.append(dict(scope=str(scope), metric=metric, value=float(value)))

    for column in ("S_cand", "S_rf", "D", "market_cand", "market_rf", "market_diff", "selection_cand", "selection_rf",
                   "selection_diff"):
        v = yearly(column)
        for y, x in v.items():
            add(y, column, x)
        add("pooled", column, np.mean(list(v.values())))
    for column in ("ic_cand", "ic_rf"):
        for scope, g in [*daily.groupby("year"), ("pooled", daily)]:
            x = g[column].dropna()
            add(scope, column + "_mean", x.mean())
            add(scope, column + "_icir", x.mean() / x.std(ddof=1))
    slices = {"below_ema21_1": sd.bear.eq(1), "below_ema21_0": sd.bear.eq(0), "below_ema21_missing": sd.bear.isna(),
              "low_vol": sd.rank_atr.le(.25), "high_vol": sd.rank_atr.gt(.75), "all": pd.Series(True, index=sd.index)}
    for name, mask in slices.items():
        g = sd[mask]
        add("pooled", f"slice_{name}_stock_days", len(g))
        add("pooled", f"slice_{name}_gain_sum", g.gain.sum())
        for column, label in (("sel", "selection_diff"), ("sel_cand", "selection_cand"), ("sel_rf", "selection_rf")):
            add("pooled", f"slice_{name}_{label}_per_stockday", g[column].mean() if len(g) else np.nan)
    k = max(1, int(np.ceil(.05 * len(daily))))
    add("pooled", "worst5_S_cand", daily.S_cand.nsmallest(k).mean())
    add("pooled", "worst5_S_rf", daily.S_rf.nsmallest(k).mean())
    add("pooled", "worst5_S_rf_on_cand_worst_days", daily.loc[daily.S_cand.nsmallest(k).index, "S_rf"].mean())
    dsr = deflated_sharpe(daily.S_cand, trials, variance)
    for key, value in dsr.items():
        add("pooled", f"dsr_{key}" if not key.startswith("dsr") else key, value)

    diag = pd.DataFrame(diag)
    get = lambda scope, metric: float(diag[(diag.scope == str(scope)) & (diag.metric == metric)].value.iloc[0])

    def row(series):
        return ci[(ci.series == series) & (ci.method == "moving_L10")].iloc[0]

    off, sel = row("official"), row("selection")
    drop = int(np.ceil(.01 * len(daily)))
    seed_d = {s: float(np.mean(v)) for s, v in seed_days.items()}
    facts = dict(S_cand=get("pooled", "S_cand"), S_rf=get("pooled", "S_rf"), D_mean=float(off["mean"]),
                 lo95=float(off.lo95), hi95=float(off.hi95), lo_bonf=float(off.lo_bonf), bonf_level=float(off.bonf_level),
                 market_diff=get("pooled", "market_diff"), selection_diff=float(sel["mean"]),
                 selection_lo95=float(sel.lo95), selection_lo_bonf=float(sel.lo_bonf),
                 gain_bear1=get("pooled", "slice_below_ema21_1_gain_sum"),
                 gain_bear0=get("pooled", "slice_below_ema21_0_gain_sum"), gain_all=get("pooled", "slice_all_gain_sum"),
                 D_sum_without_top1pct=float(daily.D.sum() - daily.D.nlargest(drop).sum()), top1pct_days=drop,
                 **{f"D_{y}": get(y, "D") for y in data}, **{f"D_seed{s}": v for s, v in seed_d.items()},
                 dsr=dsr["dsr"], dsr_trials=dsr["trials"], n_days=len(daily))
    return dict(daily=daily, ci=ci, diagnostics=diag, facts=facts)


# ─────────────────────────── gates and elimination (§7) ───────────────────────────

def judge(purged, original, screen_pass):
    """purged / original: facts dicts (original may be None). Returns one verdict row."""
    years = [purged[f"D_{y}"] for y in YEARS]
    D = purged["D_mean"]
    seeds = np.array([purged[f"D_seed{s}"] for s in E1_SEEDS])
    positive = seeds[seeds > 0]
    rules = {
        "E1": bool(D > 0 and purged["selection_diff"] < 0),
        "E2": bool(sum(v > 0 for v in years) == 1
                   or (purged["gain_all"] > 0 and purged["gain_bear1"] > purged["gain_all"] and purged["gain_bear0"] < 0)),
        "E3": bool(purged["hi95"] <= 0),
        "E4": bool(not screen_pass and purged["lo95"] <= 0),
        "E5": bool((np.sign(seeds) * np.sign(D) < 0).any() or (len(positive) and positive.max() > .5 * positive.sum())),
        "E6": bool(purged["D_sum_without_top1pct"] <= 0),
        "E7": False,                      # enforced before execution: only registered, verifiable sources are loaded
    }
    gates = {
        "g1_purged_D_and_bonf_lower_pos": bool(D > 0 and purged["lo_bonf"] > 0),
        "g2_original_D_pos": None if original is None else bool(original["D_mean"] > 0),
        "g3_selection_diff_and_lo95_pos": bool(purged["selection_diff"] > 0 and purged["selection_lo95"] > 0),
        "g4_no_elimination": not any(rules.values()),
        "g5_screen_or_bonf": bool(screen_pass or purged["lo_bonf"] > 0),
    }
    all_negative = all(v <= 0 for v in years)
    if original is None:
        status = "incomplete_original_not_run"
    elif all(gates.values()):
        status = "PROMOTE"
    elif any(rules.values()):
        status = "eliminated"
    else:
        status = "not_promoted"
    return dict(status=status, codes=";".join(k for k, v in rules.items() if v), all_years_non_positive=all_negative,
                screen_pass=bool(screen_pass), **rules, **gates)
