"""Stage 3 read-only audit of Stage 12 (identities, 12B ridge, 12D PIT, screen vs RF gap, E5/E6, unified DSR).

Rescued from the session scratchpad on 2026-12-05; only this header was added. Results are in
results/jianxuan_shadow/stage12/stage3_audit/ and stage3_audit_verdict.md. Run from the repository root:
    .venv/bin/python -m members.jianxuan.shadow.stage12.stage3_audit <output_dir>
Reads only data <= 2025-12-31.
"""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import norm, skew, kurtosis
from members.jianxuan.shadow.stage12 import stage12_pipeline as pipe, eval_core as core, features_s12 as fs
from members.jianxuan.shadow import research_ab_pipeline as rab
from members.jianxuan.final.model import RF_PARAMS, FinalPreprocessor, training_target
from members.jianxuan.stage9.common9 import BASE
from shared.evaluation import evaluate_predictions, OPEN, CLOSE
from shared.splits import E1_SEEDS

DEST = sys.argv[1]
KEYS = ["stock_id", "date"]
SEEDS = core.SEED_COLS
R = {}
def put(k, v): R[k] = v; print(k, "=", v if not isinstance(v, (list, dict)) or len(str(v)) < 400 else str(v)[:400], flush=True)

raw, full, table, targets, digest = pipe.load(need_ext=True)
assert full.date.max() <= fs.CUTOFF and raw["market"].date.max() <= fs.CUTOFF
feats = {b: pipe.normalise(fs.build_block(b, raw)).sort_values(["date", "stock_id"]).reset_index(drop=True) for b in ("12b", "12d")}
mk = pipe.normalise(raw["market"][KEYS + [OPEN, CLOSE]])

def cand_wide(block, protocol, year):
    w = None
    for s in E1_SEEDS:
        p = pd.read_pickle(pipe.CACHE / f"{block}_{protocol}_{year}_seed{s}.pkl").rename(columns={"score": f"rf_{s}"})
        w = p if w is None else w.merge(p, on=KEYS, validate="one_to_one")
    return pipe.normalise(w)

def ctrl_wide(year, protocol):
    return rab.attach(rab.outer_rf(year, protocol, targets), table)

# ───────── 1a. official scorer and identity on sampled days ─────────
rng = np.random.default_rng(42)
picks = {y: sorted(rng.choice(np.array(sorted(table.date[table.date.dt.year == y].unique())), 5, replace=False)) for y in (2023, 2025)}
put("sample_days", {y: [str(pd.Timestamp(d).date()) for d in v] for y, v in picks.items()})
rows = []
for block in ("12b", "12d"):
    daily = pd.read_csv(fs.OUT / block / "purged/daily.csv", parse_dates=["date"]).set_index("date")
    for who in ("cand", "rf"):
        put(f"{block}_identity_all_days_{who}_maxabs", float((daily[f"S_{who}"] - daily[f"market_{who}"] - daily[f"selection_{who}"]).abs().max()))
    for year, days in picks.items():
        wides = {"cand": cand_wide(block, "purged", year), "rf": ctrl_wide(year, "purged")}
        for d in days:
            d = pd.Timestamp(d)
            for who, w in wides.items():
                g = w[w.date == d]
                pred = g[KEYS].assign(predicted_y=(g[SEEDS].mean(axis=1) > 0).astype(int).to_numpy())
                ev = mk[(mk.date == d) & mk.stock_id.isin(g.stock_id)]
                off = evaluate_predictions(ev, pred)["official_score"]
                m = ev.merge(pred, on=KEYS)
                r = ((m[CLOSE] - m[OPEN]) / m[OPEN]).to_numpy(); dd = 2 * m.predicted_y.to_numpy() - 1
                market = r.mean() * dd.mean(); sel = (dd * (r - r.mean())).mean()
                rows.append(dict(block=block, year=year, date=str(d.date()), who=who, n=len(m), official=off,
                                 pipeline_S=float(daily.loc[d, f"S_{who}"]),
                                 diff_vs_pipeline=abs(off - daily.loc[d, f"S_{who}"]),
                                 identity_err=abs(off - market - sel),
                                 market_err=abs(market - daily.loc[d, f"market_{who}"]),
                                 selection_err=abs(sel - daily.loc[d, f"selection_{who}"])))
        # whole-year official score vs pipeline yearly S
        for who, w in wides.items():
            pred = w[KEYS].assign(predicted_y=(w[SEEDS].mean(axis=1) > 0).astype(int).to_numpy())
            ev = mk[mk.set_index(KEYS).index.isin(w.set_index(KEYS).index)]
            off = evaluate_predictions(ev, pred)["official_score"]
            diag = pd.read_csv(fs.OUT / block / "purged/diagnostics.csv")
            ref = float(diag[(diag.scope == str(year)) & (diag.metric == f"S_{who}")].value.iloc[0])
            rows.append(dict(block=block, year=year, date="FULL_YEAR", who=who, n=len(pred), official=off, pipeline_S=ref,
                             diff_vs_pipeline=abs(off - ref), identity_err=np.nan, market_err=np.nan, selection_err=np.nan))
ident = pd.DataFrame(rows); ident.to_csv(f"{DEST}/identity_sample.csv", index=False)
put("identity_max_diff_vs_pipeline", float(ident.diff_vs_pipeline.max()))
put("identity_max_err", float(ident.identity_err.max()))
put("identity_max_market_sel_err", float(ident[["market_err", "selection_err"]].max().max()))

# ───────── 1b. 12B: shock timing, ridge closed form, shrinkage, zero mean ─────────
market = raw["market"]
us = fs.us_series(raw["sector"], raw["ext"])
days_all = pd.DatetimeIndex(sorted(market.date.unique()))
z = fs.shock_matrix(us, days_all)
put("12b_shock_last_us_date_strictly_before_t", bool((z.last_us_date.dropna() < z.index[z.last_us_date.notna()]).all()))
put("12b_shock_rows_with_us_date_ge_t", int((z.last_us_date >= z.index).sum()))
f12 = feats["12b"]
put("12b_crosssec_mean_100_maxabs", float(f12.groupby("date").global_exposure.mean().abs().max()))
tg = f12[f12.stock_id.isin(targets)]
put("12b_crosssec_mean_50tgt_maxabs", float(tg.groupby("date")["global_exposure__tgt"].mean().abs().max()))
y = fs.intraday_demeaned(market); Z = z.reindex(y.index)[list(fs.Z_DIMS)].to_numpy(float); Y = y.to_numpy(float)
zok = np.isfinite(Z).all(axis=1)
checks = []
for d, sid in [("2023-03-15", "2330"), ("2023-09-20", "2317"), ("2025-02-14", "2454"), ("2025-08-12", "2881"), ("2025-12-30", "2303")]:
    d = pd.Timestamp(d)
    d = y.index[y.index >= d][0]
    k = y.index.get_loc(d); i = list(y.columns).index(sid)
    rws = np.arange(max(0, k - fs.WINDOW), k); rws = rws[zok[rws]]; use = rws[np.isfinite(Y[rws, i])]
    zw, yw = Z[use], Y[use, i]; n = len(use)
    mu, sd = zw.mean(0), zw.std(0); zs = (zw - mu) / sd
    beta = np.linalg.solve(zs.T @ zs / n + fs.LAM * np.eye(zs.shape[1]), zs.T @ (yw - yw.mean()) / n)
    mine = float(((Z[k] - mu) / sd) @ beta)
    got = fs.raw_exposure(market, z, [d]); got = float(got[got.stock_id == sid].f.iloc[0])
    ev = np.linalg.eigvalsh(zs.T @ zs / n)
    sk = Ridge(alpha=fs.LAM * n).fit(zs, yw)
    # 1-D: unit-variance regressor -> ridge/OLS ratio = n / (n + alpha_eff), alpha_eff = lam * n
    x1 = zs[:, [fs.Z_DIMS.index("^GSPC")]]
    ratio = Ridge(alpha=fs.LAM * n).fit(x1, yw).coef_[0] / LinearRegression().fit(x1, yw).coef_[0]
    checks.append(dict(date=str(d.date()), stock=sid, n=n, max_used_date=str(y.index[use].max().date()),
                       used_before_t=bool(y.index[use].max() < d), f_pipeline=got, f_closed_form=mine,
                       abs_diff=abs(got - mine), sklearn_alpha=sk.alpha, alpha_eff_over_n=sk.alpha / n,
                       beta_diff_vs_sklearn=float(np.abs(sk.coef_ - beta).max()),
                       shrink_1d_ridge_over_ols=ratio, shrink_1d_theory=n / (n + fs.LAM * n),
                       eig_shrink_min=float((ev / (ev + fs.LAM)).min()), eig_shrink_max=float((ev / (ev + fs.LAM)).max())))
ck = pd.DataFrame(checks); ck.to_csv(f"{DEST}/ridge_checks.csv", index=False); put("ridge_checks", ck.to_dict("records"))

# ───────── 1c. 12D chip/flow features use session t-1 ─────────
f12d = feats["12d"].set_index(KEYS)
m = pipe.normalise(market).sort_values(["stock_id", "date"])
mg = pipe.normalise(raw["margin"]).set_index(KEYS)
out = []
for sid, d in [("2330", "2023-05-10"), ("2603", "2023-11-21"), ("2412", "2025-03-05"), ("2882", "2025-07-16"), ("3008", "2025-12-31")]:
    s = m[m.stock_id == sid].reset_index(drop=True); d = pd.Timestamp(d)
    k = int(s.index[s.date == d][0]); prev = s.iloc[k - 1]
    dealer = prev[fs.DEALER_SELF] + prev[fs.DEALER_HEDGE]
    fd = 1 - abs(np.sign(prev[fs.FOREIGN]) + np.sign(prev[fs.TRUST]) + np.sign(dealer)) / 3
    g = mg.loc[(sid, prev.date)]
    ch = g.MarginPurchaseTodayBalance - g.MarginPurchaseYesterdayBalance
    ric = float(np.sign(ch) != np.sign(prev[fs.FOREIGN] + prev[fs.TRUST]))
    lr = np.log(s[fs.CLOSE]).diff(); win = s.iloc[k - 20:k]
    ami = float((lr.iloc[k - 20:k].abs() / win[fs.AMOUNT]).mean())
    row = f12d.loc[(sid, d)]
    out.append(dict(stock=sid, date=str(d.date()), source_session=str(prev.date.date()), margin_date=str(prev.date.date()),
                    flow_disagreement=(row.flow_disagreement, fd), retail_inst_conflict=(row.retail_inst_conflict, ric),
                    amihud_20d_reldiff=abs(row.amihud_20d / ami - 1), last_window_date=str(win.date.max().date())))
put("12d_t_minus_1_checks", out)
put("pit_audit_same_day_changes", int(pd.read_csv(fs.OUT / "pit_audit.csv").changed_on_T.sum()))

# ───────── 2. screen vs RF ─────────
panel = pipe.screen_panel(full, table, targets, digest)
def spear_daily(df, a, b):
    g = df[["date", a, b]].dropna()
    rk = g.groupby("date")[[a, b]].rank()
    rk["date"] = g.date
    return rk.groupby("date").apply(lambda h: np.corrcoef(h[a], h[b])[0, 1] if h[a].nunique() > 1 and h[b].nunique() > 1 else np.nan)

def nwt(x):
    return core.nw_t(x.dropna())[1]

screen = []
for block, col in (("12b", "global_exposure"), ("12d", "amihud_20d")):
    view = pipe.normalise(fs.scored_view(block, feats[block][feats[block].stock_id.isin(targets)]))
    f = panel[["stock_id", "date", "r", "rf_mean"]].merge(view[KEYS + [col]], on=KEYS, how="left", validate="one_to_one")
    b, resid = core.align_slope(f)
    f["e"] = resid - resid.groupby(f.date).transform("mean")
    f["y"] = f.r - f.groupby("date").r.transform("mean")
    f["x"] = f.rf_mean - f.groupby("date").rf_mean.transform("mean")
    ic_e, ic_y, ic_m, ic_my = (spear_daily(f, col, "e"), spear_daily(f, col, "y"), spear_daily(f, col, "rf_mean"), spear_daily(f, "rf_mean", "y"))
    partial = (ic_y - ic_m * ic_my) / np.sqrt((1 - ic_m ** 2) * (1 - ic_my ** 2))
    published = pd.read_csv(fs.OUT / f"screen/{block}.csv").set_index("feature").loc[col]
    rec = dict(block=block, feature=col, slope_b=b, var_share_bx_over_y=float((b * f.x).var() / f.y.var()),
               ic_incremental=float(ic_e.mean()), ic_incremental_published=float(published.mean_ic), nw_t_incremental=nwt(ic_e),
               ic_raw=float(ic_y.mean()), nw_t_raw=nwt(ic_y), ic_feature_vs_rf_score=float(ic_m.mean()),
               ic_rf_score=float(ic_my.mean()), partial_ic=float(partial.mean()), nw_t_partial=nwt(partial))
    for yr in (2021, 2022):
        rec[f"ic_raw_{yr}"] = float(ic_y[ic_y.index.year == yr].mean()); rec[f"ic_feature_vs_rf_{yr}"] = float(ic_m[ic_m.index.year == yr].mean())
    # correlation with BASE inputs on screen rows (pooled within-date rank correlation)
    base = full[full.stock_id.isin(targets) & full.date.between(core.SCREEN_START, core.SCREEN_END)]
    base = base.merge(view[KEYS + [col]], on=KEYS, how="inner")
    num = [c for c in base.columns if c not in KEYS + [OPEN, CLOSE, col] and pd.api.types.is_numeric_dtype(base[c])]
    rk = base.groupby("date")[num + [col]].rank(pct=True)
    cor = rk[num].corrwith(rk[col]).dropna().sort_values(key=np.abs, ascending=False)
    rec["top_base_rank_corr"] = {k: round(float(v), 3) for k, v in cor.head(6).items()}
    screen.append(rec)
    # 2023-2025 (diagnosis only, purged)
    for year in core.YEARS:
        ctl = ctrl_wide(year, "purged"); cw = cand_wide(block, "purged", year)
        g = ctl[KEYS + ["r", "rf_mean"]].merge(view[KEYS + [col]], on=KEYS, how="left").merge(
            cw.assign(cand_mean=cw[SEEDS].mean(axis=1))[KEYS + ["cand_mean"]], on=KEYS)
        g["y"] = g.r - g.groupby("date").r.transform("mean")
        x = g.rf_mean - g.groupby("date").rf_mean.transform("mean")
        g["e"] = g.y - b * x                                # slope fixed from the screen window
        a1, a2, a3, a4 = spear_daily(g, col, "y"), spear_daily(g, col, "e"), spear_daily(g, col, "rf_mean"), spear_daily(g, "rf_mean", "y")
        a5, a6 = spear_daily(g, "cand_mean", "y"), spear_daily(g, "cand_mean", "rf_mean")
        flips = float(((g.cand_mean > 0) != (g.rf_mean > 0)).mean())
        screen.append(dict(block=block, feature=col, year=year, ic_raw=float(a1.mean()), nw_t_raw=nwt(a1),
                           ic_incremental=float(a2.mean()), nw_t_incremental=nwt(a2),
                           ic_feature_vs_rf_score=float(a3.mean()), ic_rf=float(a4.mean()), ic_cand=float(a5.mean()),
                           rank_corr_cand_vs_rf=float(a6.mean()), decision_flip_share=flips))
sc = pd.DataFrame(screen); sc.to_csv(f"{DEST}/screen_diag.csv", index=False); put("screen_diag", sc.to_dict("records"))

# RF importance: refit purged 2023 seed 42 with the block (same params), check it reproduces the cache
imp = []
for block in ("12b", "12d"):
    cutoff = pipe.cutoff_for(2023, "purged", full)
    train, test, cols = pipe.train_test(full, feats[block], block, cutoff, 2023, targets)
    pre = FinalPreprocessor(BASE.extra + cols, BASE.drop).fit(train)
    yy, _ = training_target(train, BASE)
    rf = RandomForestRegressor(**(RF_PARAMS | {"n_jobs": 4}), random_state=42).fit(pre.transform(train).to_numpy(), yy)
    sc_ = test[KEYS].assign(score=rf.predict(pre.transform(test).to_numpy()))
    cache = pd.read_pickle(pipe.CACHE / f"{block}_purged_2023_seed42.pkl")
    gap = float(sc_.merge(cache, on=KEYS, suffixes=("", "_c")).pipe(lambda q: (q.score - q.score_c).abs().max()))
    im = pd.Series(rf.feature_importances_, index=pre.feature_names_).sort_values(ascending=False)
    rank = im.rank(ascending=False)
    imp.append(dict(block=block, n_features=len(im), reproduces_cache_maxdiff=gap,
                    new_cols={c: dict(importance=round(float(im[c]), 5), rank=int(rank[c])) for c in cols},
                    top5={k: round(float(v), 4) for k, v in im.head(5).items()}, median_importance=float(im.median()),
                    max_features_per_split=int(np.sqrt(len(im)))))
put("rf_importance", imp)

# ───────── 3. E5 / E6 and DSR ─────────
var = core.historical_sharpe_variance()
e56 = {}
for block in ("12b", "12d"):
    rec = {}
    for protocol in ("purged", "original"):
        seed_year, rf_pairs, cand_pairs = {}, [], []
        frames = {}
        for year in core.YEARS:
            ctl = ctrl_wide(year, protocol); cw = cand_wide(block, protocol, year)
            g = ctl[KEYS + ["r"] + SEEDS].merge(cw.rename(columns={c: "c_" + c for c in SEEDS}), on=KEYS, validate="one_to_one")
            frames[year] = g
        def S(g, col):
            dec = core.decompose(g.date, np.where(g[col] > 0, 1.0, -1.0), g.r)
            return float(np.average(dec.S, weights=dec.n))
        for s in E1_SEEDS:
            seed_year[s] = {y: S(g, f"c_rf_{s}") - S(g, f"rf_{s}") for y, g in frames.items()}
        for i, a in enumerate(E1_SEEDS):
            for bb in E1_SEEDS[i + 1:]:
                rf_pairs.append(np.mean([S(g, f"rf_{a}") - S(g, f"rf_{bb}") for g in frames.values()]))
                cand_pairs.append(np.mean([S(g, f"c_rf_{a}") - S(g, f"c_rf_{bb}") for g in frames.values()]))
        seeds = {s: float(np.mean(list(v.values()))) for s, v in seed_year.items()}
        daily = pd.read_csv(fs.OUT / block / protocol / "daily.csv")
        facts = json.loads((fs.OUT / block / protocol / "facts.json").read_text())
        D = daily.D
        pos = np.array([v for v in seeds.values() if v > 0])
        k = int(np.ceil(.01 * len(D)))
        rec[protocol] = dict(
            D_deploy_first=facts["D_mean"], seed_D=seeds, seed_D_by_year={s: {y: round(v, 7) for y, v in d.items()} for s, d in seed_year.items()},
            seed_D_mean=float(np.mean(list(seeds.values()))), seed_D_sd=float(np.std(list(seeds.values()), ddof=1)),
            sign_flip_seeds=[s for s, v in seeds.items() if np.sign(v) * np.sign(facts["D_mean"]) < 0],
            max_positive_share=float(pos.max() / pos.sum()) if len(pos) else None,
            rf_seed_pair_D_sd=float(np.std(rf_pairs, ddof=1)), rf_seed_pair_D_absmax=float(np.max(np.abs(rf_pairs))),
            cand_seed_pair_D_sd=float(np.std(cand_pairs, ddof=1)),
            facts_seed_match=float(max(abs(seeds[s] - facts[f"D_seed{s}"]) for s in E1_SEEDS)) if protocol == "purged" else None,
            days=len(D), zero_D_days=int((D == 0).sum()), D_sum=float(D.sum()), D_sd=float(D.std(ddof=1)),
            top1pct_k=k, top1pct_sum=float(D.nlargest(k).sum()), bottom1pct_sum=float(D.nsmallest(k).sum()),
            D_sum_without_top1pct=float(D.sum() - D.nlargest(k).sum()), D_sum_without_bottom1pct=float(D.sum() - D.nsmallest(k).sum()),
            D_sum_without_both=float(D.sum() - D.nlargest(k).sum() - D.nsmallest(k).sum()),
            mean_needed_to_pass_E6=float(D.nlargest(k).sum() / len(D)),
            top_days=[dict(date=r.date, D=round(r.D, 6)) for r in daily.nlargest(k, "D").itertuples()],
            D_kurtosis=float(kurtosis(D, fisher=False)),
        )
        # unified DSR
        for trials in (151, 152, 153):
            for who in ("S_cand", "S_rf"):
                rec[protocol][f"dsr_{who}_trials{trials}"] = core.deflated_sharpe(daily[who], trials, var)
        x = D.to_numpy(); sr = x.mean() / x.std(ddof=1)
        den = 1 - skew(x, bias=False) * sr + (kurtosis(x, fisher=False, bias=False) - 1) * sr ** 2 / 4
        rec[protocol]["psr_D_vs_0_unregistered"] = dict(sharpe=float(sr), psr=float(norm.cdf(sr * np.sqrt(len(x) - 1) / np.sqrt(den))))
    e56[block] = rec
put("e5_e6_dsr", e56)
put("historical_sharpe_variance", var)
json.dump(R, open(f"{DEST}/audit.json", "w"), indent=1, default=str)
print("DONE")
