"""Score fixed literature experiments; no fitting or holdout access."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from members.jianxuan.stage1.common import decide
from members.jianxuan.stage11.part4.stats import residual_stats
from members.jianxuan.stage11.report import ROOT, YEARS, calendar
from shared.data_loader import load_metadata
from shared.splits import E1_SEEDS

ARMS = ["rf", "futures", "tug", "structure", "multiview"]
EVERY = ARMS + ["all_zero"]
B_ARMS = ["stockmixer", "rf_mixer", "gate_floor", "gate_shrink"]
GATES = ("gate_floor", "gate_shrink")


def phase_arms(phase):
    return {"a": ARMS, "b": ["rf", *B_ARMS], "all": [*ARMS, *B_ARMS]}[phase.lower()]


KEY = ["date", "stock_id"]
FAMILIES = ["original", "purged"]
RESULTS = ROOT / "results"


def load_part(path, manifest, arms=ARMS, target_ids=None):
    f = pd.read_pickle(path).reset_index(drop=True)
    f["date"] = pd.to_datetime(f.date).dt.strftime("%Y-%m-%d")
    f["stock_id"] = f.stock_id.astype(str)
    if f.duplicated(KEY + ["seed"]).any() or set(f.seed) != set(E1_SEEDS):
        raise ValueError(f"Incomplete/duplicate seed schedule: {path}")
    n = f.groupby(KEY, sort=False).size()
    if not n.eq(5).all() or not n.groupby(level="date").size().sort_index().equals(manifest.sort_index()):
        raise ValueError(f"Stock/date or seed manifest mismatch: {path}")
    if target_ids is not None and not set(f.stock_id.unique()).issubset(target_ids):
        raise ValueError(f"Rows outside the official 50-stock target universe: {path}")
    if not np.isfinite(f[arms+["r","alpha"]]).all().all():
        raise ValueError(f"Invalid scores or realized returns: {path}")
    attrs = ["r","alpha","bear"] + (["rank_atr"] if "rank_atr" in f else [])
    g = f.groupby(KEY)
    if g[attrs].nunique(dropna=False).gt(1).any().any() or f.groupby("date").bear.nunique(dropna=False).gt(1).any():
        raise ValueError(f"Inconsistent outcomes or EMA flags: {path}")
    snapshot = g[arms].mean().join(g[attrs].first()).reset_index()
    return f, snapshot


def contributions(scores, arms=ARMS):
    flags = scores[arms].gt(0)
    # Stable stock-ID tie break for each independent replicate and forecast date.
    by = ["date", "seed"] if "seed" in scores else ["date"]
    for arm in GATES:
        if arm in arms:
            ordered = scores.sort_values([*by, "stock_id"])
            rank = ordered.groupby(by)[arm].rank(ascending=False, method="first")
            flags[arm] |= rank.reindex(flags.index).le(3)

    flags["all_zero"] = False
    return flags, (2 * flags.astype(int) - 1).mul(scores.r, axis=0)


def paired_stats(parts, every=EVERY):
    """Date-block bootstrap, identical sampled dates across methods and differences."""
    rng = np.random.default_rng(42)
    means, draws = [], np.zeros((10000, len(every)))
    for days in parts:
        n = days.n_eval.to_numpy()
        diffs = days[every].sub(days.rf, axis=0).to_numpy()
        means.append(np.average(diffs, weights=n, axis=0))
        contrib = diffs * n[:, None]
        for j in range(0, len(draws), 100):
            starts = rng.integers(len(n), size=(100, (len(n)+4)//5))
            idx = ((starts[:,:,None]+np.arange(5))%len(n)).reshape(100,-1)[:,:len(n)]
            draws[j:j+100] += contrib[idx].sum(axis=1)/n[idx].sum(axis=1)[:,None]/len(parts)
    lows, highs = np.quantile(draws,[.025,.975],axis=0)
    return pd.DataFrame(dict(ensemble_delta=np.mean(means,axis=0), lo95=lows, hi95=highs,
                             paired_se=draws.std(axis=0,ddof=1)), index=every)


def dsr(daily, arms=ARMS):
    every = [*arms, "all_zero"]
    """DSR count sensitivity, using nonannualized SRs on common CV dates."""
    history = pd.read_csv(RESULTS/"jianxuan_stage11_part4/daily.csv", dtype={"period":str})
    old = history[history.period.isin(YEARS)].pivot(index="date",columns="model",values="official_score")
    if not old.index.equals(daily.index):
        raise ValueError("Historical Sharpe panel has different dates")
    # Include a proxy for Sharpe dispersion from strategies with complete saved daily scores.
    joint = pd.concat([old,daily[arms]],axis=1).T.drop_duplicates().T
    var_sr = (joint.mean()/joint.std(ddof=1)).dropna().var(ddof=1)
    historical = int(pd.read_csv(RESULTS/"jianxuan_stage10_audit_stats/comparison_counts.csv").comparisons.sum())
    m11 = int(pd.read_csv(RESULTS/"jianxuan_stage11_part4/reality_check.csv").m_names.iloc[0])
    rows = []
    for label, trials in [("current",len(arms)-1), ("historical_count_proxy",historical+5+m11+(8 if any(a in B_ARMS for a in arms) else 4))]:
        sr0 = np.sqrt(var_sr)*((1-np.euler_gamma)*norm.ppf(1-1/trials)+np.euler_gamma*norm.ppf(1-1/(trials*np.e)))
        for arm in every:
            r = daily[arm].to_numpy()
            sr = np.mean(r)/np.std(r,ddof=1) if np.std(r,ddof=1)>0 else np.nan
            s,k = skew(r,bias=False),kurtosis(r,fisher=False,bias=False)
            denom = 1 - s*sr + (k-1)*sr**2/4
            prob = norm.cdf((sr-sr0)*np.sqrt(len(r)-1)/np.sqrt(denom)) if denom>0 else np.nan
            rows.append(dict(model=arm, scenario=label, n_trials=trials, n_dates=len(r),
                             observed_sharpe=sr, historical_sharpe_variance=var_sr,
                             n_saved_series=joint.shape[1], sr0=sr0, dsr=prob))
    return pd.DataFrame(rows)


def finish(out, phase="A"):
    arms = phase_arms(phase)
    every = [*arms, "all_zero"]
    out = Path(out)
    manifest = calendar()
    pd.concat([series.rename("n_eval").rename_axis("date").reset_index().assign(period=period)
               for period, series in manifest.items()], ignore_index=True).to_csv(out/"calendar.csv", index=False)
    target_ids = set(load_metadata(ROOT/"data")[0])
    files = [(p+"_"+y,p,y,manifest[y]) for p in FAMILIES for y in YEARS]
    files.append(("phase1","phase1","phase1",manifest["phase1"]))
    files.extend((d,"recent","recent",manifest["recent"].loc[[d]]) for d in manifest["recent"].index)
    daily, seed_rows, attrib, residuals = [], [], [], {p:[] for p in FAMILIES}
    for name, protocol, period, counts in files:
        frame,snapshot = load_part(out/"scores"/(name+".pkl"),counts,arms,target_ids)
        flags,score = contributions(snapshot,arms)
        groups = score.groupby(snapshot.date)
        days = groups.mean().assign(n_eval=groups.size(),period=period,protocol=protocol)
        days = days.join(snapshot.groupby("date").bear.first())
        daily.append(days)
        if protocol in FAMILIES:
            residuals[protocol].append(snapshot.assign(fold=period))
            _,per_seed = contributions(frame,arms)
            for seed, scores in per_seed.groupby(frame.seed):
                seed_rows.extend(dict(protocol=protocol,fold=period,seed=seed,model=a,official_score=scores[a].mean()) for a in every)
        masks = {"all": np.ones(len(snapshot),bool), "above_ema":snapshot.bear.eq(0),
                 "below_ema":snapshot.bear.eq(1),"ema_missing":snapshot.bear.isna()}
        if "rank_atr" in snapshot:
            masks.update(low_atr=snapshot.rank_atr.le(.25),high_atr=snapshot.rank_atr.gt(.75))
        for label,mask in masks.items():
            for a in every:
                attrib.append(dict(protocol=protocol,period=period,slice=label,model=a,n=int(mask.sum()),
                                   pnl_sum=score.loc[mask,a].sum(),pred_up=int(flags.loc[mask,a].sum())))
    panels = []
    for protocol, parts in residuals.items():
        continuous = pd.concat(parts, ignore_index=True)
        bits, _ = contributions(continuous, arms)
        panels.append(continuous.join(bits.astype("int8").add_prefix("pred_")).assign(protocol=protocol))
    pd.concat(panels, ignore_index=True).to_csv(out/"oof_predictions.csv.gz", index=False)
    cells = pd.DataFrame(seed_rows)
    cells.to_csv(out/"seed_year.csv",index=False)
    daily = pd.concat(daily).reset_index()
    daily.to_csv(out/"daily.csv",index=False)
    daily.assign(**{a: daily.groupby(["protocol","period"], sort=False)[a].cumsum() for a in every}).to_csv(
        out/"cumulative.csv",index=False)

    tables, dsrs = [], []
    for protocol, dates in daily.groupby("protocol",sort=False):
        dates = dates.set_index("date").sort_index()
        groups = [g for _,g in dates.groupby("period")]
        stats = paired_stats(groups,every)
        stats["ensemble_mean"] = np.mean([np.average(g[every],axis=0,weights=g.n_eval) for g in groups],axis=0)
        stats["total"] = dates[every].sum()
        stats["top3_net_share"] = dates[every].apply(lambda s:s.nlargest(3).sum()) / stats.total.replace(0,np.nan)
        stats["win_rate"] = dates[every].gt(0).mean()
        stats["daily_sd"] = dates[every].std(ddof=1)
        stats["annualized_ir"] = np.sqrt(252)*dates[every].mean()/stats.daily_sd.replace(0,np.nan)
        stats["longest_loss_streak"] = [int((dates[a]<0).groupby((dates[a]>=0).cumsum()).sum().max()) for a in every]
        stats["max_drawdown"] = [float(np.max(np.maximum.accumulate(path)-path)) for a in every
                                 for path in [np.r_[0.,dates[a].cumsum()]]]
        stats["days"] = len(dates)
        if protocol in FAMILIES:
            part = cells[cells.protocol.eq(protocol)]
            for a in every:
                c = part[part.model.eq(a)]
                status,info = decide(c,part[part.model.eq("rf")])
                stats.loc[a,["selection_mean","selection_delta","wins","worst_year_diff","decision"]] = [
                    c.official_score.mean(), info["mean_diff"],info["wins"],info["worst_year_diff"],
                    ("reference" if a=="rf" else "diagnostic" if a=="all_zero" else status)]
                for g in groups:
                    y = g.period.iloc[0]
                    stats.loc[a,"deploy_"+y] = np.average(g[a],weights=g.n_eval)
            dsrs.append(dsr(dates,arms).assign(protocol=protocol))
        tables.append(stats.rename_axis("model").reset_index().assign(protocol=protocol))
    summary = pd.concat(tables,ignore_index=True)
    deflations = pd.concat(dsrs)
    summary = summary.merge(deflations[deflations.scenario.eq("historical_count_proxy")][["model","protocol","dsr","n_trials"]], on=["model","protocol"],how="left",validate="one_to_one")
    summary.to_csv(out/"summary.csv",index=False)
    deflations.to_csv(out/"dsr.csv",index=False)
    attr = pd.DataFrame(attrib).groupby(["protocol","period","slice","model"])[["n","pnl_sum","pred_up"]].sum()
    attr["mean_score"] = attr.pnl_sum/attr.n.replace(0,np.nan)
    attr["long_fraction"] = attr.pred_up/attr.n.replace(0,np.nan)
    attr.to_csv(out/"slices.csv")
    # Flag the candidate by purged CV alone. Phase 1 and recent scores never enter here.
    purged = summary[summary.protocol.eq("purged") & summary.model.isin(arms[1:])]
    best = purged.loc[purged.ensemble_mean.idxmax(), "model"]
    lags, regimes = [], []
    for protocol in FAMILIES:
        oof = pd.concat(residuals[protocol],ignore_index=True)
        for a in arms[1:]:
            _,ac,rg = residual_stats(oof.assign(**{a: oof.rf}) if a in GATES else oof, a)
            if a != arms[1]:
                ac = ac[ac.model.ne("rf")]
                rg = rg[rg.model.ne("rf")]
            lags.append(ac.assign(protocol=protocol))
            regimes.append(rg.assign(protocol=protocol))
    pd.concat(lags).assign(selected_purged=lambda d: d.model.eq(best)).to_csv(out/"residual_acf.csv",index=False)
    pd.concat(regimes).assign(selected_purged=lambda d: d.model.eq(best)).to_csv(out/"residual_regimes.csv",index=False)
    (out/"statistics_notes.md").write_text(
        "# 評分口徑\n\nKeep 完全依照 Stage 1 的 15 組逐 seed、逐年配對判準。部署分數先平均同股日五組複本，再以嚴格大於零決定方向。門控方法每日最少三檔看多，平手依股號排序；各複本與部署集成決策分別套用。"
        "三年 CV 每年依實際股日計分、三年等權。區間與 paired_se 使用每年內五個連續交易日循環區塊、配對抽樣 10,000 次（seed 42）；近期僅十天，SE 對區塊長度敏感。"
        "切片分母為對應實際股日；below_ema=1，above_ema 含相等日，未知日另列。ATR 分位使用輸入中的 100 股排名。"
        "殘差以原始 α 減 OOF 分數，lag 逐股逐年分組去平均且不跨缺資料間隔。\n\n"
        "DSR 以實際日分數之未年化 Sharpe、偏態與非超額峰度計算。試驗間 Sharpe 變異只可用 Part 4 與本輪有完整逐日資料的不同得分序列估計。"
        "歷史次數情境計入 Stage 8–9 稽核表、Stage 10 五候選、Part 4 具名對照數與已登記的階段候選；Phase A 計四個，Phase B 與合併報表計兩階段共八個。"
        "部署世代、特徵及試驗高度相關，確切有效獨立嘗試數與歷史變異未知。DSR 為敏感度估計，不是配對超越 RF 的機率；"
        "此近似對日分數時間相依也未另作修正。 [Bailey 與 López de Prado 原文](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)\n")
    def records(path):
        return json.loads(pd.read_csv(path).to_json(orient="records", double_precision=15))

    diagnostic = dict(
        phase=phase.upper(), models=every, cv_seeds=list(E1_SEEDS), decision_cutoff=0,
        minimum_long_by_model={a: 3 if a in GATES else 0 for a in every},
        seed_groups="five disjoint NN pairs" if "stockmixer" in arms else "five RF seeds",
        residual_score={a: "rf" if a in GATES else a for a in arms}, selected_purged=best,
        periods={name: {"n_dates": int(g.date.nunique()), "start": g.date.min(), "end": g.date.max()}
                 for name,g in daily.groupby("protocol")},
        fold_embargo_sessions={"original":0,"purged":5}, phase1_train_end="2026-05-31",
        recent_training="strictly prior to each forecast date",
        atr_cutoffs=[0.25,0.75], keep_minimum_wins=10, keep_annual_floor=-0.00005,
        paired_ci_lower_threshold=0, dsr_lower_threshold=.95, block_sessions=5, bootstrap_replicates=10000,
        score_panels=[f"scores/{name}.pkl" for name,_,_,_ in files],
        calendar_path="calendar.csv", daily_path="daily.csv", cumulative_path="cumulative.csv", seed_year_path="seed_year.csv",
        slices=records(out/"slices.csv"), acf=records(out/"residual_acf.csv"),
        residual_regimes=records(out/"residual_regimes.csv"))
    (out/"diagnostics.json").write_text(json.dumps(diagnostic, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    return summary
