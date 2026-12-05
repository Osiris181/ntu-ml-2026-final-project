"""Full-family White Reality Check and validation-only alpha residual diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.stage11.report import ROOT, YEARS, report
from shared.data_loader import load_metadata

B = 10000
BLOCK = 5


def reality_check(daily, summary):
    cv = daily[daily.period.isin(YEARS)]
    scores = cv.pivot(index=["period", "date"], columns="model", values="official_score").sort_index()
    candidates = scores.drop(columns="rf")
    # A different policy can have exactly the same score stream on this sample.
    # Collapse only identical observed streams; this cannot change their maximum.
    unique = candidates.T.drop_duplicates().index
    reps = {scores[m].to_numpy().tobytes(): m for m in unique}
    if candidates.empty:
        raise ValueError("Reality Check needs comparison arms")
    points = np.zeros(len(unique))
    samples = np.zeros((B, len(unique)))
    rng = np.random.default_rng(42)
    for year in YEARS:
        panel = scores.loc[year]
        n = cv[(cv.period == year) & (cv.model == "rf")].set_index("date").loc[panel.index, "n_eval"].to_numpy()
        diff = panel[unique].sub(panel.rf, axis=0).to_numpy()
        point = np.average(diff, axis=0, weights=n)
        points += point / len(YEARS)
        # Center each year's differential in the same stock-day units as the statistic.
        centered = (diff - point) * n[:, None]
        for start in range(0, B, 64):
            size = min(64, B-start)
            initial = rng.integers(len(n), size=(size, (len(n)+BLOCK-1)//BLOCK))
            idx = ((initial[:, :, None] + np.arange(BLOCK)) % len(n)).reshape(size, -1)[:, :len(n)]
            samples[start:start+size] += centered[idx].sum(axis=1) / n[idx].sum(axis=1)[:, None] / len(YEARS)
    np.testing.assert_allclose(summary.loc[unique, "cv_delta"], points, rtol=0, atol=1e-14)
    max_null = samples.max(axis=1)
    global_p = (1 + np.count_nonzero(max_null >= points.max())) / (B+1)
    rows = []
    for m in candidates:
        # Signed zeros compare equal in drop_duplicates, unlike bytes.
        representative = reps.get(scores[m].to_numpy().tobytes())
        if representative is None:
            representative = next(r for r in unique if scores[m].equals(scores[r]))
        j = unique.get_loc(representative)
        rows.append(dict(model=m, representative=representative, m_names=len(candidates.columns), m_unique=len(unique),
                         observed=points[j], global_best_observed=points.max(), global_p=global_p,
                         adjusted_p=(1+np.count_nonzero(max_null >= points[j]))/(B+1),
                         raw_p=(1+np.count_nonzero(samples[:, j] >= points[j]))/(B+1),
                         b=B, block_sessions=BLOCK, seed=42))
    return pd.DataFrame(rows)


def verify_oof(oof):
    stocks, _ = load_metadata(ROOT / "data")
    expected = pd.concat([pd.read_csv(ROOT/"data"/"market"/f"{s}.csv", usecols=["date"]).assign(stock_id=s)
                          for s in stocks], ignore_index=True)
    expected = expected[expected.date.str[:4].isin(YEARS)]
    keys = ["date", "stock_id"]
    if not oof.date.str[:4].equals(oof.fold) or oof.duplicated(keys).any():
        raise ValueError("Invalid or duplicate OOF date/fold keys")
    if not pd.MultiIndex.from_frame(expected[keys]).sort_values().equals(pd.MultiIndex.from_frame(oof[keys]).sort_values()):
        raise ValueError("OOF manifest differs from official CV keys")
    if not oof.bear.dropna().isin([0, 1]).all() or oof.groupby("date").bear.nunique(dropna=False).gt(1).any():
        raise ValueError("EMA regime flag must be unique per date")


def residual_stats(oof, best):
    verify_oof(oof)
    groups, regimes = [], []
    for model in ("rf", best):
        if not np.isfinite(oof[["alpha", model]]).all().all():
            raise ValueError(f"Nonfinite raw alpha or score for {model}")
        for year in YEARS:
            rows = oof[oof.fold.eq(year)].copy()
            rows["error"] = rows.alpha - rows[model]
            for name, subset in [("all", rows), ("above_or_equal", rows[rows.bear.eq(0)]),
                                 ("below", rows[rows.bear.eq(1)]), ("unknown", rows[rows.bear.isna()])]:
                regimes.append(dict(model=model, fold=year, regime=name, n=len(subset),
                                    mean=subset.error.mean(), residual_sd=subset.error.std(ddof=1)))
            matrix = rows.pivot(index="date", columns="stock_id", values="error").sort_index()
            for lag in (1, 2, 3):
                # Exclude windows crossing missing stock observations, including interior gaps.
                complete = matrix.rolling(lag+1, min_periods=lag+1).count().eq(lag+1)
                x = matrix.shift(lag).where(complete)
                y = matrix.where(complete)
                for stock in matrix.columns:
                    ok = complete[stock]
                    if ok.sum() < 2:
                        continue
                    a = x.loc[ok, stock].to_numpy()
                    b = y.loc[ok, stock].to_numpy()
                    a = a - a.mean()
                    b = b - b.mean()
                    aa, bb, ab = a@a, b@b, a@b
                    groups.append(dict(model=model, fold=year, stock_id=stock, lag=lag, n=ok.sum(),
                                       sxx=aa, syy=bb, sxy=ab, corr=ab/np.sqrt(aa*bb) if aa*bb>0 else np.nan))
        for flag, mask in [("all", np.ones(len(oof),bool)), ("above_or_equal", oof.bear.eq(0)),
                           ("below", oof.bear.eq(1)), ("unknown", oof.bear.isna())]:
            error = oof.loc[mask, "alpha"] - oof.loc[mask, model]
            regimes.append(dict(model=model, fold="all", regime=flag, n=len(error), mean=error.mean(), residual_sd=error.std(ddof=1)))
    details = pd.DataFrame(groups)
    sums = details.groupby(["model","lag"])[["n","sxx","syy","sxy"]].sum()
    sums["corr"] = sums.sxy / np.sqrt(sums.sxx*sums.syy).replace(0, np.nan)
    return details, sums.reset_index(), pd.DataFrame(regimes)


def finish(out):
    out = Path(out)
    daily = pd.read_csv(out/"daily.csv", dtype={"date":str, "period":str})
    if "B1" not in daily.model.unique():
        original = pd.read_csv(ROOT/"results/jianxuan_stage11/daily.csv", dtype={"period": str, "date": str})
        b1 = original.loc[original.model.eq("B1")].merge(
            daily.loc[daily.model.eq("rf"), ["period", "date", "bear"]],
            on=["period", "date"], validate="one_to_one")
        daily = pd.concat([daily, b1], ignore_index=True)
        daily.to_csv(out/"daily.csv", index=False)
    oof = pd.read_csv(out/"oof.csv.gz", dtype={"date":str, "stock_id":str, "fold":str})
    summary = report(out)
    methods = summary.index.intersection(oof.columns).drop("rf")
    if len(methods) != 5:
        raise ValueError(f"Expected 5 new score columns matching named daily arms, found {list(methods)}")
    best = summary.loc[methods, "purged_cv"].idxmax()
    rc = reality_check(daily, summary)
    rc.to_csv(out/"reality_check.csv", index=False)
    details, autocorr, regimes = residual_stats(oof, best)
    details.to_csv(out/"residual_acf_by_stock_fold.csv", index=False)
    autocorr.to_csv(out/"residual_acf.csv", index=False)
    regimes.to_csv(out/"residual_regimes.csv", index=False)
    summary["new_part4"] = summary.index.isin(methods)
    summary["reality_adjusted_p"] = rc.set_index("model").adjusted_p
    bear_days = daily[daily.period.isin(YEARS) & daily.bear.eq(1)]
    summary["bear_cv_daily_mean"] = bear_days.groupby("model").official_score.mean()
    summary["reality_family_size"] = rc.m_names.iloc[0]
    summary["passes_gate"] = (summary.new_part4 & summary.purged_cv.gt(.0011)
                              & summary.delta_ci_low.gt(0) & summary.reality_adjusted_p.lt(.05))
    summary.to_csv(out/"summary.csv")
    metadata = rc.iloc[0]
    with (out/"summary.md").open("a") as f:
        f.write(f"\n以 RF 為對照，Reality Check 試驗家族共 {metadata.m_names} 個方法、{metadata.m_unique} 條不同日分數序列；整體單側 p={metadata.global_p:.4f}。範圍限本次 daily.csv 的完整候選清單。各驗證年度內中心化並對全體方法同步重抽五日區塊 10,000 次，seed 42。\n\n")
        f.write(f"新候選 CV 最高者為 {best}。殘差為未截斷超額日內報酬減可用 α 單位的 OOF 分數。相關係數以同股同年度的連續交易日配對並分組去均值後合併。EMA 未知日期另列。\n\n")
        f.write("[修正 p 值](reality_check.csv) · [殘差相關](residual_acf.csv) · [EMA 分組殘差標準差](residual_regimes.csv)\n")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    finish(parser.parse_args().out)
