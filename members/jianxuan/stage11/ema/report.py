"""Compare predeclared EMA arms on matched dates; retain chronology when conditioning."""
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.stage11.report import PERIODS, YEARS, calendar

MODELS = ("rf", "A2", "B2", "A2_ema", "B2_ema")
PAIRS = (("A2", "rf"), ("B2", "rf"), ("A2_ema", "A2"), ("B2_ema", "B2"),
         ("A2_ema", "rf"), ("B2_ema", "rf"))


def load_daily(out):
    daily = pd.read_csv(out / "daily.csv", dtype={"date": str, "period": str})
    if set(daily.model) != set(MODELS) or set(daily.period) != set(PERIODS):
        raise ValueError("Unexpected model or period")
    if daily.duplicated(["model", "date"]).any():
        raise ValueError("Duplicate model/date")
    for col in ("bear", "rejection"):
        if not daily[col].dropna().isin([0, 1]).all():
            raise ValueError(f"{col} requires 0/1 or missing")
    if not np.isfinite(daily.official_score).all():
        raise ValueError("Nonfinite daily score")
    for period, manifest in calendar().items():
        part = daily[daily.period.eq(period)]
        counts = part.pivot(index="date", columns="model", values="n_eval").reindex(columns=MODELS)
        if not counts.index.equals(manifest.index) or not counts.eq(manifest, axis=0).all().all():
            raise ValueError(f"{period} incomplete score manifest")
    for flag_name in ("bear", "rejection"):
        flags = daily.groupby("date")[flag_name]
        if flags.nunique(dropna=False).gt(1).any():
            raise ValueError(f"Inconsistent date-level {flag_name} across methods")
    return daily


def means(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)


def paired(frame, scope, rng):
    scores = frame.pivot(index="date", columns="model", values="official_score")
    dates = frame.drop_duplicates("date").set_index("date").reindex(scores.index)
    keep = dates.bear.eq(1) if scope == "bear" else np.ones(len(dates), dtype=bool)
    n = (dates.n_eval * keep).to_numpy()
    diffs = np.column_stack([scores[a] - scores[b] for a, b in PAIRS]) * n[:, None]
    observed = means(diffs.sum(axis=0), n.sum())
    draws = np.full((10000, len(PAIRS)), np.nan)
    for j in range(0, len(draws), 100):
        start = rng.integers(len(n), size=(100, (len(n) + 4) // 5))
        block = (start[:, :, None] + np.arange(5)) % len(n)
        indices = block.reshape(100, -1)[:, :len(n)]
        draws[j:j+100] = means(diffs[indices].sum(axis=1), n[indices].sum(axis=1)[:, None])
    return observed, draws


def comparison_rows(period, scope, observed, draws):
    valid = np.isfinite(draws).all(axis=1)
    ci = np.quantile(draws[valid], [.025, .975], axis=0) if valid.any() else np.full((2, len(PAIRS)), np.nan)
    return [dict(period=period, scope=scope, model=a, reference=b, mean_diff=observed[i],
                 lo95=ci[0, i], hi95=ci[1, i], valid_draws=int(valid.sum()))
            for i, (a, b) in enumerate(PAIRS)]


def report(out):
    out = Path(out)
    daily = load_daily(out)
    summaries, comparisons = [], []
    for scope in ("all", "bear"):
        # Match sampled indices across the two scopes. Mask after constructing the blocks.
        rng = np.random.default_rng(42)
        point, draws = [], []
        for period in PERIODS:
            part = daily[daily.period.eq(period)]
            observed, bootstrap = paired(part, scope, rng)
            comparisons.extend(comparison_rows(period, scope, observed, bootstrap))
            if period in YEARS:
                point.append(observed)
                draws.append(bootstrap)
        comparisons.extend(comparison_rows("cv", scope, np.mean(point, axis=0), np.mean(draws, axis=0)))
        for period in (*PERIODS, "cv"):
            part = daily[daily.period.isin(YEARS) if period == "cv" else daily.period.eq(period)]
            for model in MODELS:
                rows = part[part.model.eq(model)]
                chosen = rows[rows.bear.eq(1)] if scope == "bear" else rows
                scores = chosen.official_score
                weighted = (scores * chosen.n_eval).groupby(chosen.period).sum() / chosen.n_eval.groupby(chosen.period).sum()
                mean = weighted.reindex(YEARS).mean(skipna=False) if period == "cv" else weighted.mean()
                summaries.append(dict(period=period, scope=scope, model=model, days=len(scores),
                    n_eval=chosen.n_eval.sum(), score=mean, sum_score=scores.sum(min_count=1),
                    daily_mean=scores.mean(), win_rate=scores.gt(0).mean(),
                    rejected_days=chosen.rejection.sum(min_count=1),
                    rejection_unknown_days=int(chosen.rejection.isna().sum()),
                    regime_unknown_days=int(rows.bear.isna().sum())))
    summary, pairs = pd.DataFrame(summaries), pd.DataFrame(comparisons)
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "paired.csv", index=False)
    daily.loc[daily.bear.eq(1) | daily.rejection.eq(1)].sort_values(["date","model"]).to_csv(out / "event_dates.csv", index=False)
    lines = ["# EMA 規則評估", "", "CV 每年依可評股日數加權，三年等權。空頭日只取 bear=1；缺值日另外計數。rejection 計數是市場觸發日數，各模型共用。缺少真實前一場 OHLC 時保留缺值，B2 的 EMA 版本可回退原模型。日期區塊先從完整時間軸抽樣，再套用空頭條件。每年各抽循環五日區塊一萬次；抽樣後無空頭日的年度沒有條件平均，該次結果排除。CI 為逐比較雙側百分位區間。近期十日只作行為診斷。", "",
             "| 期間 | 評估日 | 方法 − 對照 | 加權日均分差 | 配對 95% CI |",
             "|---|---|---|---:|---|"]
    for row in pairs[pairs.period.isin(["cv","phase1","recent"])].itertuples():
        if row.model not in ("A2_ema","B2_ema") or row.reference == "rf":
            continue
        interval = f"[{row.lo95:+.7f}, {row.hi95:+.7f}]" if row.valid_draws else "無可估區間"
        difference = f"{row.mean_diff:+.7f}" if np.isfinite(row.mean_diff) else "無可評日期"
        lines.append(f"| {row.period} | {row.scope} | {row.model} − {row.reference} | {difference} | {interval} |")
    lines.extend(["", "[全模型分數及事件數](summary.csv) · [各年度、對原模型及對 RF 之區間](paired.csv) · [條件和拒絕日期](event_dates.csv) · [逐日分數](daily.csv)"])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return summary, pairs
