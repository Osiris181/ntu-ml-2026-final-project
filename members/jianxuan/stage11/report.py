"""Report fixed candidates from shared-scorer daily output, retaining actual CV key counts."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loader import load_metadata

ROOT = Path(__file__).resolve().parents[3]
YEARS = ("2023", "2024", "2025")
PERIODS = (*YEARS, "phase1", "recent")


def calendar():
    """Independent date and stock-count manifest; skip outcome values."""
    ids, _ = load_metadata(ROOT / "data")
    with (ROOT / "sample_submission.csv").open(encoding="utf-8-sig") as f:
        phase1 = next(csv.reader(f))[1:]
    if len(set(phase1)) != 84:
        raise ValueError("Invalid Phase 1 date template")
    recent = pd.bdate_range("2026-11-16", "2026-11-27").strftime("%Y-%m-%d")
    counts = pd.concat([
        pd.read_csv(ROOT / directory / "market" / f"{stock}.csv", usecols=["date"])
        for directory in ("data", "data_new") for stock in ids
    ]).value_counts("date").sort_index()
    manifests = {year: counts[counts.index.str.startswith(year)] for year in YEARS}
    for label, dates in (("phase1", phase1), ("recent", recent)):
        manifest = counts.reindex(dates)
        if not manifest.eq(50).all():
            raise ValueError(f"Incomplete {label} outcome keys")
        manifests[label] = manifest
    return manifests


def paired_ci(frames, counts):
    """Synchronized 5-session circular blocks within each year; years equally weighted."""
    rng = np.random.default_rng(42)
    samples = np.zeros((10000, frames[YEARS[0]].shape[1]))
    for year in YEARS:
        frame = frames[year]
        n = counts[year].to_numpy()
        diff = frame.sub(frame["rf"], axis=0).to_numpy() * n[:, None]
        for start in range(0, len(samples), 100):
            blocks = rng.integers(len(n), size=(100, (len(n) + 4) // 5))
            idx = ((blocks[:, :, None] + np.arange(5)) % len(n)).reshape(100, -1)[:, :len(n)]
            samples[start:start+100] += diff[idx].sum(axis=1) / n[idx].sum(axis=1)[:, None] / 3
    return np.quantile(samples, [.025, .975], axis=0)


def report(out):
    out = Path(out)
    daily = pd.read_csv(out / "daily.csv", dtype={"period": str, "date": str})
    manifests = calendar()
    if set(daily.period) != set(PERIODS):
        raise ValueError("Report needs three CV folds and both report windows")
    models = list(daily.model.drop_duplicates())
    frames = {}
    for period in PERIODS:
        rows = daily[daily.period.eq(period)]
        frame = rows.pivot(index="date", columns="model", values="official_score").reindex(columns=models)
        counts = rows.pivot(index="date", columns="model", values="n_eval").reindex(columns=models)
        expected = manifests[period].sort_index()
        if not frame.index.equals(expected.index) or not counts.eq(expected, axis=0).all().all():
            raise ValueError(f"{period} dates, methods or evaluation counts differ from manifest")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Invalid score for {period}")
        frames[period] = frame
    result = pd.DataFrame(index=pd.Index(models, name="model"))
    year_scores = []
    for year in YEARS:
        n = manifests[year]
        score = frames[year].mul(n, axis=0).sum() / n.sum()
        result[f"score_{year}"] = score
        year_scores.append(score)
    result["purged_cv"] = sum(year_scores) / 3
    result["cv_delta"] = result.purged_cv - result.loc["rf", "purged_cv"]
    result["delta_ci_low"], result["delta_ci_high"] = paired_ci(frames, manifests)
    cv_daily = pd.concat([frames[year] for year in YEARS])
    result["cv_win_rate"] = cv_daily.gt(0).mean()
    result["cv_ir"] = np.sqrt(252) * cv_daily.mean() / cv_daily.std(ddof=1).replace(0, np.nan)
    result["cv_top3_net_share"] = cv_daily.apply(lambda s: s.nlargest(3).sum()) / cv_daily.sum().replace(0, np.nan)
    for period in ("phase1", "recent"):
        result[f"{period}_total"] = frames[period].sum()
        result[f"{period}_mean"] = frames[period].mean()
        result[f"{period}_win_rate"] = frames[period].gt(0).mean()
    result.to_csv(out / "summary.csv")
    table = [
        "| 方法 | Purged CV | 對 RF 日均差的 95% 區間 | CV 勝率 | 年化 IR | 前三日／淨總分 | Phase 1 總分 | Phase 1 勝率 | 近期總分 | 近期勝率 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, r in result.iterrows():
        table.append(f"| {model} | {r.purged_cv:.8f} | [{r.delta_ci_low:+.8f}, {r.delta_ci_high:+.8f}] | "
                     f"{r.cv_win_rate:.1%} | {r.cv_ir:.2f} | {r.cv_top3_net_share:.1%} | "
                     f"{r.phase1_total:.6f} | {r.phase1_win_rate:.1%} | {r.recent_total:.6f} | {r.recent_win_rate:.1%} |")
    notes = ("CV 各年依實際可評股日加權後，三年等權。歷史 724 個交易日中有 11 天僅有 49 筆可評股日。"
             "正式 Phase 1 共 84 天、近期 10 天，每天都有 50 檔。勝率為日分數嚴格大於零的比例。"
             "IR 為日均分除以樣本標準差乘 √252，參照零分基準。前三日占比以三個最高日分數之和除以淨總分，"
             "淨總分接近零時容易失真。95% 區間以年度內五日循環區塊配對抽樣一萬次，為逐方法區間，未校正多重比較。"
             "近期資料是已觀測視窗，只作實戰診斷。")
    (out / "summary.md").write_text("# Stage 11 評估\n\n" + "\n".join(table) + "\n\n" + notes + "\n")
    return result
