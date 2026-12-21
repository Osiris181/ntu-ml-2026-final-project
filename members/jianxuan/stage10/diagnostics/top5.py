"""Paired, within-year circular date-block comparison of the five fixed deployment rules."""
import numpy as np
import pandas as pd

from members.jianxuan.stage10.rank_phase2 import KEY, RESULTS, S9, S10, YEARS, average, read_saved

ARMS = ["lgbm_b", "ens_base_lgbm_a", "retail_thr_0005", "lgbm_a", "sbl_wyckoff"]
PAIRS = [(arm, "retail") for arm in ARMS] + [(ARMS[0], ARMS[1])]
RANKING = RESULTS / "jianxuan_stage10_phase2_ranking/ranking.csv"
DEST = RESULTS / "jianxuan_stage10_top5_diagnostics"


def replay():
    ref = pd.concat(read_saved(S10 / "parts" / f"{year}_42.csv.gz") for year in YEARS)
    r = ref.set_index(KEY).r.sort_index()
    if not r.index.is_unique or not np.isfinite(r).all():
        raise ValueError("Missing returns or duplicate reference rows")
    s = {name: average(read_saved(S9 / "preds" / f"{name}.csv.gz"), r.index)
         for name in ("base", "lgbm_b", "lgbm_a", "sbl_wyckoff")}
    scores = pd.DataFrame({**s, "ens_base_lgbm_a": (s["base"] + s["lgbm_a"]) / 2,
                           "retail_thr_0005": s["base"] - .0005}).rename(columns={"base": "retail"})
    flags = scores.gt(0)
    pnl = (2 * flags.astype(int) - 1).mul(r, axis=0)
    by_year = pnl.groupby(level="fold").mean()
    ranked = pd.read_csv(RANKING)
    for arm in scores.columns:
        ref_name = "base" if arm.startswith("retail") else arm
        rule = "thr_0.0005" if arm == "retail_thr_0005" else "natural"
        row, = ranked.loc[ranked.method.eq(ref_name) & ranked.rule.eq(rule), list(YEARS)].values
        np.testing.assert_allclose(by_year.loc[list(YEARS), arm], row, atol=1e-14, rtol=0)
    return pnl, flags


def main():
    pnl, flags = replay()
    delta = pd.DataFrame({a + "_vs_" + b: pnl[a] - pnl[b] for a, b in PAIRS})
    flips = pd.DataFrame({a + "_vs_" + b: flags[a] != flags[b] for a, b in PAIRS})
    date_groups = delta.groupby(level=["fold", "date"])
    counts = date_groups.size()
    sums = date_groups.sum()
    by_year = delta.groupby(level="fold").mean().loc[list(YEARS)]
    draws = np.zeros((10000, len(PAIRS)))
    rng = np.random.default_rng(42)
    for year in YEARS:
        daily = sums.loc[year].to_numpy()
        n = counts.loc[year].to_numpy()
        for start in range(0, len(draws), 100):
            starts = rng.integers(len(n), size=(100, (len(n) + 4) // 5))
            idx = ((starts[:, :, None] + np.arange(5)) % len(n)).reshape(100, -1)[:, :len(n)]
            draws[start:start + len(idx)] += daily[idx].sum(axis=1) / n[idx].sum(axis=1)[:, None] / len(YEARS)
    tail = 0.025 / len(PAIRS)
    intervals = np.quantile(draws, [0.025, 0.975, tail, 1-tail], axis=0)
    result = pd.DataFrame(intervals.T, index=delta.columns, columns=["lo95", "hi95", "lo_family", "hi_family"])
    result["mean_diff"] = by_year.mean()
    result["positive_years"] = by_year.gt(0).sum()
    for year in YEARS:
        result[f"diff_{year}"] = by_year.loc[year]
        result[f"excluding_{year}"] = by_year.drop(index=year).mean()
    result["flip_fraction"] = flips.mean()
    result["mean_flips_per_session"] = flips.sum() / len(counts)
    result["sessions"] = len(counts)
    result["stock_days"] = len(flags)
    DEST.mkdir(exist_ok=True)
    result.to_csv(DEST / "comparisons.csv", index_label="comparison")
    print(result[["mean_diff", "lo95", "hi95", "lo_family", "hi_family", "positive_years", "mean_flips_per_session"]])


if __name__ == "__main__":
    main()
