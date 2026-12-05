"""Stage 0: pipeline/timing audit, data-quality scan and worst-case error analysis. Trains nothing.

    uv run python -m members.jianxuan.stage0.diagnose        # about 1 min; writes results/jianxuan_stage0_v1/

Inputs: raw data, shared F0, and the saved per-row validation scores of E4
(results/jianxuan_rf_e4_v1/scores.csv.gz: `regressor` and `alpha`, 3 folds x 5 seeds).
Only dates up to 2025-12-31 are read for labels/returns, so the Jan-May 2026 holdout is untouched
(the timing check of the updated global file uses Sep-Nov 2026 feature values and opening gaps only).
Realized same-day quantities (gap, market move) are used for DIAGNOSIS only, never as features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.model import top_half_by_day
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.features import load_f0_dataset
from shared.preprocessing import NUMERIC_FEATURES
from shared.updated_features import load_updated_market

O, H, L, C = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close"
VOL, CNT = "price:成交股數", "price:成交筆數"
FOREIGN = "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)"
END = "2025-12-31"
SOURCES = ("alpha", "regressor")


def section(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def add_basics(market: pd.DataFrame) -> pd.DataFrame:
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m.groupby("stock_id", sort=False)
    m["r"] = (m[C] - m[O]) / m[O]
    m["prev_close"] = by[C].shift(1)
    m["gap"] = m[O] / m["prev_close"] - 1                 # known only AT the open: diagnosis only
    m["cc"] = m[C] / m["prev_close"] - 1
    return m


# ------------------------------------------------------------------ 1. timing
def global_alignment(g: pd.DataFrame, day: pd.DataFrame, label: str) -> list[dict]:
    """Correlate each global row's return with Taiwan's same-date opening gap / intraday / close-close."""
    g = g.sort_values("date").reset_index(drop=True)
    rows = []
    for col in ("^IXIC", "^GSPC", "^VIX", "^TWII"):
        ret = g[col] / g[col].shift(1) - 1
        for name, series in (("row dated t", ret), ("previous row (what F0 uses)", ret.shift(1)), ("next row", ret.shift(-1))):
            j = pd.DataFrame({"date": g["date"], "x": series}).merge(day, on="date").dropna()
            rows.append({"file": label, "series": col, "row": name, "n": len(j),
                         "corr_with_TW_gap_t": j["x"].corr(j["gap"]), "corr_with_TW_intraday_t": j["x"].corr(j["r"]),
                         "corr_with_TW_close_to_close_t": j["x"].corr(j["cc"])})
    return rows


def timing_audit(m: pd.DataFrame, f0: pd.DataFrame, data_dir: Path, update_dir: Path, stock_ids, out: Path) -> dict:
    section("1. PIPELINE / TIMING AUDIT")
    day = m.groupby("date")[["gap", "r", "cc"]].mean().reset_index()
    rows = global_alignment(load_global(data_dir), day[day["date"] <= END], "original (2020-2025)")
    um = add_basics(pd.concat([m[m["date"] > "2026-08-01"][KEYS + [O, H, L, C]],
                               load_updated_market(update_dir, stock_ids)[KEYS + [O, H, L, C]]]))
    uday = um[um["date"] >= "2026-09-01"].groupby("date")[["gap", "r", "cc"]].mean().reset_index()
    g_all = pd.concat([load_global(data_dir), load_global(update_dir)])
    rows += global_alignment(g_all[g_all["date"] >= "2026-08-25"], uday, "updated (2026-09..11)")
    table = pd.DataFrame(rows)
    table.to_csv(out / "timing_global_alignment.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # F0 lag verification: recompute three lagged fields straight from raw data.
    by = m.groupby("stock_id", sort=False)
    check = m[KEYS].assign(intraday=by["r"].shift(1), foreign=(by[FOREIGN].shift(2) / by[VOL].shift(2)),
                           rsi=by["RSI"].shift(1) / 100).merge(f0, on=KEYS)
    lag_ok = {"intraday_return_1d == r[t-1]": float((check["intraday"] - check["intraday_return_1d"]).abs().max()),
              "foreign_net_buy_ratio == raw[t-2]": float((check["foreign"].replace([np.inf, -np.inf], np.nan)
                                                          - check["foreign_net_buy_ratio"]).abs().max()),
              "rsi_normalized == RSI[t-1]/100": float((check["rsi"] - check["rsi_normalized"]).abs().max())}
    print("\nF0 lag check (max abs difference vs. recomputation from raw):", json.dumps(lag_ok))

    # Do supplied technical indicators dated d include day d's close?
    tr = m[m["date"] <= END]
    by = tr.groupby("stock_id", sort=False)
    d_rsi = tr["RSI"] - by["RSI"].shift(1)
    tech = {"corr(RSI[d]-RSI[d-1], close-to-close return d)": float(d_rsi.corr(tr["cc"])),
            "corr(RSI[d]-RSI[d-1], close-to-close return d+1)": float(d_rsi.corr(by["cc"].shift(-1)))}
    best = min(range(3, 61), key=lambda n: (by[C].transform(lambda s: s.rolling(n).mean()) - tr["SMA"]).abs().median())
    err_d = float(((by[C].transform(lambda s: s.rolling(best).mean()) - tr["SMA"]).abs() / tr[C]).median())
    tech["SMA best window (sessions, ending on d)"] = best
    tech["SMA median relative error with that window"] = err_d
    print("Technical indicators:", json.dumps(tech))

    # What does the institutional one-extra-day delay cost? Daily cross-sectional rank IC with r[t].
    ratio = (tr[FOREIGN] / tr[VOL]).replace([np.inf, -np.inf], np.nan)
    ic = {}
    for lag in (1, 2):
        x = ratio.groupby(tr["stock_id"], sort=False).shift(lag)
        frame = pd.DataFrame({"date": tr["date"], "x": x, "r": tr["r"]}).dropna()
        daily = frame.groupby("date").apply(lambda d: d["x"].rank().corr(d["r"].rank()), include_groups=False)
        ic[f"foreign_net_buy_ratio[t-{lag}] rank IC mean / t-stat"] = (float(daily.mean()),
                                                                     float(daily.mean() / daily.std() * np.sqrt(len(daily))))
    print("Institutional lag (diagnostic; t-2 is the LOCKED team policy):", json.dumps(ic))
    return {"f0_lag_check": lag_ok, "technical": tech, "institutional_ic": ic}


# ------------------------------------------------------------------ 2. data quality
def quality_scan(m: pd.DataFrame, f0: pd.DataFrame, target_ids, out: Path) -> dict:
    section("2. DATA QUALITY (2020-01-01 .. 2025-12-31)")
    tr = m[m["date"] <= END].copy()
    tr["year"] = tr["date"].dt.year
    tr["is_target"] = tr["stock_id"].isin(target_ids)
    f = f0[f0["date"] <= END]
    nan = f[list(NUMERIC_FEATURES)].isna().mean().sort_values(ascending=False)
    first20 = f.groupby("stock_id")["date"].rank() <= 20
    print("F0 missing share (top 6):", {k: round(v, 5) for k, v in nan.head(6).items()})
    print("  of all missing cells, share in each stock's first 20 sessions:",
          round(float(f.loc[first20, list(NUMERIC_FEATURES)].isna().sum().sum()
                      / max(1, f[list(NUMERIC_FEATURES)].isna().sum().sum())), 3))
    inf = int(np.isinf(f[list(NUMERIC_FEATURES)].to_numpy(dtype=float)).sum())
    one_price = (tr[H] == tr[L])
    flags = pd.DataFrame({
        "rows": 1, "r_missing": tr["r"].isna(), "r_eq_0 (flat, y=0, contributes 0)": tr["r"] == 0,
        "|r|>5%": tr["r"].abs() > 0.05, "|r|>7%": tr["r"].abs() > 0.07, "|r|>10%": tr["r"].abs() > 0.10,
        "|close/prev_close-1|>10.5% (beyond daily limit)": tr["cc"].abs() > 0.105,
        "|gap|>5%": tr["gap"].abs() > 0.05,
        "volume==0": tr[VOL] == 0, "high==low (one-price day)": one_price,
        "one-price & |cc|>9% (locked limit)": one_price & (tr["cc"].abs() > 0.09),
        "open at limit (|gap|>9.5%)": tr["gap"].abs() > 0.095,
        "y != (close>open)": tr["y"] != (tr[C] > tr[O]).astype(int),
    })
    by_year = flags.groupby(tr["year"]).sum().astype(int)
    by_year.loc["all"] = by_year.sum()
    by_year.loc["target50_all"] = flags[tr["is_target"]].sum().astype(int)
    by_year.T.to_csv(out / "quality_flags_by_year.csv")
    with pd.option_context("display.width", 250):
        print(by_year.T.to_string())
    q = tr["r"].quantile([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999])
    print("r quantiles:", {f"{k:.3f}": round(v, 4) for k, v in q.items()}, "| min", round(tr["r"].min(), 4),
          "max", round(tr["r"].max(), 4), "| inf cells in F0:", inf)
    extreme = tr.loc[tr["cc"].abs() > 0.105, KEYS + ["gap", "r", "cc", VOL]].sort_values("cc", key=np.abs, ascending=False)
    extreme.to_csv(out / "quality_beyond_limit_rows.csv", index=False)
    print(f"Rows beyond the 10% daily limit: {len(extreme)}; first rows:\n{extreme.head(8).to_string(index=False)}")
    absr = tr["r"].abs()
    conc = {f"top {p:.0%} |r| rows hold share of sum|r|": float(absr[absr >= absr.quantile(1 - p)].sum() / absr.sum())
            for p in (0.01, 0.05, 0.10)}
    print("Concentration of the score's weight:", {k: round(v, 3) for k, v in conc.items()})
    return {"f0_missing_share": nan.head(6).to_dict(), "concentration": conc}


# ------------------------------------------------------------------ 3. error analysis
def pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def error_analysis(m: pd.DataFrame, f0: pd.DataFrame, scores_path: Path, target_ids, out: Path) -> dict:
    section("3. WORST-CASE ERROR ANALYSIS (validation 2023-2025, target 50, 5 seeds)")
    s = pd.read_csv(scores_path, dtype={"stock_id": str}, parse_dates=["date"]).sort_values(["seed", "date", "stock_id"])
    val = m[m["stock_id"].isin(target_ids) & m["date"].between("2023-01-01", END)]
    feats = f0[KEYS + ["atr_normalized", "intraday_return_1d", "relative_volume_20d", "momentum_5d"]]
    base = val[KEYS + ["r", "gap", "cc"]].merge(feats, on=KEYS)
    day = base.groupby("date")["r"].agg(mkt="mean", disp="std").reset_index()
    base = base.merge(day, on="date")
    base["year"] = base["date"].dt.year
    base["alpha_real"] = base["r"] - base["mkt"]
    base["rel_gap"] = base["gap"] - base.groupby("date")["gap"].transform("mean")
    for col in ("atr_normalized", "relative_volume_20d"):
        base[f"{col}_xs_pct"] = base.groupby("date")[col].rank(pct=True)
    daily_abs = day.assign(abs_mkt_pct=pct_rank(day["mkt"].abs()), disp_pct=pct_rank(day["disp"]))
    base = base.merge(daily_abs[["date", "abs_mkt_pct", "disp_pct"]], on="date")

    baselines = base.groupby("year")["r"].mean()
    print("Baselines per year  All-1:", {int(k): round(v, 6) for k, v in baselines.items()},
          " All-0:", {int(k): round(-v, 6) for k, v in baselines.items()})
    result = {}
    for source in SOURCES:
        parts = []
        for seed, grp in s.groupby("seed"):
            parts.append(grp[KEYS].assign(seed=seed, pred=top_half_by_day(grp["date"], grp[source])))
        p = pd.concat(parts).merge(base, on=KEYS)
        p["contrib"] = (2 * p["pred"] - 1) * p["r"]
        row = p.groupby(KEYS).agg(contrib=("contrib", "mean"), pred_share=("pred", "mean")).reset_index().merge(base, on=KEYS)
        cv = p.groupby(["seed", "year"])["contrib"].mean().groupby("year").mean()
        print(f"\n--- {source}__top_half: per-year score {dict((int(k), round(v, 6)) for k, v in cv.items())}, "
              f"mean {cv.mean():.6f}")

        worst = row.nsmallest(100, "contrib").copy()
        worst.to_csv(out / f"worst100_{source}.csv", index=False)
        total = row["contrib"].sum()
        info = {
            "sum of worst-100 contributions / total score sum": float(worst["contrib"].sum() / total),
            "share of all rows": 100 / len(row),
            "by year": worst["year"].value_counts().sort_index().to_dict(),
            "distinct dates": int(worst["date"].nunique()), "distinct stocks": int(worst["stock_id"].nunique()),
            "top stocks": worst["stock_id"].value_counts().head(8).to_dict(),
            "predicted 1 and fell": int((worst["pred_share"] > 0.5).sum()),
            "predicted 0 and rose": int((worst["pred_share"] <= 0.5).sum()),
            "seed agreement (share with all 5 seeds same side)": float(worst["pred_share"].isin([0, 1]).mean()),
            "median |r|": float(worst["r"].abs().median()),
            "median |market move| pct-rank of the day (0.5 = typical)": float(worst["abs_mkt_pct"].median()),
            "share on top-10% |market move| days": float((worst["abs_mkt_pct"] > 0.9).mean()),
            "median dispersion pct-rank of the day": float(worst["disp_pct"].median()),
            "share of |r| explained by market (|mkt| / |r|, median)": float((worst["mkt"].abs() / worst["r"].abs()).median()),
            "share with |gap| > 2%": float((worst["gap"].abs() > 0.02).mean()),
            "  same share over all rows": float((row["gap"].abs() > 0.02).mean()),
            "gap up then fell (gap>1% & r<0)": int(((worst["gap"] > 0.01) & (worst["r"] < 0)).sum()),
            "gap down then rose (gap<-1% & r>0)": int(((worst["gap"] < -0.01) & (worst["r"] > 0)).sum()),
            "gap up then rose more (gap>1% & r>0)": int(((worst["gap"] > 0.01) & (worst["r"] > 0)).sum()),
            "gap down then fell more (gap<-1% & r<0)": int(((worst["gap"] < -0.01) & (worst["r"] < 0)).sum()),
            "median ATR cross-sectional pct-rank (0.5 = typical)": float(worst["atr_normalized_xs_pct"].median()),
            "share in top-20% ATR stocks of the day": float((worst["atr_normalized_xs_pct"] > 0.8).mean()),
            "median relative-volume pct-rank": float(worst["relative_volume_20d_xs_pct"].median()),
            "median |previous-day intraday return|": float(worst["intraday_return_1d"].abs().median()),
            "  same over all rows": float(row["intraday_return_1d"].abs().median()),
        }
        for k, v in info.items():
            print(f"  {k}: {v if not isinstance(v, float) else round(v, 4)}")
        print("  dates with most worst-100 rows:",
              {str(k.date()): int(v) for k, v in worst["date"].value_counts().head(6).items()})
        result[source] = info

        tables = {}
        def bucket(name, key, bins, labels=None):
            g = row.assign(b=pd.qcut(key, bins, labels=labels, duplicates="drop") if isinstance(bins, int)
                           else pd.cut(key, bins, labels=labels))
            t = g.groupby("b", observed=True).agg(rows=("contrib", "size"), mean_contrib=("contrib", "mean"),
                                                  sum_share=("contrib", lambda x: x.sum() / total),
                                                  up_pick_share=("pred_share", "mean"), mean_r=("r", "mean"),
                                                  mean_abs_r=("r", lambda x: x.abs().mean()))
            tables[name] = t
            print(f"\n  [{source}] by {name}\n" + t.to_string(float_format=lambda v: f"{v:+.5f}"))
        bucket("day |market move| quintile (1=calm, 5=big)", row["abs_mkt_pct"], [0, .2, .4, .6, .8, 1], [1, 2, 3, 4, 5])
        bucket("day market direction", row["mkt"], [-1, -0.01, -0.003, 0.003, 0.01, 1],
               ["<-1%", "-1..-0.3%", "flat", "0.3..1%", ">1%"])
        bucket("day cross-sectional dispersion quintile", row["disp_pct"], [0, .2, .4, .6, .8, 1], [1, 2, 3, 4, 5])
        bucket("stock overnight gap (known only at the open)", row["gap"], [-1, -0.02, -0.005, 0.005, 0.02, 1],
               ["<-2%", "-2..-0.5%", "flat", "0.5..2%", ">2%"])
        bucket("stock ATR cross-sectional quintile (1=quiet)", row["atr_normalized_xs_pct"], [0, .2, .4, .6, .8, 1], [1, 2, 3, 4, 5])
        bucket("year", row["year"], [2022, 2023, 2024, 2025], [2023, 2024, 2025])
        pd.concat(tables).to_csv(out / f"buckets_{source}.csv")

        d = row.groupby("date").agg(contrib=("contrib", "mean"), mkt=("mkt", "first"), disp=("disp", "first")).reset_index()
        d.to_csv(out / f"daily_{source}.csv", index=False)
        dinfo = {"positive days": float((d["contrib"] > 0).mean()),
                 "corr(daily contrib, |market move|)": float(d["contrib"].corr(d["mkt"].abs())),
                 "corr(daily contrib, market move)": float(d["contrib"].corr(d["mkt"])),
                 "corr(daily contrib, dispersion)": float(d["contrib"].corr(d["disp"])),
                 "worst 20 days' share of total": float(d.nsmallest(20, "contrib")["contrib"].sum() / d["contrib"].sum()),
                 "best 20 days' share of total": float(d.nlargest(20, "contrib")["contrib"].sum() / d["contrib"].sum())}
        print(f"\n  [{source}] day level:", {k: round(v, 3) for k, v in dinfo.items()})
        print(d.nsmallest(8, "contrib").assign(date=lambda x: x["date"].dt.date).to_string(index=False,
              float_format=lambda v: f"{v:+.5f}"))
        result[source]["daily"] = dinfo
    return result


def main(data_dir: Path, update_dir: Path, f0_path: Path, scores_path: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    target_ids, stock_ids = load_metadata(data_dir)
    m = add_basics(load_market(data_dir))
    f0 = load_f0_dataset(f0_path)
    summary = {"timing": timing_audit(m, f0, data_dir, update_dir, stock_ids, out),
               "quality": quality_scan(m, f0, target_ids, out),
               "errors": error_analysis(m, f0, scores_path, target_ids, out)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "updated_data_7_Nov/data")
    parser.add_argument("--f0-path", type=Path, default=PROJECT_ROOT / "data/processed/f0.csv")
    parser.add_argument("--scores", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage0_v1")
    args = parser.parse_args()
    main(args.data_dir, args.update_dir, args.f0_path, args.scores, args.output_dir)
