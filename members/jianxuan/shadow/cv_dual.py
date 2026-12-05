"""Score the pre-registered bull/bear gate (PREREG.md) on the saved Phase B RF scores. No fitting.

    .venv/bin/python -m members.jianxuan.shadow.cv_dual

Reads results/jianxuan_stage11_v1/scores/*.pkl (per-seed retail α RF scores already returned from Andrea) and
writes results/jianxuan_shadow/cv_dual/. Rules and promotion gates match the Phase B comparison.
"""
import numpy as np
import pandas as pd

from members.jianxuan.shadow.taiex import SHIFT, alerts, load_bars, FROZEN
from members.jianxuan.stage1.common import decide
from members.jianxuan.stage11.common import ROOT
from members.jianxuan.stage11.literature.stats import paired_stats

SRC = ROOT / "results/jianxuan_stage11_v1/scores"
OUT = ROOT / "results/jianxuan_shadow/cv_dual"
ARMS = ["rf", "rf_0005", "gate_shrink", "gate_dual"]
FLOOR = {"gate_shrink", "gate_dual"}          # three-long daily floor, as in Phase B
YEARS = ["2023", "2024", "2025"]


def with_arms(frame, flags):
    f = frame.merge(flags[["bear", "bull"]].rename(columns={"bear": "bear_gate"}), left_on="date",
                    right_index=True, how="left", validate="many_to_one")
    if f[["bear_gate", "bull"]].isna().any().any():
        raise ValueError("Missing or stale gate input")
    if not np.allclose(f.gate_shrink, f.rf - SHIFT * f.bear_gate, atol=1e-12):
        raise ValueError("Recomputed bear gate does not reproduce Phase B gate_shrink")
    f["rf_0005"] = f.rf - SHIFT
    f["gate_dual"] = f.rf - SHIFT * f.bear_gate + SHIFT * f.bull
    return f


def decisions(scores):
    flags = scores[ARMS].gt(0)
    by = ["date", "seed"] if "seed" in scores else ["date"]
    ordered = scores.sort_values([*by, "stock_id"])
    for arm in FLOOR:
        rank = ordered.groupby(by)[arm].rank(ascending=False, method="first")
        flags[arm] |= rank.reindex(flags.index).le(3)
    return flags, (2 * flags.astype(int) - 1).mul(scores.r, axis=0)


def load(name, gate):
    f = pd.read_pickle(SRC / f"{name}.pkl").reset_index(drop=True)
    f["date"] = pd.to_datetime(f.date)
    f["stock_id"] = f.stock_id.astype(str)
    f = with_arms(f, gate)
    snapshot = f.groupby(["date", "stock_id"], as_index=False).agg(
        **{a: (a, "mean") for a in ARMS}, r=("r", "first"), rank_atr=("rank_atr", "first"),
        bear_gate=("bear_gate", "first"), bull=("bull", "first"))
    return f, snapshot


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in SRC.glob("*.pkl"))
    dates = pd.concat(pd.read_pickle(SRC / f"{n}.pkl")[["date"]] for n in names).date.unique()
    # CV dates end 2025: the frozen TAIEX cache is enough; later dates need the extended series.
    gate = alerts(pd.to_datetime(dates), load_bars())
    gate.to_csv(OUT / "gate_flags.csv")
    daily, cells, slices = [], [], []
    for name in names:
        if name.startswith(("original_", "purged_")):
            protocol, period = name.split("_")
        else:
            protocol = period = "phase1" if name == "phase1" else "recent"
        frame, snap = load(name, gate)
        flags, score = decisions(snap)
        g = score.groupby(snap.date)
        daily.append(g.mean().assign(n_eval=g.size(), protocol=protocol, period=period,
                                     bear=snap.groupby("date").bear_gate.first(), bull=snap.groupby("date").bull.first(),
                                     **{f"n_long_{a}": flags[a].groupby(snap.date).sum() for a in ARMS}))
        if protocol in ("original", "purged"):
            _, per_seed = decisions(frame)
            for seed, s in per_seed.groupby(frame.seed):
                cells.extend(dict(protocol=protocol, fold=period, seed=seed, model=a, official_score=s[a].mean()) for a in ARMS)
            for label, mask in (("low_atr", snap.rank_atr.le(.25)), ("high_atr", snap.rank_atr.gt(.75)),
                                ("bear_days", snap.bear_gate.eq(1)), ("bull_days", snap.bull.eq(1)),
                                ("neutral_days", snap.bear_gate.eq(0) & snap.bull.eq(0))):
                for a in ARMS:
                    slices.append(dict(protocol=protocol, period=period, slice=label, model=a, n=int(mask.sum()),
                                       pnl=score.loc[mask, a].sum(), longs=int(flags.loc[mask, a].sum())))
    daily = pd.concat(daily).rename_axis("date").reset_index()
    daily.to_csv(OUT / "daily.csv", index=False)
    cells = pd.DataFrame(cells)
    cells.to_csv(OUT / "seed_year.csv", index=False)
    sl = pd.DataFrame(slices).groupby(["protocol", "slice", "model"])[["n", "pnl", "longs"]].sum()
    sl["mean_score"], sl["long_fraction"] = sl.pnl / sl.n, sl.longs / sl.n
    sl.to_csv(OUT / "slices.csv")

    rows = []
    for protocol, d in daily.groupby("protocol"):
        groups = [g.set_index("date") for _, g in d.groupby("period")]
        stats = paired_stats(groups, ARMS)
        stats["mean"] = np.mean([np.average(g[ARMS], axis=0, weights=g.n_eval) for g in groups], axis=0)
        stats["total"] = d[ARMS].sum().to_numpy()
        stats["days"] = len(d)
        stats["win_rate"] = d[ARMS].gt(0).mean().to_numpy()
        stats["avg_longs"] = [d[f"n_long_{a}"].mean() for a in ARMS]
        if protocol in ("original", "purged"):
            part = cells[cells.protocol.eq(protocol)]
            for a in ARMS:
                status, info = decide(part[part.model.eq(a)], part[part.model.eq("rf")])
                stats.loc[a, ["wins", "worst_year_diff", "keep"]] = [info["wins"], info["worst_year_diff"],
                                                                    "reference" if a == "rf" else status]
                stats.loc[a, "low_atr_long"] = sl.loc[(protocol, "low_atr", a), "long_fraction"]
                stats.loc[a, "high_atr_long"] = sl.loc[(protocol, "high_atr", a), "long_fraction"]
        rows.append(stats.rename_axis("model").reset_index().assign(protocol=protocol))
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)

    s = summary.set_index(["protocol", "model"])
    checks = []
    for a in ARMS[1:]:
        checks.append(dict(model=a,
            original_keep=s.loc[("original", a), "keep"] == "Keep", purged_keep=s.loc[("purged", a), "keep"] == "Keep",
            positive_paired_lower=s.loc[("original", a), "lo95"] > 0 and s.loc[("purged", a), "lo95"] > 0,
            low_atr_longer=all(s.loc[(p, a), "low_atr_long"] > s.loc[(p, a), "high_atr_long"] for p in ("original", "purged")),
            phase1_no_veto=s.loc[("phase1", a), "hi95"] >= 0, recent_no_veto=s.loc[("recent", a), "hi95"] >= 0))
    checks = pd.DataFrame(checks)
    checks["passes_all"] = checks.drop(columns="model").all(axis=1)
    checks.to_csv(OUT / "checks.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary.round(6).to_string())
    print(checks.to_string())
    print(sl.xs("purged").round(6).to_string())


if __name__ == "__main__":
    main()
