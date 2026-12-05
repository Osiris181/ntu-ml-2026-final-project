"""12/05 ranking: Phase 2 window 11/16–12/04 and 2023–2025 purged CV split by regime, from archived daily scores.

    .venv/bin/python -m members.jianxuan.shadow.ranking_1205 [out_dir]

Reads only existing result files (no training, no 2026/1–5 data). Writes recent_daily.csv, recent_totals.csv and
cv_regime.csv to out_dir (default results/jianxuan_shadow/ranking_1205).

- Recent: rf / cluster / A2_gap / A2_ema / top3_vote / diverse_vote per stock from diverse_vote/recent_stocks.csv;
  rf_0005 and gate_shrink from ledger.csv through 11/30, then recomputed for 12/01–12/04 from the archived
  five-seed α files. gate_shrink 12/04 is computed both ways because taiex.csv stops at 12/01.
- CV: every method's purged daily score minus RF's on the same 724 sessions, split by the ex-ante bear alert
  (TAIEX up to t−1) and by the ex-post sign of the 50-stock mean return.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "results"
ALPHA = {"2026-12-01": "jianxuan_stage11_1201/RF_0005.scores.csv", "2026-12-02": "jianxuan_stage11_1202/scores.csv",
         "2026-12-03": "jianxuan_stage11_1203/scores.csv", "2026-12-04": "jianxuan_stage11_1204/scores.csv"}
VOTE_COLS = {"rf": "rf", "cluster_lgbm": "cluster", "A2_gap": "gap", "A2_ema": "ema", "top3_vote": "vote",
             "diverse_vote": "new"}


def score(y, r):
    return float(((2 * y.astype(int) - 1) * r).mean())


def recent():
    st = pd.read_csv(R / "jianxuan_shadow/diverse_vote/recent_stocks.csv", dtype={"stock_id": str})
    for c in VOTE_COLS.values():
        st[c] = st[c].astype(str).map({"True": 1, "False": 0, "1": 1, "0": 0})
    rows = []
    for day, g in st.groupby("date"):
        row = {name: score(g[c], g.r) for name, c in VOTE_COLS.items()}
        row.update(date=day, market=float(g.r.mean()), all_zero=score(pd.Series(0, index=g.index), g.r))
        rows.append(row)
    d = pd.DataFrame(rows).set_index("date")

    led = pd.read_csv(R / "jianxuan_shadow/ledger.csv").pivot(index="date", columns="rule", values="score")
    for rule in ("rf_0005", "gate_shrink"):
        d[rule] = led[rule].reindex(d.index)
    d["gate_shrink_if_alert_1204"] = d["gate_shrink"]
    for day, path in ALPHA.items():
        a = pd.read_csv(R / path, dtype={"stock_id": str}).rename(columns={"mean_alpha": "alpha", "score": "alpha"})
        a = a[a.date.eq(day)] if "date" in a else a
        m = a[["stock_id", "alpha"]].merge(st[st.date.eq(day)][["stock_id", "r", "rf"]], on="stock_id",
                                           validate="one_to_one")
        assert len(m) == 50 and np.isclose(score(m.alpha > 0, m.r), d.loc[day, "rf"])
        floor = m.alpha.rank(ascending=False, method="first").le(3)
        d.loc[day, "rf_0005"] = score(m.alpha > 0.0005, m.r)
        d.loc[day, "gate_shrink"] = score((m.alpha > 0) | floor, m.r)                 # no alert on 12/01–12/03
        d.loc[day, "gate_shrink_if_alert_1204"] = score(((m.alpha > 0.0005) if day == "2026-12-04" else (m.alpha > 0))
                                                        | floor, m.r)
    assert d.notna().all().all() and len(d) == 15
    up = d.market > 0
    totals = pd.DataFrame({"total_15d": d.sum(), "mean": d.mean(), "positive_days": (d > 0).sum(),
                           "total_down_days": d[~up].sum(), "total_up_days": d[up].sum()}).drop("market")
    return d, totals.sort_values("total_15d", ascending=False)


def cv_regime():
    s11 = pd.read_csv(R / "jianxuan_stage11_v1/daily.csv")
    s11 = s11[s11.protocol.eq("purged")].set_index("date")
    b = s11[["bear", "rf", "all_zero"]].assign(market=-s11.all_zero, year=s11.period.astype(int))
    cols = {c: s11[c] for c in ["futures", "tug", "structure", "multiview", "gate_shrink", "all_zero"]}
    dual = pd.read_csv(R / "jianxuan_shadow/cv_dual/daily.csv")
    dual = dual[dual.protocol.eq("purged")].set_index("date")
    assert np.allclose(dual.rf.reindex(b.index), b.rf)
    cols["rf_0005"], cols["gate_dual"] = dual.rf_0005, dual.gate_dual
    p4 = pd.read_csv(R / "jianxuan_stage11_part4/daily.csv")
    w = p4[p4.period.isin(["2023", "2024", "2025"])].pivot(index="date", columns="model", values="official_score")
    assert np.allclose(w.rf.reindex(b.index), b.rf)
    cols |= {c: w[c] for c in w.columns if c != "rf"}
    cols["top3_vote"] = pd.read_csv(R / "jianxuan_shadow/top3_vote/daily.csv").set_index("date").vote
    dv = pd.read_csv(R / "jianxuan_shadow/diverse_vote/cv_daily.csv").set_index("date")
    assert np.allclose(dv.rf.reindex(b.index), b.rf)
    cols["diverse_vote"] = dv.new
    out = []
    for name, ser in cols.items():
        x = ser.reindex(b.index)
        assert x.notna().all(), name
        d = x - b.rf
        row = dict(method=name, cv=x.groupby(b.year).mean().mean(), d_cv=d.groupby(b.year).mean().mean())
        for label, mask in [("bear_alert", b.bear.eq(1)), ("no_alert", b.bear.eq(0)),
                            ("market_up", b.market > 0), ("market_down", b.market <= 0)]:
            row[f"d_{label}"], row[f"n_{label}"] = d[mask].mean(), int(mask.sum())
        for y in (2023, 2024, 2025):
            row[f"d_{y}"] = d[b.year.eq(y)].mean()
        row["years_beating_rf"] = int((d.groupby(b.year).mean() > 0).sum())
        out.append(row)
    return pd.DataFrame(out).sort_values("cv", ascending=False)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "jianxuan_shadow/ranking_1205"
    out.mkdir(parents=True, exist_ok=True)
    daily, totals = recent()
    daily.to_csv(out / "recent_daily.csv")
    totals.to_csv(out / "recent_totals.csv")
    cv_regime().to_csv(out / "cv_regime.csv", index=False)
    print(totals.round(4).to_string())


if __name__ == "__main__":
    main()
