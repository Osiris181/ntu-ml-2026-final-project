"""Exposure, breadth, liquidity and limit-move diagnostics for rf / rf_0005 / gate_shrink. No fitting.

    .venv/bin/python -m members.jianxuan.shadow.tradability

Score identity per day: mean((2y-1)·r) = net·mean(r) + mean((2y-1-net)·(r-mean(r))), net = mean(2y-1).
The first term is the market (beta) part, the second the cross-sectional selection part.
Writes results/jianxuan_shadow/tradability/.
"""
import numpy as np
import pandas as pd

from members.jianxuan.shadow.cv_dual import decisions, load
from members.jianxuan.shadow.taiex import alerts, load_bars
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage11.common import ROOT

OUT = ROOT / "results/jianxuan_shadow/tradability"
RULES = ["rf", "rf_0005", "gate_shrink"]
LIMIT = 0.095          # open within 0.5 pt of the ±10% daily limit vs the previous close
# Taiwan day-trade round trip at list prices: 0.1425% commission each side + 0.15% day-trade sell tax.
ROUND_TRIP_COST = 2 * 0.001425 + 0.0015


def panel():
    names = [f"{p}_{y}" for p in ("original", "purged") for y in (2023, 2024, 2025)] + ["phase1"]
    src = ROOT / "results/jianxuan_stage11_v1/scores"
    dates = pd.concat(pd.read_pickle(src / f"{n}.pkl")[["date"]] for n in names + sorted(p.stem for p in src.glob("2026-*.pkl"))).date.unique()
    gate = alerts(pd.to_datetime(dates), load_bars())
    frames = []
    for n in names + sorted(p.stem for p in src.glob("2026-*.pkl")):
        _, snap = load(n, gate)
        flags, _ = decisions(snap)
        window = "phase1" if n == "phase1" else n.split("_")[0] if "_" in n else "recent"
        frames.append(snap[["date", "stock_id", "r"]].join(flags[RULES].astype(int)).assign(window=window))
    ledger = ROOT / "results/jianxuan_shadow/predictions"
    for day in ("2026-11-30", "2026-12-01"):
        y = {rule: pd.read_csv(ledger / f"{day}_{rule}.csv", dtype=str).set_index("id")[day].astype(int) for rule in RULES}
        frames.append(pd.DataFrame(y).rename_axis("stock_id").reset_index().assign(date=pd.Timestamp(day), window="live_1130_1201"))
    return pd.concat(frames, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    market, _, _ = load_inputs(ROOT / "data", ROOT / "data_new")
    m = market.sort_values(["stock_id", "date"]).copy()
    prev_close = m.groupby("stock_id")["etl:adj_close"].shift(1)
    m["open_gap"] = m["etl:adj_open"] / prev_close - 1
    m["amount_t1"] = m.groupby("stock_id")["price:成交金額"].shift(1)
    m["r_live"] = m["etl:adj_close"] / m["etl:adj_open"] - 1
    p = panel().merge(m[["date", "stock_id", "open_gap", "amount_t1", "r_live"]], on=["date", "stock_id"], how="left")
    p["r"] = p.r.fillna(p.r_live)
    p = p[p.window.ne("purged")]                     # purged reuses the same dates/outcomes as original

    daily = []
    for (window, date), g in p.groupby(["window", "date"]):
        r = g.r.to_numpy()
        known = np.isfinite(r).all()
        for rule in RULES:
            s = 2 * g[rule].to_numpy() - 1
            net = s.mean()
            row = dict(window=window, date=date, rule=rule, n_long=int(g[rule].sum()), net_exposure=net)
            if known:
                row.update(score=(s * r).mean(), market_part=net * r.mean(),
                           selection_part=((s - net) * (r - r.mean())).mean())
            prev = None
            daily.append(row)
    daily = pd.DataFrame(daily).sort_values(["rule", "date"])
    # Decision turnover: share of the 50 stocks whose 0/1 changed from the previous session (same window).
    wide = p.pivot_table(index=["window", "date"], columns="stock_id", values=RULES)
    for rule in RULES:
        w = wide[rule]
        flips = w.groupby(level="window").diff().abs().mean(axis=1)
        daily.loc[daily.rule.eq(rule), "decision_turnover"] = daily.loc[daily.rule.eq(rule)].set_index(
            ["window", "date"]).index.map(flips)
    daily.to_csv(OUT / "daily.csv", index=False)

    summary = daily.groupby(["window", "rule"]).agg(
        days=("date", "size"), mean_longs=("n_long", "mean"), min_longs=("n_long", "min"),
        p10_longs=("n_long", lambda s: s.quantile(.1)), days_le_8_longs=("n_long", lambda s: int((s <= 8).sum())),
        mean_net_exposure=("net_exposure", "mean"), mean_score=("score", "mean"),
        market_part=("market_part", "mean"), selection_part=("selection_part", "mean"),
        decision_turnover=("decision_turnover", "mean"))
    summary["cost_hurdle_x"] = ROUND_TRIP_COST / summary.mean_score
    summary.to_csv(OUT / "summary.csv")

    liq = []
    for rule in RULES:
        for side, mask in (("long", p[rule].eq(1)), ("short", p[rule].eq(0))):
            q = p[mask & p.window.ne("live_1130_1201")]
            liq.append(dict(rule=rule, side=side, stock_days=len(q),
                            median_amount_t1_million=q.amount_t1.median() / 1e6,
                            limit_up_open_share=(q.open_gap >= LIMIT).mean(),
                            limit_down_open_share=(q.open_gap <= -LIMIT).mean()))
    liq = pd.DataFrame(liq)
    liq.to_csv(OUT / "liquidity.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary.round(6).to_string())
    print(liq.round(6).to_string(index=False))
    print(f"round-trip cost assumption {ROUND_TRIP_COST:.5f}")


if __name__ == "__main__":
    main()
