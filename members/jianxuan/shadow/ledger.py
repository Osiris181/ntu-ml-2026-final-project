"""Shadow ledger: rf, RF_0005, gate_shrink and the pre-registered gate_dual from 11/16 onward.

    .venv/bin/python -m members.jianxuan.shadow.taiex fetch          # after 14:00 Taipei, for tomorrow's gate
    .venv/bin/python -m members.jianxuan.shadow.ledger               # rebuild ledger + shadow prediction files
    .venv/bin/python -m members.jianxuan.shadow.ledger --scores PATH # add a day whose retail α scores live elsewhere

All four rules use the same five-seed mean retail α RF score (retrained through t-1). No rule is fitted here,
nothing is written to submissions/, and realized returns are read only to score past sessions.
"""
import argparse

import numpy as np
import pandas as pd

from members.jianxuan.shadow.taiex import SHIFT, alerts
from members.jianxuan.stage11.common import ROOT

OUT = ROOT / "results/jianxuan_shadow"
START = "2026-11-16"
RULES = ["rf", "rf_0005", "gate_shrink", "gate_dual", "all_zero"]
UPLOADS = OUT / "uploads.csv"


def read_scores(path, day=None):
    if path.suffix == ".pkl":
        f = pd.read_pickle(path)
        f = f.groupby(["date", "stock_id"], as_index=False).rf.mean().rename(columns={"rf": "alpha"})
    else:
        f = pd.read_csv(path, dtype={"stock_id": str})
        f = f.rename(columns={"mean_alpha": "alpha"} if "mean_alpha" in f else {"score": "alpha"})
    f["date"] = pd.to_datetime(f.date).dt.strftime("%Y-%m-%d")
    f["stock_id"] = f.stock_id.astype(str)
    f = f[["date", "stock_id", "alpha"]]
    if day is not None:
        f = f[f.date.eq(day)]
    return f.assign(source=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))


def candidate_sources():
    """Known retail α RF (base spec, natural, t-1 retrain) score files, in priority order."""
    yield from sorted((ROOT / "results/jianxuan_stage11_v1/scores").glob("2026-*.pkl"))
    yield from sorted((ROOT / "submissions").glob("jianxuan_rf_daily_retail_2026-*.scores.csv"))
    yield ROOT / "results/jianxuan_stage11_1130/inputs/retail_natural.scores.csv"
    yield ROOT / "results/jianxuan_stage11_1201/RF_0005.scores.csv"
    yield from sorted((OUT / "scores").glob("*.csv"))


def collect(extra):
    frames = [read_scores(p) for p in [*candidate_sources(), *extra] if p.exists()]
    frames = pd.concat(frames, ignore_index=True)
    frames = frames[frames.date >= START]
    # Where two sources cover one day they must agree (e.g. Phase B replay vs the daily file).
    spread = frames.groupby(["date", "stock_id"]).alpha.agg(lambda s: s.max() - s.min())
    agree = spread.groupby("date").max()
    first = frames.drop_duplicates(["date", "stock_id"], keep="first")
    if first.groupby("date").size().ne(50).any():
        raise ValueError(f"Each day needs 50 target stocks: {first.groupby('date').size().to_dict()}")
    return first, agree


def realized():
    rows = []
    for f in (ROOT / "data_new/market").glob("*.csv"):
        d = pd.read_csv(f, usecols=["date", "etl:adj_open", "etl:adj_close"])
        d = d[(d.date >= START) & (d["etl:adj_open"] > 0) & (d["etl:adj_close"] > 0)]
        rows.append(d.assign(stock_id=f.stem, r=d["etl:adj_close"] / d["etl:adj_open"] - 1)[["date", "stock_id", "r"]])
    return pd.concat(rows)


def decide(day):
    s = day.sort_values("stock_id").reset_index(drop=True)
    bear, bull = s.bear.iloc[0], s.bull.iloc[0]
    if np.isnan(bear) or np.isnan(bull):
        raise ValueError(f"Stale or missing TAIEX gate for {s.date.iloc[0]}; run taiex fetch")
    scores = {"rf": s.alpha, "rf_0005": s.alpha - SHIFT, "gate_shrink": s.alpha - SHIFT * bear,
              "gate_dual": s.alpha - SHIFT * bear + SHIFT * bull}
    out = {}
    for rule, v in scores.items():
        y = v.gt(0)
        if rule.startswith("gate_"):                 # Phase B three-long floor, stock-ID tie break
            y |= v.rank(ascending=False, method="first").le(3)
        out[rule] = y.astype(int)
    out["all_zero"] = pd.Series(0, index=s.index)
    return s.assign(**{f"y_{k}": v for k, v in out.items()})


def main(extra):
    scores, agree = collect(extra)
    flags = alerts(pd.to_datetime(scores.date.unique()))
    flags.index = flags.index.strftime("%Y-%m-%d")
    panel = scores.merge(flags[["bear", "bull", "source_date"]], left_on="date", right_index=True, validate="many_to_one")
    panel = pd.concat(decide(g) for _, g in panel.groupby("date"))
    panel = panel.merge(realized(), on=["date", "stock_id"], how="left", validate="one_to_one")
    order = pd.read_csv(ROOT / "sample_submission.csv", usecols=["id"], dtype=str).id
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for day, g in panel.groupby("date"):
        g = g.set_index("stock_id").loc[order]
        complete = g.r.notna().all()
        for rule in RULES:
            y = g[f"y_{rule}"]
            if rule != "all_zero":
                y.rename(day).rename_axis("id").reset_index().to_csv(pred_dir / f"{day}_{rule}.csv", index=False)
            rows.append(dict(date=day, rule=rule, n_long=int(y.sum()), bear=g.bear.iloc[0], bull=g.bull.iloc[0],
                             gate_source=g.source_date.iloc[0].date(), alpha_source=g.source.iloc[0],
                             source_disagreement=agree.get(day, 0.0),
                             score=((2 * y - 1) * g.r).mean() if complete else np.nan))
    ledger = pd.DataFrame(rows)
    ledger.to_csv(OUT / "ledger.csv", index=False)
    wide = ledger.pivot(index="date", columns="rule", values="score")[RULES]
    longs = ledger.pivot(index="date", columns="rule", values="n_long")[RULES[:-1]].add_prefix("n_")
    gate = ledger.drop_duplicates("date").set_index("date")[["bear", "bull"]]
    table = gate.join(wide).join(longs)
    uploaded = uploaded_scores(panel)
    if uploaded is not None:
        table = table.join(uploaded)
    done = table.dropna(subset=["rf"])
    totals = done[RULES + (["uploaded"] if "uploaded" in done else [])].sum()
    write_md(table, totals, len(done))
    print(table.round(6).to_string())
    print("totals over", len(done), "scored sessions:\n", totals.round(6).to_string())


def uploaded_scores(panel):
    """Optional: score the file actually uploaded each day, as recorded by the user in uploads.csv."""
    if not UPLOADS.exists():
        return None
    log = pd.read_csv(UPLOADS, dtype=str)
    r = panel.set_index(["date", "stock_id"]).r
    out = {}
    for _, row in log.iterrows():
        f = pd.read_csv(ROOT / row.file, dtype=str)
        y = f.set_index("id")[row.date].astype(int)
        rr = r.reindex([(row.date, i) for i in y.index]).to_numpy()
        out[row.date] = ((2 * y.to_numpy() - 1) * rr).mean() if np.isfinite(rr).all() else np.nan
    return pd.DataFrame({"uploaded": pd.Series(out), "upload_confirmed": log.set_index("date").confirmed})


def write_md(table, totals, n):
    fmt = table.copy()
    for c in RULES + (["uploaded"] if "uploaded" in fmt else []):
        fmt[c] = fmt[c].map(lambda v: "待結算" if pd.isna(v) else f"{v:+.6f}")
    head = "| " + " | ".join(["date", *fmt.columns]) + " |\n|" + "---|" * (len(fmt.columns) + 1) + "\n"
    body = "".join("| " + " | ".join([d, *map(str, r)]) + " |\n" for d, r in fmt.iterrows())
    tot = " · ".join(f"{k} {v:+.6f}" for k, v in totals.items())
    (OUT / "ledger.md").write_text(
        "# 影子帳本（retail α RF 同一組分數，四種決策規則）\n\n"
        "每日五種子平均 α 來自訓練至 t−1 的 retail α RF。rf：α>0；rf_0005：α>0.0005；gate_shrink：空頭警示日 α>0.0005，"
        "否則 α>0，每日至少三檔；gate_dual：另在多頭警示日改 α>−0.0005（事前登記，CV 已 Drop，只作紀錄）。"
        "警示用預測日前一個已完成交易日的加權指數。分數為官方口徑當日 50 檔平均；待結算表示 data_new 尚無實際開收盤。"
        "uploaded 欄依 uploads.csv 計分，confirmed=no 表示尚未對照平台 Submission Status。\n\n"
        f"{head}{body}\n已結算 {n} 日累計：{tot}\n\n本表只作紀錄，不作選模依據。[事前登記](../../members/jianxuan/shadow/PREREG.md)\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=lambda s: (ROOT / s).resolve(), nargs="*", default=[])
    main(p.parse_args().scores)
