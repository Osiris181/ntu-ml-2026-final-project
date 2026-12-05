"""Stage 9 specs and rules on the Stage 7 v2 / Stage 8 live period: train through 2026-08-31, score 9/1..11/18.

    uv run --with lightgbm --with catboost python -m members.jianxuan.stage9.s9_live --specs base vol ...
    -> results/jianxuan_stage9_live_v1/{scores/<spec>.csv.gz, live_table.csv}

Same split, seeds and total (sum over sessions of the seed-averaged daily score) as Stage 7 v2 / 8. The `base`
spec must reproduce Stage 8's "8 + 融資融券/當沖 [α 法人 t-1]" scores (pipeline check). Reference row = base natural.
This is a report on a short period (52 sessions), not a selection step on its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.stage7.live_period import load_inputs, split
from members.jianxuan.stage9.common9 import SPECS, build_features, fit_predict
from members.jianxuan.stage9.s9_eval import ENSEMBLES, apply_rule
from members.jianxuan.stage9.common9 import vol_features
from members.jianxuan.daily.daily_retrain import features_t1
from members.jianxuan.final.model import intraday_returns
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS

OUT = PROJECT_ROOT / "results/jianxuan_stage9_live_v1"
STAGE8 = PROJECT_ROOT / "results/jianxuan_stage8_live_v1/scores.csv.gz"


def daily_scores(frame: pd.DataFrame, rule: str) -> pd.Series:
    out = []
    for seed, g in frame.groupby("seed"):
        g = g.sort_values(["date", "stock_id"])
        y = apply_rule(g, rule)
        out.append(g[["date"]].assign(c=(2 * y - 1) * g["r"].to_numpy(), seed=seed, y=y))
    d = pd.concat(out)
    return d.groupby(["seed", "date"])["c"].mean().groupby("date").mean(), d["y"].mean()


def main(names: list[str], rules: list[str]) -> None:
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    market, global_data, target_ids = load_inputs(PROJECT_ROOT / "data", PROJECT_ROOT / "data_new")
    todo = [n for n in names if not (OUT / "scores" / f"{n}.csv.gz").exists()]
    if todo:
        features = build_features(market, global_data, {g for n in todo for g in SPECS[n].groups})
        train, test = split(market, features, target_ids)
        print(f"test {test['date'].nunique()} sessions {test['date'].min().date()}..{test['date'].max().date()}", flush=True)
        for n in todo:
            s = [test[KEYS].assign(seed=seed, score=fit_predict(SPECS[n], train, test, seed)) for seed in E1_SEEDS]
            pd.concat(s).to_csv(OUT / "scores" / f"{n}.csv.gz", index=False)
            print(f"done {n}", flush=True)
    r = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    vol = vol_features(market, features_t1(market, global_data))[KEYS + ["rank_atr", "rank_abs_gap"]]
    frames = {p.name.removesuffix(".csv.gz"): pd.read_csv(p, dtype={"stock_id": str}, parse_dates=["date"])
              for p in sorted((OUT / "scores").glob("*.csv.gz"))}
    if "base" in frames:
        ref = pd.read_csv(STAGE8, dtype={"stock_id": str}, parse_dates=["date"])
        ref = ref.loc[ref["name"] == "8 + 融資融券/當沖 [α 法人 t-1]"]
        j = frames["base"].merge(ref, on=KEYS + ["seed"], suffixes=("", "_8"))
        print(f"pipeline check vs Stage 8 live: {len(j)} rows, max |diff| {(j['score'] - j['score_8']).abs().max():.2e}")
    for e, members in ENSEMBLES.items():
        if all(m in frames for m in members):
            key = KEYS + ["seed"]
            frames[e] = pd.concat([frames[m].set_index(key)["score"] for m in members], axis=1).mean(axis=1) \
                .rename("score").reset_index()
    for n in frames:
        frames[n] = frames[n].merge(r, on=KEYS, validate="many_to_one").merge(vol, on=KEYS, validate="many_to_one")
    ref_daily, _ = daily_scores(frames["base"], "natural")
    rows = []
    for n, f in frames.items():
        for rule in (rules if n == "base" else ["natural", "top_half"]):
            d, ratio = daily_scores(f, rule)
            diff = d - ref_daily
            rows.append({"spec": n, "rule": rule, "total": d.sum(), "sessions": len(d), "pred1_ratio": ratio,
                         "diff_vs_base_natural": diff.sum(), "se_of_diff": diff.std(ddof=1) * np.sqrt(len(d)),
                         "total_wo_1116": d.drop(pd.Timestamp("2026-11-16"), errors="ignore").sum()})
    table = pd.DataFrame(rows).sort_values("total", ascending=False)
    table.to_csv(OUT / "live_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 300, "display.float_format", "{:+.4f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    from members.jianxuan.stage9.s9_eval import RULES
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", nargs="+", default=["base"])
    parser.add_argument("--rules", nargs="+", default=RULES)
    args = parser.parse_args()
    main(args.specs, args.rules)
