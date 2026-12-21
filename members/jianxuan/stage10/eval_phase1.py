"""Stage 10 evaluation: CV (selection, Keep/Drop vs the RF reference) and Phase 1 (report) for every saved spec
and for pre-defined equal-weight rank blends. Also writes the Phase 1 submission of one chosen variant.

    uv run python -m members.jianxuan.stage10.eval_phase1
    uv run python -m members.jianxuan.stage10.eval_phase1 --write rf+lgbm_rank   # writes submissions/<name>.csv

Rules: top_half (25 of 50 per date) for every model; natural (score > 0) only for regressors (rankers have no zero).
Score per (fold, seed) for CV; a model's seed-ensemble = mean of the 5 seed scores (rank-averaged for blends).
Blend members are ranked within each date and averaged with equal weights (not tuned).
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

from members.jianxuan.final.model import intraday_returns, top_half_by_day
from members.jianxuan.stage1.common import MAX_YEAR_DROP, MIN_PAIRED_WINS
from members.jianxuan.stage7.live_period import load_inputs
from shared.data_loader import KEYS, load_metadata
from shared.submission import write_submission

DATA, UPDATE = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new"
OUTPUT = PROJECT_ROOT / "results/jianxuan_stage10_v1"
TEMPLATE = PROJECT_ROOT / "sample_submission.csv"
RANKERS = {"xgb_rank", "lgbm_rank", "cat_rank"}
GBDT_REG = ["xgb_d4", "xgb_d6", "lgbm_a", "lgbm_b", "lgbm_huber", "cat_a"]
BLENDS = {
    **{f"rf+{g}": ["rf", g] for g in GBDT_REG + sorted(RANKERS)},
    "gbdt_reg_all": GBDT_REG,
    "rankers_all": sorted(RANKERS),
    "rf+gbdt_reg_all": ["rf"] + GBDT_REG,
    "rf+xgb+lgbm+cat": ["rf", "xgb_d4", "lgbm_a", "cat_a"],
    "rf+rankers_all": ["rf"] + sorted(RANKERS),
    "everything": ["rf"] + GBDT_REG + sorted(RANKERS),
}


def load(kind: str, spec: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUT / kind / f"{spec}.csv.gz", dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def day_rank(frame: pd.DataFrame, by: list[str]) -> pd.Series:
    return frame.groupby(by)["score"].rank(pct=True)


def blended(kind: str, members: list[str]) -> pd.DataFrame:
    by = ["fold", "seed", "date"] if kind == "cv" else ["seed", "date"]
    parts = [load(kind, m) for m in members]
    out = parts[0].drop(columns="score")
    out["score"] = np.mean([day_rank(p, by).to_numpy() for p in parts], axis=0)
    return out


def scored(frame: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    return frame.merge(r, on=KEYS, how="left", validate="many_to_one")


def rule_preds(frame: pd.DataFrame, rule: str, by: list[str]) -> np.ndarray:
    if rule == "natural":
        return (frame["score"] > 0).astype(int).to_numpy()
    out = np.zeros(len(frame), dtype=int)
    for _, idx in frame.groupby(by[:-1] if len(by) > 1 else by).groups.items():
        sub = frame.loc[idx]
        out[frame.index.get_indexer(idx)] = top_half_by_day(sub["date"], sub["score"])
    return out


def cv_table(frame: pd.DataFrame, rule: str) -> pd.Series:
    frame = frame.sort_values(["fold", "seed", "date", "stock_id"]).reset_index(drop=True)
    pred = rule_preds(frame, rule, ["fold", "seed", "date"])
    contrib = (2 * pred - 1) * frame["r"].to_numpy()
    return pd.Series(contrib).groupby([frame["fold"], frame["seed"]]).mean()


def phase1_scores(frame: pd.DataFrame, rule: str) -> dict:
    frame = frame.sort_values(["seed", "date", "stock_id"]).reset_index(drop=True)
    pred = rule_preds(frame, rule, ["seed", "date"])
    per_seed = pd.Series((2 * pred - 1) * frame["r"].to_numpy()).groupby(frame["seed"]).mean()
    ens = frame.groupby(KEYS, as_index=False).agg(score=("score", "mean"), r=("r", "first"))
    ens = ens.sort_values(["date", "stock_id"]).reset_index(drop=True)
    ep = top_half_by_day(ens["date"], ens["score"]) if rule == "top_half" else (ens["score"] > 0).astype(int)
    return {"p1_seed42": per_seed[42], "p1_mean": per_seed.mean(), "p1_min": per_seed.min(),
            "p1_ens": float(((2 * np.asarray(ep) - 1) * ens["r"]).mean())}


def main(write: str | None) -> None:
    target_ids, _ = load_metadata(DATA)
    live_market, _, _ = load_inputs(DATA, UPDATE)
    r = live_market.assign(r=intraday_returns(live_market))[KEYS + ["r"]]
    done = sorted(p.name.removesuffix(".csv.gz") for p in (OUTPUT / "phase1").glob("*.csv.gz")
                  if (OUTPUT / "cv" / p.name).exists())
    variants = {s: [s] for s in done}
    variants.update({b: m for b, m in BLENDS.items() if set(m) <= set(done)})

    def frames(name, kind):
        m = variants[name]
        return scored(load(kind, m[0]) if len(m) == 1 else blended(kind, m), r)

    if write:
        f = frames(write, "phase1")
        ens = f.groupby(KEYS, as_index=False)["score"].mean().sort_values(["date", "stock_id"]).reset_index(drop=True)
        out = PROJECT_ROOT / f"submissions/jianxuan_stage10_{write.replace('+', '_')}_phase1.csv"
        if out.exists():
            raise FileExistsError(out)
        write_submission(ens[KEYS].assign(predicted_y=top_half_by_day(ens["date"], ens["score"])), TEMPLATE, out,
                         target_ids)
        print(f"-> {out}")
        return

    ref = {rule: cv_table(frames("rf", "cv"), rule) for rule in ("top_half", "natural")}
    rows = []
    for name, members in variants.items():
        rules = ["top_half"] if (len(members) > 1 or set(members) & RANKERS) else ["top_half", "natural"]
        for rule in rules:
            cv = cv_table(frames(name, "cv"), rule)
            years = cv.groupby(level=0).mean()
            d = cv - ref[rule]
            yd = d.groupby(level=0).mean()
            keep = d.mean() > 0 and (d > 0).sum() >= MIN_PAIRED_WINS and yd.min() >= -MAX_YEAR_DROP
            rows.append({"variant": name, "rule": rule, **{f"cv_{y}": v for y, v in years.items()},
                         "cv_mean": cv.groupby(level=1).mean().mean(), "diff_vs_rf": d.mean(),
                         "wins": int((d > 0).sum()), "worst_year": yd.min(),
                         "decision": "ref" if name == "rf" else ("Keep" if keep else "Drop"),
                         **phase1_scores(frames(name, "phase1"), rule)})
    table = pd.DataFrame(rows).sort_values(["rule", "cv_mean"], ascending=[False, False])
    table.to_csv(OUTPUT / "table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:+.6f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", help="variant name whose 5-seed ensemble (top_half) is written as a submission")
    main(parser.parse_args().write)
