"""Stage 9 evaluation of saved CV scores: model specs, decision rules, volatility/tail rules, ensembles, regimes.

    uv run python -m members.jianxuan.stage9.s9_eval     -> results/jianxuan_stage9_cv_v1/{*.csv, summary.json}

Reference = `base` (deployed daily inputs) with the natural rule (score > 0), as submitted daily.
Each row is judged by the fixed stage-1 rule (higher 3-year mean, >= 10/15 paired wins, no year down > 0.00005)
against that reference; top_half-type rows are also compared with base top_half. MANY rows are compared, so a
single Keep at the margin can be selection luck; the paired SE is printed with every row.

Rules (applied per date to one seed's scores on the 50 target stocks):
  natural           1 if score > 0                   top_half / top_k    1 for the k highest scores
  thr_c             1 if score > c                    cap25 / floor25     natural count capped at / raised to 25
  clip_a_b          natural count clipped to [a, b]   blend               count = round((natural count + 25) / 2)
  vn_top_half       top half within each same-date ATR tercile (volatility-neutral ranking)
  vn_natural        natural on the score minus its same-date linear fit on rank_atr, plus the date mean score
  hiatr10_0 / _1    natural, but the 10% highest-ATR stocks of the date forced to 0 / 1
  higap10_0         natural, but the 10% largest |gap_1d| (previous session's open gap) forced to 0
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.daily.daily_retrain import features_t1
from members.jianxuan.stage1.common import YEARS, decide
from members.jianxuan.stage9.common9 import realized, vol_features
from shared.data_loader import KEYS, load_global, load_market

ROOT = PROJECT_ROOT / "results/jianxuan_stage9_cv_v1"
PREDS = ROOT / "preds"
N = 50


def _count_rule(g: pd.DataFrame, n: np.ndarray) -> np.ndarray:
    """1 for the n[date] highest scores of each date; g sorted by date."""
    rank = g.groupby("date")["score"].rank(method="first", ascending=False).to_numpy()
    return (rank <= n).astype(int)


def apply_rule(g: pd.DataFrame, rule: str) -> np.ndarray:
    s = g["score"].to_numpy()
    nat = g.groupby("date")["score"].transform(lambda x: (x > 0).sum()).to_numpy()
    if rule == "natural":
        return (s > 0).astype(int)
    if rule == "top_half":
        return _count_rule(g, np.full(len(g), N // 2))
    if rule.startswith("top_"):
        return _count_rule(g, np.full(len(g), int(rule[4:])))
    if rule.startswith("thr_"):
        return (s > float(rule[4:])).astype(int)
    if rule == "cap25":
        return _count_rule(g, np.minimum(nat, 25))
    if rule == "floor25":
        return _count_rule(g, np.maximum(nat, 25))
    if rule.startswith("clip_"):
        a, b = map(int, rule[5:].split("_"))
        return _count_rule(g, np.clip(nat, a, b))
    if rule == "blend":
        return _count_rule(g, np.round((nat + 25) / 2))
    if rule == "vn_top_half":
        tercile = np.minimum((g["rank_atr"].fillna(0.5).to_numpy() * 3).astype(int), 2)
        key = g["date"].astype(str) + "_" + pd.Series(tercile, index=g.index).astype(str)
        rank = g["score"].groupby(key).rank(method="first", ascending=False)
        return (rank <= g["score"].groupby(key).transform("size") // 2).to_numpy().astype(int)
    if rule == "vn_natural":
        x = g["rank_atr"].fillna(0.5)
        def resid(d):
            xd, sd = x.loc[d.index], d
            beta = np.cov(xd, sd, bias=True)[0, 1] / max(np.var(xd), 1e-12)
            return sd - beta * (xd - xd.mean())
        adj = g.groupby("date")["score"].transform(resid).to_numpy()
        return (adj > 0).astype(int)
    if rule.startswith("hiatr10_") or rule.startswith("higap10_"):
        col = "rank_atr" if rule.startswith("hiatr") else "rank_abs_gap"
        out = (s > 0).astype(int)
        hit = g[col].fillna(0).to_numpy() > 0.9
        out[hit] = int(rule[-1])
        return out
    raise ValueError(rule)


RULES = ["natural", "top_half", "top_10", "top_15", "top_20", "top_30", "top_35", "top_40",
         "thr_-0.0005", "thr_-0.00025", "thr_0.00025", "thr_0.0005", "thr_0.001",
         "cap25", "floor25", "clip_10_40", "clip_15_35", "clip_20_30", "blend",
         "vn_top_half", "vn_natural", "hiatr10_0", "hiatr10_1", "higap10_0"]
ENSEMBLES = {"ens_base_wyckoff": ["base", "wyckoff"], "ens_base_wyckoff_sblwyck": ["base", "wyckoff", "sbl_wyckoff"],
             "ens_base_lgbm_a": ["base", "lgbm_a"], "ens_base_lgbm_b": ["base", "lgbm_b"], "ens_base_cat": ["base", "cat_a"],
             "ens_rf_gbm": ["base", "lgbm_b", "cat_a"], "ens_base_vol": ["base", "vol"],
             "ens_features_all": ["base", "wyckoff", "sbl_wyckoff", "vol", "revenue", "futures"]}


def load_scores(name: str) -> pd.DataFrame:
    return pd.read_csv(PREDS / f"{name}.csv.gz", dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def fold_scores(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = []
    for (fold, seed), g in frame.groupby(["fold", "seed"], sort=True):
        g = g.sort_values(["date", "stock_id"])
        y = apply_rule(g, rule)
        out.append({"fold": fold, "seed": seed, "official_score": float(((2 * y - 1) * g["r"]).mean()),
                    "pred1_ratio": float(y.mean())})
    return pd.DataFrame(out)


def row(name: str, rule: str, m: pd.DataFrame, ref: pd.DataFrame, ref_th: pd.DataFrame) -> dict:
    y = m.groupby("fold")["official_score"].mean()
    decision, info = decide(m, ref)
    d = m.set_index(["fold", "seed"])["official_score"] - ref.set_index(["fold", "seed"])["official_score"]
    seed_diff = d.groupby("seed").mean()                         # 5 seed-level CV differences
    _, info_th = decide(m, ref_th)
    return {"spec": name, "rule": rule, **{y_: y.get(y_, np.nan) for y_ in YEARS}, "mean": y.mean(),
            "pred1_ratio": m["pred1_ratio"].mean(), "diff_vs_ref": info["mean_diff"], "wins": info["wins"],
            "worst_year_diff": info["worst_year_diff"], "decision_vs_natural": decision,
            "diff_vs_base_top_half": info_th["mean_diff"], "wins_vs_base_top_half": info_th["wins"],
            "seed_sd_of_diff": float(seed_diff.std(ddof=1))}


def main() -> None:
    market = load_market(PROJECT_ROOT / "data")
    r = realized(market)
    vol = vol_features(market, features_t1(market, load_global(PROJECT_ROOT / "data")))[KEYS + ["rank_atr", "rank_abs_gap"]]
    names = sorted(p.name.removesuffix(".csv.gz") for p in PREDS.glob("*.csv.gz"))
    frames = {n: load_scores(n) for n in names}
    for e, members in ENSEMBLES.items():
        if all(m in frames for m in members):
            key = KEYS + ["fold", "seed"]
            parts = [frames[m].set_index(key)["score"] for m in members]
            frames[e] = pd.concat(parts, axis=1).mean(axis=1).rename("score").reset_index()
    for n in frames:
        frames[n] = frames[n].merge(r, on=KEYS, validate="many_to_one").merge(vol, on=KEYS, validate="many_to_one")

    base = frames["base"]
    ref, ref_th = fold_scores(base, "natural"), fold_scores(base, "top_half")
    rows = []
    for rule in RULES:                                                      # 9-B/9-C/9-D: rules on base scores
        rows.append(row("base", rule, fold_scores(base, rule), ref, ref_th))
    for n in frames:                                                        # 9-A/F/G/H: specs + ensembles
        if n == "base":
            continue
        for rule in ("natural", "top_half"):
            rows.append(row(n, rule, fold_scores(frames[n], rule), ref, ref_th))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "cv_table.csv", index=False)

    # 9-E regime: daily (natural - top_half) on 5-seed-mean base scores vs. information known before 09:00
    mean = base.groupby(KEYS, as_index=False).agg(score=("score", "mean"), r=("r", "first"))
    mean = mean.sort_values(["date", "stock_id"])
    mean["nat"] = (mean["score"] > 0).astype(int)
    mean["th"] = _count_rule(mean, np.full(len(mean), 25))
    daily = mean.groupby("date").apply(lambda g: pd.Series({
        "diff": float(((2 * g["nat"] - 1) * g["r"]).mean() - ((2 * g["th"] - 1) * g["r"]).mean()),
        "n_natural": g["nat"].sum(), "mean_score": g["score"].mean(), "market_r": g["r"].mean()}))
    g = load_global(PROJECT_ROOT / "data").set_index("date").sort_index()
    lag = pd.DataFrame({"taiex_ret_prev": g["^TWII"].pct_change(), "vix_prev": g["^VIX"],
                        "spx_ret_prev": g["^GSPC"].pct_change()}).shift(1)        # strictly before the date
    daily = daily.join(lag.reindex(daily.index, method="ffill"))
    daily["mkt_r_prev"] = daily["market_r"].shift(1)
    cols = ["n_natural", "mean_score", "taiex_ret_prev", "vix_prev", "spx_ret_prev", "mkt_r_prev"]
    corr = {c: float(daily["diff"].corr(daily[c], method="spearman")) for c in cols}
    corr_mkt = float(daily["diff"].corr(daily["market_r"], method="spearman"))
    by_n = daily.groupby(pd.cut(daily["n_natural"], [0, 20, 25, 30, 35, 50]))["diff"].agg(["mean", "count"])
    daily.to_csv(ROOT / "regime_daily.csv")
    summary = {"reference": "base natural", "regime_spearman_with_diff": corr,
               "regime_same_day_market_return_spearman": corr_mkt,
               "regime_diff_by_natural_count": {str(k): v for k, v in by_n.to_dict("index").items()}}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    shown = table.copy()
    for c in (*YEARS, "mean", "diff_vs_ref", "worst_year_diff", "diff_vs_base_top_half", "seed_sd_of_diff"):
        shown[c] = shown[c].map("{:+.6f}".format)
    shown["pred1_ratio"] = shown["pred1_ratio"].map("{:.2f}".format)
    pd.set_option("display.width", 250)
    print(shown.to_string(index=False))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
