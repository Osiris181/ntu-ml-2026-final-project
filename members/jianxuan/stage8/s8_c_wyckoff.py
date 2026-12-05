"""Stage 8-C: Wyckoff multi-session candle context (ONE group of 8 fields).

    uv run python -m members.jianxuan.stage8.s8_c_wyckoff --against frozen     # ~13 min -> results/jianxuan_stage8_c_frozen_v1/
    uv run python -m members.jianxuan.stage8.s8_c_wyckoff --against daily      # ~15 min -> results/jianxuan_stage8_c_daily_v1/

Hypothesis: the single-session VSA fields of alpha lack context; Wyckoff's laws (effort vs result,
spring/upthrust around a 20-session range, no supply, cause and effect) summarised over 3-20 sessions add it.
All values for date t use sessions t-1 and earlier of the same stock (computed per session s, then shifted 1).
Per session s (o,h,l,c adjusted; vol = shares; rv = vol / mean vol of s-19..s, = F0 relative_volume_20d at s+1):
  effort_result_ratio_3d   (rv[s]+rv[s-1]+rv[s-2]) / (|c[s]/o[s-2]-1| + 0.005)
  price_deceleration       (signed_body[s]-signed_body[s-1]) / (|rv[s]-rv[s-1]| + 0.1), signed_body=(c-o)/(h-l)
  wyckoff_spring           1[l[s] < L20] * (c[s]-L20)/ATR[s] * rv[s] if c[s] > L20, L20 = min l[s-20..s-1]
  wyckoff_upthrust         -1[h[s] > H20 and c[s] < H20] * (H20-c[s])/ATR[s] * rv[s], H20 = max h[s-20..s-1]
  no_supply_3d             1 if c[s]<c[s-1]<c[s-2] and vol[s]<vol[s-1]<vol[s-2]
  clv_3d                   0.5 clv[s] + 0.3 clv[s-1] + 0.2 clv[s-2], clv = ((c-l)-(h-c))/(h-l)
  coiling_compression      (mean TR s-4..s / mean TR s-19..s) * (mean vol s-4..s / mean vol s-19..s)
  rank_clv_3d              same-date percentile of clv_3d among all stocks
--against frozen: added to both frozen configs (institutional t-2), compared with their stored CV (stage 3 format).
--against daily : added to the deployed daily inputs (alpha + institutional t-1 + 8-A), natural and top_half rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from shared.data_loader import KEYS

OPEN, HIGH, LOW, CLOSE, VOLUME, ATR = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close", "price:成交股數", "ATR"
WYCKOFF = ("effort_result_ratio_3d", "price_deceleration", "wyckoff_spring", "wyckoff_upthrust",
           "no_supply_3d", "clv_3d", "coiling_compression", "rank_clv_3d")


def wyckoff_features(market: pd.DataFrame, *_) -> pd.DataFrame:
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    g = lambda x: x.groupby(m["stock_id"], sort=False)
    roll = lambda x, n, how: g(x).transform(lambda v: getattr(v.rolling(n, min_periods=n), how)())
    o, h, l, c, v = (m[col].astype(float) for col in (OPEN, HIGH, LOW, CLOSE, VOLUME))
    atr = m[ATR].astype(float).where(m[ATR] > 0)
    rng = (h - l).where(h > l)
    rv = v / roll(v, 20, "mean").where(lambda x: x > 0)
    sbody, clv = (c - o) / rng, ((c - l) - (h - c)) / rng
    lag = lambda x, k: g(x).shift(k)

    s = pd.DataFrame(index=m.index)
    s["effort_result_ratio_3d"] = (rv + lag(rv, 1) + lag(rv, 2)) / ((c / lag(o, 2) - 1).abs() + 0.005)
    s["price_deceleration"] = (sbody - lag(sbody, 1)) / ((rv - lag(rv, 1)).abs() + 0.1)
    low20, high20 = lag(roll(l, 20, "min"), 1), lag(roll(h, 20, "max"), 1)
    s["wyckoff_spring"] = np.where((l < low20) & (c > low20), (c - low20) / atr * rv, 0.0)
    s["wyckoff_upthrust"] = np.where((h > high20) & (c < high20), -(high20 - c) / atr * rv, 0.0)
    s.loc[low20.isna() | atr.isna() | rv.isna(), ["wyckoff_spring", "wyckoff_upthrust"]] = np.nan
    s["no_supply_3d"] = ((c < lag(c, 1)) & (lag(c, 1) < lag(c, 2)) & (v < lag(v, 1)) & (lag(v, 1) < lag(v, 2))).astype(float)
    s.loc[lag(c, 2).isna(), "no_supply_3d"] = np.nan
    s["clv_3d"] = 0.5 * clv + 0.3 * lag(clv, 1) + 0.2 * lag(clv, 2)
    tr = pd.concat([h, lag(c, 1)], axis=1).max(axis=1) - pd.concat([l, lag(c, 1)], axis=1).min(axis=1)
    tr = tr.where(lag(c, 1).notna())
    s["coiling_compression"] = (roll(tr, 5, "mean") / roll(tr, 20, "mean")) * (roll(v, 5, "mean") / roll(v, 20, "mean"))

    out = m[KEYS].copy()
    lagged = g(s).shift(1)                                              # session t-1 -> row t
    out[lagged.columns] = lagged.replace([np.inf, -np.inf], np.nan)
    out["rank_clv_3d"] = out.groupby("date")["clv_3d"].rank(pct=True)
    return out[KEYS + list(WYCKOFF)]


def against_daily(data_dir: Path, finmind_dir: Path, output: Path) -> None:
    from members.jianxuan.daily.daily_retrain import CONFIG as DAILY, features_t1
    from members.jianxuan.final.model import RF_PARAMS
    from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
    from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
    from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, natural_metrics, retail_features
    from shared.data_loader import load_global, load_market, load_metadata

    if output.exists():
        raise FileExistsError(output)
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features = (features_t1(market, load_global(data_dir))
                .merge(retail_features(market, finmind_dir), on=KEYS, how="left", validate="one_to_one")
                .merge(wyckoff_features(market), on=KEYS, how="left", validate="one_to_one")
                .sort_values(["date", "stock_id"]).reset_index(drop=True))
    base_cfg = replace(DAILY, extra=DAILY.extra + MARGIN + DAYTRADE)

    def variant(fields):
        config = replace(base_cfg, extra=base_cfg.extra + fields)
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    metrics, predictions, base_line = run_cv(market, features, target_ids, {"base": variant(()), "wyckoff": variant(WYCKOFF)})
    natural = natural_metrics(predictions, market)
    rows, info = [], {}
    for rule, tm in (("natural", natural), ("top_half", metrics)):
        b = tm.loc[tm["config_id"] == "base__top_half"]
        w = tm.loc[tm["config_id"] == "wyckoff__top_half"]
        decision, info[rule] = decide(w, b)
        rows += [(f"[{rule}] deployed daily inputs (8-A)", b, "base"), (f"[{rule}] + Wyckoff", w, decision)]
    table = standard_table(rows, base_line)
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics_top_half.csv", index=False)
    natural.to_csv(output / "fold_metrics_natural.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    missing = features.loc[features["date"] >= "2020-03-01", list(WYCKOFF)].isna().mean().to_dict()
    (output / "summary.json").write_text(json.dumps({"fields": WYCKOFF, "rf_params": RF_PARAMS, "missing_share": missing,
                                                     "paired_vs_base": info}, indent=2, default=float) + "\n")
    print_table(table)
    print("\npaired vs base:", json.dumps(info, indent=1), "\nmissing:", json.dumps(missing, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--against", choices=["frozen", "daily"], required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--finmind-dir", type=Path, default=PROJECT_ROOT / "data_finmind")
    args = parser.parse_args()
    if args.against == "frozen":
        from members.jianxuan.stage3.added_fields import run_added_fields
        run_added_fields(args.data_dir, PROJECT_ROOT / "results/jianxuan_stage8_c_frozen_v1", "wyckoff", "Wyckoff",
                         WYCKOFF, wyckoff_features)
    else:
        against_daily(args.data_dir, args.finmind_dir, PROJECT_ROOT / "results/jianxuan_stage8_c_daily_v1")
