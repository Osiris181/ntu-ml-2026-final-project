"""Stage 8-A: margin trading (融資融券) and day trading (當沖) features on the deployed alpha model.

    uv run python -m members.jianxuan.stage8.fetch_finmind       # once, -> data_finmind/
    uv run python -m members.jianxuan.stage8.s8_a_retail_flows   # about 20 min -> results/jianxuan_stage8_a_v1/

Base = the deployed daily model's inputs: alpha__top_half with institutional fields at t-1
(daily/daily_retrain.features_t1). NOT protocol-compliant for the same reason as that model.
Hypothesis: retail positioning (margin balance changes, short/margin ratio, day-trading share) is
stock-level information the model does not yet have, so it can sharpen the within-day ranking.
Timing: TWSE publishes session t-1's margin and day-trading statistics in the evening of t-1, so every
field uses session t-1 (per stock, by trading-session index). Publication time is not independently verified.
Fields (shares = lots x 1000; volume/amount from the supplied market file of the same session):
  margin  : margin_change_ratio   (margin balance today - yesterday) x 1000 / volume
            margin_change_5d      margin balance t-1 / balance t-6 - 1
            margin_utilization    margin balance / margin limit
            short_margin_ratio    short balance / margin balance (券資比)
            short_change_ratio    (short balance today - yesterday) x 1000 / volume
            rank_margin_change_ratio   same-date percentile among all stocks
  daytrade: daytrade_ratio        day-trade volume / volume
            daytrade_ratio_rel20  daytrade_ratio / its mean over sessions t-20..t-1
            daytrade_imbalance    (day-trade buy - sell amount) / amount
            rank_daytrade_ratio   same-date percentile among all stocks
Variants (each = base + one group): margin, daytrade, both. Judged with the fixed stage-1 rule
(higher mean, >= 10/15 paired wins, no year down > 0.00005) against the base run in this same script,
under top_half and under the natural rule (score > 0, used by the daily model).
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

from members.jianxuan.daily.daily_retrain import CONFIG, features_t1
from members.jianxuan.final.model import RF_PARAMS, intraday_returns
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from shared.data_loader import KEYS, load_global, load_market, load_metadata

VOLUME, AMOUNT = "price:成交股數", "price:成交金額"
MARGIN = ("margin_change_ratio", "margin_change_5d", "margin_utilization", "short_margin_ratio",
          "short_change_ratio", "rank_margin_change_ratio")
DAYTRADE = ("daytrade_ratio", "daytrade_ratio_rel20", "daytrade_imbalance", "rank_daytrade_ratio")
GROUPS = {"margin": MARGIN, "daytrade": DAYTRADE, "both": MARGIN + DAYTRADE}


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b != 0)).replace([np.inf, -np.inf], np.nan)


def retail_features(market: pd.DataFrame, finmind_dir: Path) -> pd.DataFrame:
    """KEYS + MARGIN + DAYTRADE for every market row; date t uses session t-1 of the same stock."""
    margin = pd.read_csv(finmind_dir / "margin.csv", dtype={"stock_id": str}, parse_dates=["date"])
    day = pd.read_csv(finmind_dir / "daytrade.csv", dtype={"stock_id": str}, parse_dates=["date"])
    m = market[KEYS + [VOLUME, AMOUNT]].sort_values(["stock_id", "date"]).reset_index(drop=True)
    m = m.merge(margin, on=KEYS, how="left", validate="one_to_one")
    m = m.merge(day[KEYS + ["Volume", "BuyAmount", "SellAmount"]], on=KEYS, how="left", validate="one_to_one")
    bal, short = m["MarginPurchaseTodayBalance"], m["ShortSaleTodayBalance"]
    by = m.groupby("stock_id", sort=False)
    s = pd.DataFrame(index=m.index)                                  # same-session values, shifted below
    s["margin_change_ratio"] = _ratio((bal - m["MarginPurchaseYesterdayBalance"]) * 1000, m[VOLUME])
    s["margin_change_5d"] = _ratio(bal, by["MarginPurchaseTodayBalance"].shift(5)) - 1
    s["margin_utilization"] = _ratio(bal, m["MarginPurchaseLimit"])
    s["short_margin_ratio"] = _ratio(short, bal)
    s["short_change_ratio"] = _ratio((short - m["ShortSaleYesterdayBalance"]) * 1000, m[VOLUME])
    s["daytrade_ratio"] = _ratio(m["Volume"], m[VOLUME])
    mean20 = s["daytrade_ratio"].groupby(m["stock_id"], sort=False).transform(lambda x: x.rolling(20, min_periods=20).mean())
    s["daytrade_ratio_rel20"] = _ratio(s["daytrade_ratio"], mean20)
    s["daytrade_imbalance"] = _ratio(m["BuyAmount"] - m["SellAmount"], m[AMOUNT])
    out = m[KEYS].copy()
    lagged = s.groupby(m["stock_id"], sort=False).shift(1)            # session t-1 -> row t
    out[lagged.columns] = lagged.replace([np.inf, -np.inf], np.nan)
    out["rank_margin_change_ratio"] = out.groupby("date")["margin_change_ratio"].rank(pct=True)
    out["rank_daytrade_ratio"] = out.groupby("date")["daytrade_ratio"].rank(pct=True)
    return out[KEYS + list(MARGIN + DAYTRADE)]


def natural_metrics(predictions: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Official score per (config, fold, seed) with the natural rule: 1 if score > 0."""
    r = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    p = predictions.merge(r, on=KEYS, how="left", validate="many_to_one")
    if p["r"].isna().any():
        raise ValueError("Missing realized returns")
    p["c"] = np.where(p["score"] > 0, 1, -1) * p["r"]
    p["one"] = (p["score"] > 0).astype(float)
    g = p.groupby(["config_id", "fold", "seed"])
    return pd.DataFrame({"official_score": g["c"].mean(), "pred1_ratio": g["one"].mean()}).reset_index()


def main(data_dir: Path, finmind_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    retail = retail_features(market, finmind_dir)
    features = features_t1(market, load_global(data_dir)).merge(retail, on=KEYS, how="left", validate="one_to_one")
    features = features.sort_values(["date", "stock_id"]).reset_index(drop=True)
    missing = features.loc[features["date"] >= "2020-02-01", list(MARGIN + DAYTRADE)].isna().mean()
    print("missing share from 2020-02:\n" + missing.round(4).to_string(), flush=True)

    def variant(fields: tuple[str, ...]):
        config = replace(CONFIG, extra=CONFIG.extra + fields)
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    variants = {"base": variant(())} | {g: variant(f) for g, f in GROUPS.items()}
    metrics, predictions, base_line = run_cv(market, features, target_ids, variants)
    natural = natural_metrics(predictions, market)

    rows, info = [], {}
    for rule, table_metrics, suffix in (("top_half", metrics, "__top_half"), ("natural", natural, "__top_half")):
        base = table_metrics.loc[table_metrics["config_id"] == f"base{suffix}"]
        rows.append((f"[{rule}] alpha + inst t-1 (deployed inputs)", base, "base"))
        for g in GROUPS:
            m = table_metrics.loc[table_metrics["config_id"] == f"{g}{suffix}"]
            decision, info[f"{rule}/{g}"] = decide(m, base)
            rows.append((f"[{rule}] + {g}", m, decision))
    table = standard_table(rows, base_line)

    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics_top_half.csv", index=False)
    natural.to_csv(output / "fold_metrics_natural.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"protocol_compliant": False, "lag": "t-1 for margin/day-trade and institutional fields",
         "groups": {k: list(v) for k, v in GROUPS.items()}, "rf_params": RF_PARAMS,
         "missing_share_from_2020_02": missing.to_dict(), "paired_vs_base": info}, indent=2, default=float) + "\n")
    print_table(table)
    print("\npaired vs base:", json.dumps(info, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--finmind-dir", type=Path, default=PROJECT_ROOT / "data_finmind")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage8_a_v1")
    args = parser.parse_args()
    main(args.data_dir, args.finmind_dir, args.output)
