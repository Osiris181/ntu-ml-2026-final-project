"""Stage 8-B: four more TWSE data groups (via FinMind history), one group at a time, on the deployed daily model.

    uv run python -m members.jianxuan.stage8.fetch_finmind      # sbl.csv, per.csv, dividend.csv (+ 8-A files)
    uv run python -m members.jianxuan.stage8.s8_b_twse_groups   # about 40 min -> results/jianxuan_stage8_b_v1/

Base = deployed daily inputs: alpha__top_half + institutional t-1 + Stage 8-A margin/day-trade (MARGIN + DAYTRADE).
NOT protocol-compliant, like that model. Each variant adds ONE group; judged with the fixed stage-1 rule against
the base run in this same script, under the natural rule (score > 0, used daily) and under top_half.
TWSE OpenAPI equivalents (current day only, no history): TWT96U / MI_MARGN, BWIBBU_ALL, TWTBAU1, TWT48U_ALL.

  sbl        (session t-1; TaiwanDailyShortSaleBalances, shares)
             sbl_short_sell_ratio       SBL short sales / volume
             sbl_balance_change_ratio   (SBL balance today - yesterday) / volume
             sbl_days_to_cover          SBL balance / mean volume of the 20 sessions ending at t-1
             rank_sbl_short_sell_ratio  same-date percentile among all stocks
  valuation  (session t-1; TaiwanStockPER) earnings_yield = 1/PER (PER 0 = loss -> missing), book_to_price = 1/PBR,
             dividend_yield / 100
  no_sab     (date t; TaiwanStockDayTrading.BuyAfterSale) 1 if 暫停先賣後買 on t. TWSE announces it in advance
             (TWTBAU1 預告表); that the FinMind mark for t equals the announcement is assumed, not verified.
  ex_div     (date t; TaiwanStockDividendResult) ex_dividend_day = 1 on an ex-rights/ex-dividend date
             (announced weeks in advance), ex_drop_pct = (before - after reference price) / before on that date, else 0.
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

from members.jianxuan.daily.daily_retrain import CONFIG as DAILY, features_t1
from members.jianxuan.final.model import RF_PARAMS
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, _ratio, natural_metrics, retail_features
from shared.data_loader import KEYS, load_global, load_market, load_metadata

VOLUME = "price:成交股數"
GROUPS = {
    "sbl": ("sbl_short_sell_ratio", "sbl_balance_change_ratio", "sbl_days_to_cover", "rank_sbl_short_sell_ratio"),
    "valuation": ("earnings_yield", "book_to_price", "dividend_yield"),
    "no_sab": ("no_sell_after_buy_flag",),
    "ex_div": ("ex_dividend_day", "ex_drop_pct"),
}
BASE = replace(DAILY, extra=DAILY.extra + MARGIN + DAYTRADE)


def twse_features(market: pd.DataFrame, finmind_dir: Path) -> pd.DataFrame:
    read = lambda name: pd.read_csv(finmind_dir / f"{name}.csv", dtype={"stock_id": str}, parse_dates=["date"])
    m = market[KEYS + [VOLUME]].sort_values(["stock_id", "date"]).reset_index(drop=True)
    sbl, per, day, div = read("sbl"), read("per"), read("daytrade"), read("dividend")
    m = m.merge(sbl[KEYS + ["SBLShortSalesShortSales", "SBLShortSalesPreviousDayBalance", "SBLShortSalesCurrentDayBalance"]],
                on=KEYS, how="left", validate="one_to_one")
    m = m.merge(per[KEYS + ["PER", "PBR", "dividend_yield"]], on=KEYS, how="left", validate="one_to_one")
    by_stock = lambda s: s.groupby(m["stock_id"], sort=False)

    s = pd.DataFrame(index=m.index)                                   # session values, shifted to t below
    s["sbl_short_sell_ratio"] = _ratio(m["SBLShortSalesShortSales"], m[VOLUME])
    s["sbl_balance_change_ratio"] = _ratio(m["SBLShortSalesCurrentDayBalance"] - m["SBLShortSalesPreviousDayBalance"], m[VOLUME])
    vol20 = by_stock(m[VOLUME]).transform(lambda x: x.rolling(20, min_periods=20).mean())
    s["sbl_days_to_cover"] = _ratio(m["SBLShortSalesCurrentDayBalance"], vol20)
    s["earnings_yield"] = _ratio(pd.Series(1.0, index=m.index), m["PER"])
    s["book_to_price"] = _ratio(pd.Series(1.0, index=m.index), m["PBR"])
    s["dividend_yield"] = m["dividend_yield"] / 100
    out = m[KEYS].copy()
    lagged = by_stock(s).shift(1)
    out[lagged.columns] = lagged.replace([np.inf, -np.inf], np.nan)
    out["rank_sbl_short_sell_ratio"] = out.groupby("date")["sbl_short_sell_ratio"].rank(pct=True)

    flag = day.loc[day["BuyAfterSale"].notna(), KEYS].assign(no_sell_after_buy_flag=1.0)       # date t, pre-announced
    out = out.merge(flag, on=KEYS, how="left", validate="one_to_one")
    out["no_sell_after_buy_flag"] = out["no_sell_after_buy_flag"].fillna(0.0)
    ex = div.assign(ex_dividend_day=1.0, ex_drop_pct=(div["before_price"] - div["after_price"]) / div["before_price"])
    ex = ex.groupby(KEYS, as_index=False)[["ex_dividend_day", "ex_drop_pct"]].max()
    out = out.merge(ex, on=KEYS, how="left", validate="one_to_one")
    out[["ex_dividend_day", "ex_drop_pct"]] = out[["ex_dividend_day", "ex_drop_pct"]].fillna(0.0)
    return out[KEYS + [f for g in GROUPS.values() for f in g]]


def main(data_dir: Path, finmind_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features = (features_t1(market, load_global(data_dir))
                .merge(retail_features(market, finmind_dir), on=KEYS, how="left", validate="one_to_one")
                .merge(twse_features(market, finmind_dir), on=KEYS, how="left", validate="one_to_one")
                .sort_values(["date", "stock_id"]).reset_index(drop=True))
    new = [f for g in GROUPS.values() for f in g]
    recent = features.loc[features["date"] >= "2020-02-01"]
    diag = {"missing_share": recent[new].isna().mean().to_dict(),
            "flag_rate": {f: float(recent[f].mean()) for f in ("no_sell_after_buy_flag", "ex_dividend_day")}}
    print(json.dumps(diag, indent=1), flush=True)

    def variant(fields: tuple[str, ...]):
        config = replace(BASE, extra=BASE.extra + fields)
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    variants = {"base": variant(())} | {g: variant(f) for g, f in GROUPS.items()}
    metrics, predictions, base_line = run_cv(market, features, target_ids, variants)
    natural = natural_metrics(predictions, market)

    rows, info = [], {}
    for rule, table_metrics in (("natural", natural), ("top_half", metrics)):
        base = table_metrics.loc[table_metrics["config_id"] == "base__top_half"]
        rows.append((f"[{rule}] deployed daily inputs (8-A)", base, "base"))
        for g in GROUPS:
            m = table_metrics.loc[table_metrics["config_id"] == f"{g}__top_half"]
            decision, info[f"{rule}/{g}"] = decide(m, base)
            rows.append((f"[{rule}] + {g}", m, decision))
    table = standard_table(rows, base_line)

    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics_top_half.csv", index=False)
    natural.to_csv(output / "fold_metrics_natural.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"protocol_compliant": False, "groups": {k: list(v) for k, v in GROUPS.items()}, "rf_params": RF_PARAMS,
         **diag, "paired_vs_base": info}, indent=2, default=float) + "\n")
    print_table(table)
    print("\npaired vs base:", json.dumps(info, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--finmind-dir", type=Path, default=PROJECT_ROOT / "data_finmind")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage8_b_v1")
    args = parser.parse_args()
    main(args.data_dir, args.finmind_dir, args.output)
