"""Daily-retrain backtest on single sessions (default 2026-11-16..18): which feature set would have scored higher?

    uv run python -m members.jianxuan.stage8.backtest_days --dates 2026-11-16 2026-11-17 2026-11-18   # ~50 min

For each date d and variant: train on every session strictly before d (original + data_new, all 100 stocks,
daily_retrain setup: alpha target, institutional t-1), average seeds 42/64/128/256/512, predict the 50
target stocks on d, score with d's real prices under natural (score > 0) and top_half. Features for d use only
sessions <= d-1 (checked for each group earlier). Variants: daily (alpha + inst t-1), retail (+8-A, deployed
from 11/19), retail_sbl, retail_wyckoff, retail_sbl_wyckoff. 3 sessions x 50 stocks is a very small sample.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.daily.daily_retrain import CONFIG as DAILY, features_t1
from members.jianxuan.final.cv import join_features
from members.jianxuan.final.model import intraday_returns, top_half_by_day
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from members.jianxuan.stage8.s8_b_twse_groups import GROUPS, twse_features
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS

DATA, UPDATE, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new", PROJECT_ROOT / "data_finmind"
SBL = GROUPS["sbl"]
RETAIL = replace(DAILY, extra=DAILY.extra + MARGIN + DAYTRADE)
VARIANTS = {"daily": DAILY, "retail": RETAIL,
            "retail_sbl": replace(RETAIL, extra=RETAIL.extra + SBL),
            "retail_wyckoff": replace(RETAIL, extra=RETAIL.extra + WYCKOFF),
            "retail_sbl_wyckoff": replace(RETAIL, extra=RETAIL.extra + SBL + WYCKOFF)}


def main(dates: list[str], output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    market, global_data, target_ids = load_inputs(DATA, UPDATE)
    features = (features_t1(market, global_data)
                .merge(retail_features(market, FINMIND), on=KEYS, how="left", validate="one_to_one")
                .merge(twse_features(market, FINMIND)[KEYS + list(SBL)], on=KEYS, how="left", validate="one_to_one")
                .merge(wyckoff_features(market), on=KEYS, how="left", validate="one_to_one"))
    prices = KEYS + ["etl:adj_open", "etl:adj_close"]
    out, start = [], time.perf_counter()
    for date in pd.to_datetime(dates):
        day = market.loc[(market["date"] == date) & market["stock_id"].isin(target_ids)]
        if len(day) != len(target_ids):
            raise ValueError(f"{date.date()}: {len(day)} target rows with prices")
        rows = join_features(day, features, prices)
        r = intraday_returns(rows)
        train = join_features(market.loc[market["date"] < date], features, prices)
        for name, config in VARIANTS.items():
            score = np.mean([fit_scores(train, rows, seed, config)(rows) for seed in E1_SEEDS], axis=0)
            natural, top = (score > 0).astype(int), top_half_by_day(rows["date"], score)
            out.append({"date": str(date.date()), "variant": name, "train_end": str(train["date"].max().date()),
                        "natural": float(((2 * natural - 1) * r).mean()), "natural_ones": int(natural.sum()),
                        "top_half": float(((2 * top - 1) * r).mean()), "all_0": float(-r.mean())})
            print(f"{date.date()} {name:20s} natural {out[-1]['natural']:+.6f} ({natural.sum()} ones)  "
                  f"top_half {out[-1]['top_half']:+.6f}  ({time.perf_counter() - start:.0f}s)", flush=True)
    table = pd.DataFrame(out)
    output.mkdir(parents=True)
    table.to_csv(output / "daily_scores.csv", index=False)
    pivot = table.pivot_table(index="variant", columns="date", values=["natural", "top_half"])
    pivot[("natural", "mean")] = pivot["natural"].mean(axis=1)
    pivot[("top_half", "mean")] = pivot["top_half"].mean(axis=1)
    pivot = pivot.sort_index(axis=1).loc[list(VARIANTS)]
    pivot.to_csv(output / "pivot.csv")
    with pd.option_context("display.width", 250, "display.float_format", "{:+.6f}".format):
        print(pivot.to_string())
        print("all-0:", table.groupby("date")["all_0"].first().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dates", nargs="+", default=["2026-11-16", "2026-11-17", "2026-11-18"])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage8_backtest_1116_1118_v1")
    args = parser.parse_args()
    main(args.dates, args.output)
