"""Stage 3-4: foreign futures positioning and KOSPI (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage3.s3_4_futures_kospi         # about 13 min -> results/jianxuan_stage3_4_v1/

Hypothesis: the two global series not in F0 describe market state that changes which stocks do well:
`TX_OI` (foreign investors' TAIEX-futures long minus short open interest, per the course slides)
and `^KS11` (KOSPI, the closest peer market).
Change: add three market-wide fields with the locked global rule (latest nonmissing observation
dated strictly before t, at most five calendar days old):
  kospi_return   latest ^KS11 / preceding observed ^KS11 - 1
  tx_oi          latest TX_OI (contracts)
  tx_oi_change   latest TX_OI - preceding observed TX_OI
They are identical for all stocks on a date, so with `top_half` they can only help through
interactions with stock-level fields. For `alpha__top_half`, which removes the other market-wide
fields on purpose, this is a deliberate test of whether that removal should be relaxed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.stage3.added_fields import run_added_fields
from shared.data_loader import KEYS
from shared.features import GLOBAL_MAX_AGE_DAYS

NEW_FIELDS = ("kospi_return", "tx_oi", "tx_oi_change")


def strict_prior(dates: pd.DataFrame, observations: pd.DataFrame, value: str) -> pd.Series:
    aligned = pd.merge_asof(dates[["date"]], observations[["source_date", value]], left_on="date", right_on="source_date",
                            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(days=GLOBAL_MAX_AGE_DAYS))
    return aligned[value]


def futures_kospi(market: pd.DataFrame, global_data: pd.DataFrame, *_) -> pd.DataFrame:
    """KEYS + NEW_FIELDS; the value for date t uses global rows dated strictly before t."""
    dates = pd.DataFrame({"date": sorted(market["date"].unique())})
    source = global_data.sort_values("date")
    kospi = pd.DataFrame({"source_date": source["date"], "v": pd.to_numeric(source["^KS11"])}).dropna(subset=["v"])
    kospi = kospi.loc[kospi["v"] > 0]
    kospi["kospi_return"] = kospi["v"] / kospi["v"].shift(1) - 1
    oi = pd.DataFrame({"source_date": source["date"], "tx_oi": pd.to_numeric(source["TX_OI"])}).dropna(subset=["tx_oi"])
    oi["tx_oi_change"] = oi["tx_oi"] - oi["tx_oi"].shift(1)
    dates["kospi_return"] = strict_prior(dates, kospi, "kospi_return")
    dates["tx_oi"] = strict_prior(dates, oi, "tx_oi")
    dates["tx_oi_change"] = strict_prior(dates, oi, "tx_oi_change")
    return market[KEYS].merge(dates, on="date", how="left", validate="many_to_one")


def alignment(market: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Label-free timing check, 2020-2022: KOSPI's row-t return should move with TAIEX's row-t return (same day)."""
    from shared.data_loader import load_global
    g = load_global(PROJECT_ROOT / "data").sort_values("date")
    g = g.loc[g["date"] < "2023-01-01"]
    ks, tw = g["^KS11"].pct_change(), g["^TWII"].pct_change()
    return {"corr_kospi_row_t_with_taiex_row_t": float(ks.corr(tw)),
            "corr_kospi_row_t_minus_1_with_taiex_row_t": float(ks.shift(1).corr(tw))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage3_4_v1")
    args = parser.parse_args()
    run_added_fields(args.data_dir, args.output, "futkospi", "TX_OI + KOSPI", NEW_FIELDS, futures_kospi, alignment)
