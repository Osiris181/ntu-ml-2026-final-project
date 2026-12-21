"""Stage 3-3: dealer net buying (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage3.s3_3_dealer_flows          # about 13 min -> results/jianxuan_stage3_3_v1/

Hypothesis: the two dealer columns of the supplied data are not in F0. Proprietary dealer trades and,
above all, hedging trades (driven by warrant/derivative positions) may carry stock-level information
that foreign and trust flows do not.
Change: add two fields under the locked t-2 institutional lag:
  dealer_self_net_buy_ratio  = dealer (proprietary) net-buy shares[t-2] / volume[t-2]
  dealer_hedge_net_buy_ratio = dealer (hedging)     net-buy shares[t-2] / volume[t-2]
Everything else equals the config's previous best.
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

from members.jianxuan.stage3.added_fields import run_added_fields
from shared.data_loader import KEYS

VOLUME = "price:成交股數"
SOURCES = {
    "dealer_self_net_buy_ratio": "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
    "dealer_hedge_net_buy_ratio": "institutional_investors_trading_summary:自營商買賣超股數(避險)",
}
NEW_FIELDS = tuple(SOURCES)
LAG = 2


def dealer_flows(market: pd.DataFrame, *_) -> pd.DataFrame:
    """KEYS + NEW_FIELDS; the value for date t uses session t-2 of the same stock only."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m.groupby("stock_id", sort=False)
    volume = by[VOLUME].shift(LAG)
    out = m[KEYS].copy()
    for name, column in SOURCES.items():
        out[name] = (by[column].shift(LAG) / volume.where(volume > 0)).replace([np.inf, -np.inf], np.nan)
    return out


def rank_ic(market: pd.DataFrame, features: pd.DataFrame) -> dict:
    r = market.assign(r=market["etl:adj_close"] / market["etl:adj_open"] - 1)[KEYS + ["r"]]
    f = features[KEYS + list(NEW_FIELDS)].merge(r, on=KEYS)
    f = f.loc[f["date"] < "2023-01-01"]                       # fold-1 training rows only
    return {"mean_daily_rank_ic_2020_2022": {c: f.groupby("date").apply(
        lambda d: d[c].corr(d["r"], method="spearman"), include_groups=False).mean() for c in NEW_FIELDS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage3_3_v1")
    args = parser.parse_args()
    run_added_fields(args.data_dir, args.output, "dealer", "dealer flows", NEW_FIELDS, dealer_flows, rank_ic)
