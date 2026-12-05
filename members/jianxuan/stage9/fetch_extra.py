"""Download the Stage 9 extra free data: FinMind monthly revenue and single-stock futures.

    uv run python -m members.jianxuan.stage9.fetch_extra       # about 10 min -> data_finmind/{revenue,futures}.csv

Datasets (FinMind v4 free tier, no token):
  TaiwanStockMonthRevenue  monthly revenue; `date` = first day of the month after `revenue_month`
                           (NOT the announcement date; companies must announce by the 10th)
  TaiwanFuturesDaily       TAIFEX daily futures; the standard stock-futures code (e.g. CDF = 台積電期貨) is found
                           by name through TaiwanFutOptDailyInfo + TaiwanStockInfo. Only single-month contracts are
                           kept. trading_session = "position" (day session of `date`) or "after_market" (the night
                           session that ENDS at 05:00 on `date`; its `spread` is against the previous day close).
Re-running skips files that already exist.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.stage8.fetch_finmind import fetch
from shared.data_loader import load_metadata

FUTURES_COLUMNS = ["date", "futures_id", "contract_date", "close", "spread", "spread_per", "volume",
                   "settlement_price", "open_interest", "trading_session"]


def futures_codes(stock_ids: list[str]) -> dict[str, str]:
    names = {}
    for row in fetch("TaiwanStockInfo", "", "", ""):
        names.setdefault(row["stock_id"], row["stock_name"].rstrip("*"))
    by_name = {}
    for row in fetch("TaiwanFutOptDailyInfo", "", "", ""):
        code = row["code"]
        if row["type"] == "TaiwanFuturesDaily" and len(code) == 3 and code.endswith("F") and row["name"].endswith("期貨"):
            by_name.setdefault(row["name"].removesuffix("期貨").rstrip("*"), code)
    return {s: by_name[names[s]] for s in stock_ids if names.get(s) in by_name}


def main(data_dir: Path, output: Path, start: str, end: str) -> None:
    _, stock_ids = load_metadata(data_dir)
    path = output / "revenue.csv"
    if not path.exists():
        rows = []
        for i, s in enumerate(stock_ids, 1):
            rows += fetch("TaiwanStockMonthRevenue", s, "2018-11-01", end)
            if i % 20 == 0:
                print(f"revenue {i}/{len(stock_ids)}", flush=True)
            time.sleep(1)
        pd.DataFrame(rows).astype({"stock_id": str}).to_csv(path, index=False)
        print(f"-> {path}")
    path = output / "futures.csv"
    if not path.exists():
        codes = futures_codes(stock_ids)
        print(f"{len(codes)} of {len(stock_ids)} stocks have stock futures; missing: "
              f"{sorted(set(stock_ids) - set(codes))}", flush=True)
        frames = []
        for i, (s, code) in enumerate(codes.items(), 1):
            f = pd.DataFrame(fetch("TaiwanFuturesDaily", code, start, end))
            if not f.empty:
                f = f.loc[~f["contract_date"].astype(str).str.contains("/"), FUTURES_COLUMNS]
                frames.append(f.assign(stock_id=s))
            if i % 10 == 0:
                print(f"futures {i}/{len(codes)}", flush=True)
            time.sleep(1)
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f"-> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data_finmind")
    parser.add_argument("--start", default="2019-11-01")
    parser.add_argument("--end", default="2026-11-18")
    args = parser.parse_args()
    main(args.data_dir, args.output, args.start, args.end)
