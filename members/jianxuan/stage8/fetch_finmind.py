"""Download free FinMind margin-trading and day-trading history for the 100 stocks.

    uv run python -m members.jianxuan.stage8.fetch_finmind          # about 5 min -> data_finmind/

Datasets (FinMind v4 free tier, no token; source data from TWSE):
  TaiwanStockMarginPurchaseShortSale  融資融券 (balances in lots of 1,000 shares)
  TaiwanStockDayTrading               當日沖銷 (Volume in shares, Buy/SellAmount in TWD; BuyAfterSale = 暫停先賣後買 mark)
  TaiwanDailyShortSaleBalances        融券 + 借券賣出餘額 (shares)
  TaiwanStockPER                      本益比、股價淨值比、殖利率
  TaiwanStockDividendResult           除權息結果 (one row per ex-date)
One CSV per dataset with every stock. Re-running skips datasets whose file already exists.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from shared.data_loader import load_metadata

URL = "https://api.finmindtrade.com/api/v4/data"
DATASETS = {"margin": "TaiwanStockMarginPurchaseShortSale", "daytrade": "TaiwanStockDayTrading",
            "sbl": "TaiwanDailyShortSaleBalances", "per": "TaiwanStockPER", "dividend": "TaiwanStockDividendResult"}


def fetch(dataset: str, stock_id: str, start: str, end: str) -> list[dict]:
    query = urllib.parse.urlencode({"dataset": dataset, "data_id": stock_id, "start_date": start, "end_date": end})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{URL}?{query}", timeout=60) as response:
                body = json.load(response)
            if body.get("status") == 200:
                return body["data"]
            message = body.get("msg")
        except Exception as error:                       # rate limit (402) or network error
            message = str(error)
        wait = 60 * (attempt + 1)
        print(f"  {dataset} {stock_id}: {message}; retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"FinMind download failed: {dataset} {stock_id}")


def main(data_dir: Path, output: Path, start: str, end: str) -> None:
    _, stock_ids = load_metadata(data_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, dataset in DATASETS.items():
        path = output / f"{name}.csv"
        if path.exists():
            print(f"skip {path} (exists)")
            continue
        rows = []
        for i, stock_id in enumerate(stock_ids, 1):
            data = fetch(dataset, stock_id, start, end)
            rows += data
            if i % 20 == 0 or not data:
                print(f"{name} {i:3d}/{len(stock_ids)} {stock_id}: {len(data)} rows", flush=True)
            time.sleep(1)
        frame = pd.DataFrame(rows)
        if frame.empty:
            raise RuntimeError(f"{dataset}: no rows")
        frame["stock_id"] = frame["stock_id"].astype(str)
        frame.to_csv(path, index=False)
        print(f"-> {path}: {len(frame)} rows, {frame['stock_id'].nunique()} stocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data_finmind")
    parser.add_argument("--start", default="2019-11-01")             # room for 20-session windows before 2020
    parser.add_argument("--end", default="2026-11-18")
    args = parser.parse_args()
    main(args.data_dir, args.output, args.start, args.end)
