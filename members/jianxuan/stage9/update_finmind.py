"""Append recent FinMind data to the existing data_finmind/ files (instead of re-downloading everything).

    uv run python -m members.jianxuan.stage9.update_finmind --start 2026-11-01 --end 2026-11-19 [--only margin daytrade]

Re-downloads [start, end] for the five Stage 8 datasets (+ revenue and stock futures when those files exist),
then replaces those rows in each file: rows dated in [start, end] are dropped and the fresh rows appended
(so late revisions inside the window are picked up). A backup of each file is kept as <name>.csv.bak.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.stage8.fetch_finmind import DATASETS, fetch as fetch_once
from members.jianxuan.stage9.fetch_extra import FUTURES_COLUMNS, futures_codes
from shared.data_loader import load_metadata


def fetch(dataset: str, stock_id: str, start: str, end: str) -> list[dict]:
    """fetch_finmind.fetch, but waits out the free-tier hourly limit (402) instead of giving up."""
    while True:
        try:
            return fetch_once(dataset, stock_id, start, end)
        except RuntimeError as error:
            print(f"{error}; waiting 10 min for the hourly limit", flush=True)
            time.sleep(600)


def replace_window(path: Path, fresh: pd.DataFrame, start: str, end: str) -> None:
    old = pd.read_csv(path, dtype={"stock_id": str, "contract_date": str} if "futures" in path.name else {"stock_id": str})
    keep = old.loc[(old["date"] < start) | (old["date"] > end)]
    new = pd.concat([keep, fresh[old.columns]], ignore_index=True).sort_values(["stock_id", "date"], kind="stable")
    shutil.copy(path, path.with_suffix(".csv.bak"))
    new.to_csv(path, index=False)
    print(f"{path.name}: {len(old)} -> {len(new)} rows, last date {new['date'].max()}", flush=True)


def main(data_dir: Path, folder: Path, start: str, end: str, only: list[str] | None) -> None:
    _, stock_ids = load_metadata(data_dir)
    jobs = dict(DATASETS)
    if (folder / "revenue.csv").exists():
        jobs["revenue"] = "TaiwanStockMonthRevenue"
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only}
    for name, dataset in jobs.items():
        rows = []
        for s in stock_ids:
            rows += fetch(dataset, s, start, end)
            time.sleep(0.5)
        if not rows:                                   # e.g. revenue: no new month inside the window
            print(f"{name}.csv: no rows in {start}..{end}, unchanged", flush=True)
            continue
        fresh = pd.DataFrame(rows).astype({"stock_id": str})
        replace_window(folder / f"{name}.csv", fresh, start, end)
    if (folder / "futures.csv").exists() and (not only or "futures" in only):
        frames = []
        for s, code in futures_codes(stock_ids).items():
            f = pd.DataFrame(fetch("TaiwanFuturesDaily", code, start, end))
            if not f.empty:
                frames.append(f.loc[~f["contract_date"].astype(str).str.contains("/"), FUTURES_COLUMNS].assign(stock_id=s))
            time.sleep(0.5)
        replace_window(folder / "futures.csv", pd.concat(frames, ignore_index=True), start, end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--folder", type=Path, default=PROJECT_ROOT / "data_finmind")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--only", nargs="+", help="subset of: margin daytrade sbl per dividend revenue futures")
    args = parser.parse_args()
    main(args.data_dir, args.folder, args.start, args.end, args.only)
