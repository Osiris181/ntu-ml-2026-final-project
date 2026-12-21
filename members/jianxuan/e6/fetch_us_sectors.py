"""Download daily OHLC for US sector proxies from Yahoo Finance (public, no API key).

    uv run --with yfinance python -m members.jianxuan.e6.fetch_us_sectors

yfinance is installed only for this command, so the shared pyproject.toml is unchanged.
Prices are split/dividend adjusted (auto_adjust=True). The index is the US trading date.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TICKERS = ("^SOX", "XLK", "XLF", "IYT", "SPY")


def main(output: Path, start: str, end: str) -> None:
    raw = yf.download(list(TICKERS), start=start, end=end, auto_adjust=True, progress=False, group_by="ticker")
    frames = []
    for ticker in TICKERS:
        part = raw[ticker][["Open", "High", "Low", "Close"]].dropna().reset_index()
        part.columns = ["us_date", "open", "high", "low", "close"]
        part.insert(0, "ticker", ticker)
        frames.append(part)
    table = pd.concat(frames, ignore_index=True)
    if table.duplicated(["ticker", "us_date"]).any():
        raise ValueError("Duplicate ticker/date rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"{len(table)} rows -> {output}")
    print(table.groupby("ticker")["us_date"].agg(["min", "max", "size"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/us_sector_daily.csv")
    parser.add_argument("--start", default="2019-11-01")
    parser.add_argument("--end", default="2026-09-05")
    args = parser.parse_args()
    main(args.output, args.start, args.end)
