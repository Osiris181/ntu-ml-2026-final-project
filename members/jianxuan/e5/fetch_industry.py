"""Download the official TWSE ISIN listing (listed + OTC) and save a stock_id -> industry table.

Run from the repository root (requests/lxml are installed only for this command,
so the shared pyproject.toml is not changed):

    uv run --with requests --with lxml python -m members.jianxuan.e5.fetch_industry

Sources (public, no API key):
    上市 https://isin.twse.com.tw/isin/C_public.jsp?strMode=2
    上櫃 https://isin.twse.com.tw/isin/C_public.jsp?strMode=4

Note: this is the classification *as of the download date*. Applying it to 2020-2025
history assumes industries did not change; reclassifications would be a mild look-ahead.
"""

from __future__ import annotations

import argparse
import io
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

import pandas as pd
import requests

SOURCES = {
    "上市": "https://isin.twse.com.tw/isin/C_public.jsp?strMode=2",
    "上櫃": "https://isin.twse.com.tw/isin/C_public.jsp?strMode=4",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (research script)"}


def fetch_market(url: str) -> pd.DataFrame:
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    response.encoding = "cp950"
    table = pd.read_html(io.StringIO(response.text), header=0)[0]
    needed = ["有價證券代號及名稱", "市場別", "產業別"]
    missing = set(needed) - set(table.columns)
    if missing:
        raise ValueError(f"Unexpected page layout, missing columns {missing} at {url}")
    return table.loc[:, needed]


def clean(table: pd.DataFrame) -> pd.DataFrame:
    split = table["有價證券代號及名稱"].astype(str).str.strip().str.split(r"[　 ]+", n=1, expand=True)
    out = pd.DataFrame({
        "stock_id": split[0].str.strip(),
        "stock_name": split[1].str.strip() if 1 in split else None,
        "market": table["市場別"].astype(str).str.strip(),
        "industry": table["產業別"],
    })
    out = out[out["stock_id"].str.fullmatch(r"\d{4}") & out["industry"].notna()]
    out["industry"] = out["industry"].astype(str).str.strip()
    out = out[out["industry"] != ""]
    if out["stock_id"].duplicated().any():
        raise ValueError(f"Duplicate stock ids: {out.loc[out['stock_id'].duplicated(), 'stock_id'].tolist()[:10]}")
    return out.sort_values("stock_id").reset_index(drop=True)


def main(output: Path) -> None:
    table = clean(pd.concat([fetch_market(url) for url in SOURCES.values()], ignore_index=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Downloaded {date.today()}: {len(table)} rows -> {output}")
    print(table["market"].value_counts().to_string())
    print(table.head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/tw_stock_industry.csv")
    main(parser.parse_args().output)
