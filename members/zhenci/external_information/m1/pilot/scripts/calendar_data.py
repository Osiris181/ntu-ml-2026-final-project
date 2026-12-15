"""Acquire and validate official TX monthly settlement dates."""

import argparse
import csv
import io
import json
import re
import uuid
from pathlib import Path

from sources import CONFIG, PILOT, as_date, fetch, sha256, write_json

FORM = "https://www.taifex.com.tw/cht/5/fSPView"
ENDPOINT = "https://www.taifex.com.tw/cht/5/fSPDataDown"
YEARS = [2019, *CONFIG["archive_years"], 2026]


def settlement_months(path):
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp950")
    records = csv.DictReader(io.StringIO(text))
    required = {"最後結算日", "契約月份", "商品代號"}
    if not required.issubset(records.fieldnames or ()):
        raise ValueError("The official index futures settlement CSV has an unexpected header")
    out = {}
    for record in records:
        month = record["契約月份"].strip()
        if "TX" not in record["商品代號"].strip().split("/") or not re.fullmatch(r"[0-9]{6}", month):
            continue
        day = as_date(record["最後結算日"])
        if month in out or day[:7].replace("-", "") != month:
            raise ValueError(f"Invalid or duplicate official expiration for {month}")
        out[month] = day
    if not out:
        raise ValueError("The settlement file has no standard monthly TX expirations")
    return out


def fetch_calendar(output):
    for year in YEARS:
        path = output / "data/raw_dated" / f"tx_settlement_{year}.csv"
        manifest = output / "manifests/settlement" / f"{year}.json"
        params = {"start_year": str(year), "start_month": "12" if year == 2019 else "01",
                  "end_year": str(year), "end_month": "11" if year == 2026 else "12", "dlFileType": "1"}
        if not manifest.exists() or not path.exists():
            info = fetch(ENDPOINT, params, path, 1048576, method="POST", referer=FORM,
                         inspect=lambda p: {"monthly_tx": settlement_months(p)},
                         log=lambda a: write_json(output / "manifests/settlement_attempts" /
                                                  f"{year}-{uuid.uuid4().hex}.json", a))
            write_json(manifest, info)
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["sha256"] != sha256(path):
            raise ValueError(f"Settlement cache checksum mismatch: {year}")
        print(f"{year}: {len(settlement_months(path))} monthly expiries", flush=True)
    path = output / "data/raw_dated" / "TAIFEX-trading-calendar-2026.pdf"
    manifest = output / "manifests/settlement" / "calendar_2026.json"
    if not manifest.exists() or not path.exists():
        def pdf_info(file):
            if file.read_bytes()[:5] != b"%PDF-":
                raise ValueError("Trading calendar did not return a PDF")
            return {"format": "pdf"}

        info = fetch(CONFIG["pilot_calendar_source"], {}, path, 1048576, inspect=pdf_info)
        write_json(manifest, info)
    if json.loads(manifest.read_text(encoding="utf-8"))["sha256"] != sha256(path):
        raise ValueError("Pilot calendar PDF checksum changed")


def read_expirations(output):
    expirations = {}
    for year in YEARS:
        path = output / "data/raw_dated" / f"tx_settlement_{year}.csv"
        record = output / "manifests/settlement" / f"{year}.json"
        if path.exists() and record.exists():
            manifest = json.loads(record.read_text(encoding="utf-8"))
            if manifest["sha256"] != sha256(path):
                raise ValueError(f"Settlement file hash changed: {year}")
            expirations.update(settlement_months(path))
    return dict(sorted(expirations.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    fetch_calendar(parser.parse_args().output)
