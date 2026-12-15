"""Acquire only the bounded M1 annual archives and predefined dated references."""

import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

from collect import acquire_dated
from sources import CONFIG, PILOT, fetch, sha256, validate_zip, write_json


def acquire_annual(year: int, output: Path):
    path = output / "data/raw_archive" / f"{year}_fut.zip"
    manifest = output / "manifests/raw_archive" / f"{year}.json"
    if path.exists() and manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["sha256"] != sha256(path):
            raise ValueError(f"Cached {year} archive hash changed")
        validate_zip(path)
        return info
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free
    if free < CONFIG["minimum_free_bytes"]:
        raise ValueError(f"Only {free:,} free bytes. Pilot minimum is {CONFIG['minimum_free_bytes']:,}")
    other_bytes = sum(p.stat().st_size for p in path.parent.glob("*_fut.zip") if p != path)
    limit = min(CONFIG["annual_max_bytes"], CONFIG["annual_total_max_bytes"] - other_bytes)
    if limit <= 0:
        raise ValueError("Archive budget exhausted")

    def record_attempt(info):
        write_json(output / "manifests/archive_attempts" / f"{year}-{uuid.uuid4().hex}.json", info)

    info = fetch(CONFIG["daily_endpoint"], {"down_type": "2", "his_year": str(year)}, path, limit,
                 method="POST", referer=CONFIG["daily_form"], inspect=validate_zip, log=record_attempt)
    info.update(year=year, free_bytes_before=free, byte_budget=limit)
    write_json(manifest, info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    parser.add_argument("--only", choices=("annual", "dated", "both"), default="both")
    args = parser.parse_args()
    failed = []
    if args.only in ("annual", "both"):
        for year in CONFIG["archive_years"]:
            try:
                info = acquire_annual(year, args.output)
                print(f"{year}: {info['size_bytes']:,} bytes, ZIP CRC checked, {info['sha256']}", flush=True)
            except Exception as exc:
                failed.append(str(year))
                print(f"{year} incomplete: {exc}", file=sys.stderr, flush=True)
    if args.only in ("dated", "both"):
        for day in CONFIG["dated_check_dates"]:
            try:
                _, info = acquire_dated(day, args.output)
                print(f"{day}: {info['size_bytes']:,} bytes, {info['sha256']}", flush=True)
            except Exception as exc:
                failed.append(day)
                print(f"{day} incomplete: {exc}", file=sys.stderr, flush=True)
    return 3 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
