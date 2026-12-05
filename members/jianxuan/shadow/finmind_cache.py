"""One FinMind cache (data_finmind/) with a manifest of every write: UTC time, source, rows, last date, SHA-256.

    .venv/bin/python -m members.jianxuan.shadow.finmind_cache consolidate [--write]
        Merge the newer isolated copies (results/jianxuan_stage11_1130|1201/inputs) into data_finmind/.
        Without --write it only compares. Overlapping (stock_id, date) rows must be identical.
    .venv/bin/python -m members.jianxuan.shadow.finmind_cache refresh --start 2026-11-27 --end 2026-12-01 --only margin daytrade sbl
        Run stage9.update_finmind unchanged, then record the result in the manifest.
    .venv/bin/python -m members.jianxuan.shadow.finmind_cache record --note "..."
        Hash the current cache files without changing them.

Every write first copies the old file to data_finmind/backup/<name>.<UTC>.csv.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
import subprocess
import sys

import pandas as pd

from members.jianxuan.stage11.common import ROOT

CACHE = ROOT / "data_finmind"
MANIFEST = CACHE / "manifest.csv"
ISOLATED = [ROOT / "results/jianxuan_stage11_1130/inputs", ROOT / "results/jianxuan_stage11_1201/inputs"]
MERGED = ("margin", "daytrade", "sbl")
KEY = ["stock_id", "date"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(path):
    d = pd.read_csv(path, dtype={"stock_id": str}, low_memory=False)
    last = d.date.max() if "date" in d and len(d) else None
    n_last = int(d.loc[d.date.eq(last), "stock_id"].nunique()) if last and "stock_id" in d else 0
    return dict(rows=len(d), first_date=d.date.min() if last else None, last_date=last, stocks_on_last_date=n_last)


def record(note, names=None, stamp=None):
    stamp = stamp or datetime.now(timezone.utc)
    rows = []
    for path in sorted(CACHE.glob("*.csv")):
        if path.name == MANIFEST.name or (names and path.stem not in names):
            continue
        rows.append(dict(recorded_utc=stamp.isoformat(), file=path.name, sha256=sha(path), **describe(path), note=note))
    frame = pd.DataFrame(rows)
    frame.to_csv(MANIFEST, mode="a", header=not MANIFEST.exists(), index=False)
    print(frame.drop(columns=["sha256"]).to_string(index=False))


def consolidate(write):
    stamp = datetime.now(timezone.utc)
    report = []
    for name in MERGED:
        base = pd.read_csv(CACHE / f"{name}.csv", dtype={"stock_id": str})
        merged = base
        for folder in ISOLATED:
            path = folder / f"{name}.csv"
            if not path.exists():
                continue
            other = pd.read_csv(path, dtype={"stock_id": str})
            if list(other.columns) != list(base.columns):
                raise ValueError(f"{path}: columns differ from the cache")
            both = merged.merge(other, on=KEY, suffixes=("", "_o"))
            cols = [c for c in base.columns if c not in KEY]
            diff = pd.Series(False, index=both.index)
            for c in cols:
                a, b = both[c], both[c + "_o"]
                diff |= ~((a == b) | (a.isna() & b.isna()))
            new = other.merge(merged[KEY], on=KEY, how="left", indicator=True)
            new = new[new._merge.eq("left_only")].drop(columns="_merge")
            report.append(dict(file=name, source=str(path.relative_to(ROOT)), overlap=len(both), differing=int(diff.sum()),
                               new_rows=len(new), new_dates=",".join(sorted(new.date.unique())),
                               source_sha256=sha(path), source_mtime_utc=datetime.fromtimestamp(
                                   path.stat().st_mtime, timezone.utc).isoformat()))
            if diff.any():
                print(both.loc[diff, KEY].head())
                raise ValueError(f"{path}: {int(diff.sum())} overlapping rows differ; resolve before merging")
            merged = pd.concat([merged, new], ignore_index=True)
        merged = merged.sort_values(KEY, kind="stable")
        if merged.duplicated(KEY).any():
            raise ValueError(f"{name}: duplicate keys after merge")
        if write and len(merged) > len(base):
            backup = CACHE / "backup"
            backup.mkdir(exist_ok=True)
            shutil.copy2(CACHE / f"{name}.csv", backup / f"{name}.{stamp:%Y%m%dT%H%M%SZ}.csv")
            merged.to_csv(CACHE / f"{name}.csv", index=False)
    report = pd.DataFrame(report)
    print(report.drop(columns=["source_sha256"]).to_string(index=False))
    if write:
        (CACHE / "backup").mkdir(exist_ok=True)
        report.to_csv(CACHE / "backup" / f"consolidate.{stamp:%Y%m%dT%H%M%SZ}.csv", index=False)
        raw = ROOT / "results/jianxuan_stage11_1201/inputs/raw"
        receipts = [dict(file=p.name, sha256=sha(p), mtime_utc=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat())
                    for p in sorted(raw.glob("*.json"))]
        (CACHE / "backup" / f"raw_receipts_1201.{stamp:%Y%m%dT%H%M%SZ}.json").write_text(json.dumps(receipts, indent=1))
        record("consolidate: merged isolated 11/30 and 12/01 inputs; raw JSON receipts in backup/", MERGED, stamp)


def refresh(start, end, only):
    started = datetime.now(timezone.utc)
    cmd = [sys.executable, "-m", "members.jianxuan.stage9.update_finmind", "--start", start, "--end", end]
    if only:
        cmd += ["--only", *only]
    subprocess.run(cmd, cwd=ROOT, check=True)
    record(f"refresh FinMind API {start}..{end} only={only or 'all'}; download started {started.isoformat()}", only)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("consolidate"); c.add_argument("--write", action="store_true")
    r = sub.add_parser("refresh"); r.add_argument("--start", required=True); r.add_argument("--end", required=True)
    r.add_argument("--only", nargs="*")
    n = sub.add_parser("record"); n.add_argument("--note", default="manual snapshot")
    a = p.parse_args()
    if a.action == "consolidate":
        consolidate(a.write)
    elif a.action == "refresh":
        refresh(a.start, a.end, a.only)
    else:
        record(a.note)
