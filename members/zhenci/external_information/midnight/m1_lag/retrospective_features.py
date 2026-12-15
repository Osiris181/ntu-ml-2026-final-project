"""Build the local exploratory TX block from strictly lagged archive rows."""

import argparse
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from collector import FEATURES, PILOT, plan, preceding
from audit import BOUNDARY, month_for, read_historical
from audit_history import OUTPUT
from calendar_data import read_expirations
from collect import dated_parameters
from policy.availability import cutoff, utc
from sources import CONFIG, PRICES, ROOT, archive_csv, fetch, pick, sha256, write_json

EXTRA = (*FEATURES, "tx_lag_overnight_missing")
RAW_PHASE1 = Path(__file__).resolve().parent / "local" / "phase1_archive"
ASSUMPTION = "exploratory_archive_version_assumed_available_before_midnight"


def report_rows(path, source_id):
    schemas, issues = [], []
    with path.open("rb") as file:
        rows = list(archive_csv(file, source_id, schemas, issues))
    if not rows:
        raise ValueError(f"No confirmed standard monthly TX rows in {source_id}")
    return rows


def phase1_ranges():
    day, last = date(2026, 5, 28), date(2026, 9, 30)
    while day <= last:
        end = min(last, day + timedelta(days=28))
        yield day.isoformat(), end.isoformat()
        day = end + timedelta(days=1)


def load_phase1_archive(allow_fetch=False):
    rows, provenance = [], {}
    for start, end in phase1_ranges():
        stem = f"TX_{start}_{end}"
        path, meta = RAW_PHASE1 / (stem + ".csv"), RAW_PHASE1 / (stem + ".json")
        if not (path.is_file() and meta.is_file()):
            if not allow_fetch:
                raise FileNotFoundError(f"Missing official Phase 1 TX cache for {start} through {end}")
            args = dated_parameters(start)
            args["queryEndDate"] = dated_parameters(end)["queryEndDate"]

            def inspect(file):
                data = report_rows(file, stem)
                if any(not start <= row["trade_date"] <= end for row in data):
                    raise ValueError("TAIFEX body contains TX rows outside the fixed interval")
                return {"monthly_tx_rows": len(data), "trade_dates": sorted({row["trade_date"] for row in data})}

            manifest = fetch(CONFIG["daily_endpoint"], args, path, CONFIG["live_or_dated_max_bytes"],
                             method="POST", referer=CONFIG["daily_form"], inspect=inspect,
                             log=lambda attempt: write_json(RAW_PHASE1 / f"{stem}-attempt-{attempt['attempt']}.json",
                                                            attempt))
            write_json(meta, manifest)
        manifest = json.loads(meta.read_text(encoding="utf-8"))
        if manifest["sha256"] != sha256(path):
            raise ValueError(f"Phase 1 TAIFEX cache checksum changed: {path}")
        rows.extend(report_rows(path, stem))
        provenance[stem] = {"sha256": manifest["sha256"], "receipt_utc": manifest["receipt_utc"],
                            "size_bytes": manifest["size_bytes"], "url": manifest["url"],
                            "parameters": manifest["parameters"]}
    return rows, provenance


def index_reports(rows):
    dates, listings = defaultdict(list), defaultdict(set)
    for row in rows:
        day = row["trade_date"]
        dates[day].append(row)
        if row["session_code"] == "一般":
            listings[day].add(row["delivery_month"])
    return dates, listings


def feature_record(selection, row, status):
    target, source = (str(selection[field]) for field in ("target_date", "trade_date"))
    boundary = utc(cutoff(date.fromisoformat(target)))
    session_end = utc(datetime.fromisoformat(str(selection["scheduled_end_utc"])))
    if not source < target or not session_end < boundary:
        raise ValueError(f"Ineligible historical session for {target}")
    result = {"date": pd.Timestamp(target), "source_trade_date": source,
              "canonical_id": selection["canonical_id"], "selection_regular_date": selection["selection_regular_date"],
              "session_end_utc": session_end.isoformat(), "cutoff_utc": boundary.isoformat(),
              "archive_status": status, "historical_publication_and_version": "unverified",
              "feature_timing_basis": ASSUMPTION if status == "valid" else "unavailable"}
    if row is None or status != "valid":
        return {**result, **dict.fromkeys(FEATURES, math.nan), EXTRA[-1]: 1}
    key = "|".join(row[name] for name in ("trade_date", "contract", "delivery_month", "session_code"))
    if key != selection["canonical_id"] or row["session_code"] != "盤後":
        raise ValueError(f"Selected TX row does not match the frozen key for {target}")
    o, high, low, close, volume = (Decimal(row[field]) for field in PRICES)
    values = (float((close - o) / o), float((high - low) / o), math.log1p(int(volume)))
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Invalid TX feature value for {target}")
    return {**result, **dict(zip(FEATURES, values)), EXTRA[-1]: 0,
            "raw_record_hash": row["raw_record_hash"]}


def historical_features():
    coverage = pd.read_csv(OUTPUT / "M1_LAG_HISTORICAL_COVERAGE.csv",
                           dtype={"delivery_month": str, "expiration_date": str})
    if (len(coverage) != 1459 or coverage["target_date"].duplicated().any()
            or not coverage["availability_status"].eq("unverified_timing_or_version").all()):
        raise ValueError("Expected the original 1,459-date M1-Lag coverage audit")
    rows, _, _, manifests, dated = read_historical(PILOT)
    if not all(m["status"] == "complete" for m in manifests.values()):
        raise ValueError("Missing or incomplete historical TAIFEX archive")
    indexed, _ = index_reports([*rows, *dated[BOUNDARY]])
    features = []
    for row in coverage.to_dict("records"):
        if not row["prior_listing_verified"]:
            status, selected = "prior_listing_unverified", None
        else:
            status, selected = pick(indexed[row["trade_date"]], row["trade_date"], row["delivery_month"])
        if status != row["archive_status"] or (selected is not None and
                                               selected["raw_record_hash"] != row["raw_record_hash"]):
            raise ValueError(f"Archive selection differs from the frozen audit on {row['target_date']}")
        features.append(feature_record(row, selected, status))
    return pd.DataFrame(features), {str(year): m["sha256"] for year, m in manifests.items()}


def phase1_features(target_dates):
    rows, provenance = load_phase1_archive()
    indexed, listings = index_reports(rows)
    days = sorted(listings)
    missing_dates = set(target_dates) - set(days)
    additional_dates = set(days) - set(target_dates) - {"2026-05-28", "2026-05-29"}
    if missing_dates or additional_dates or not {"2026-05-28", "2026-05-29"}.issubset(days):
        raise ValueError(f"Official TX calendar differs from stock template: missing={sorted(missing_dates)}, "
                         f"extra={sorted(additional_dates)}")
    expirations = read_expirations(PILOT)
    features = []
    for day in target_dates:
        lag = preceding(day, days)
        selector = preceding(lag, days)
        month = month_for(selector, expirations)
        selection = plan(day, days, month)
        status, row = ("prior_listing_unverified", None) if month not in listings[selector] else (
            pick(indexed[lag], lag, month))
        features.append(feature_record(selection, row, status))
    return pd.DataFrame(features), provenance


def join_extra(frame, features):
    # Reindex on the audited date only, repeating one exact row for every stock that day.
    by_date = features.set_index("date", verify_integrity=True)
    if not frame["date"].isin(by_date.index).all():
        raise ValueError("Missing an audited TX date mapping for one or more stock-date rows")
    values = by_date.loc[frame["date"], list(EXTRA)].set_axis(frame.index)
    if not values[EXTRA[-1]].isin([0, 1]).all():
        raise ValueError("Missing or invalid TX availability indicator")
    return pd.concat([frame, values], axis=1, verify_integrity=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-phase1", action="store_true", required=True)
    parser.parse_args()
    rows, provenance = load_phase1_archive(allow_fetch=True)
    print(f"Validated {len(rows)} canonical TX rows from {len(provenance)} bounded Phase 1 date ranges.")
