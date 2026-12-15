"""Audit historical coverage independently of historical publication timing."""

import argparse
import calendar
import csv
import json
import math
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

from calendar_data import read_expirations
from sources import CONFIG, PILOT, PRICES, ROOT, archive_csv, as_date, atomic, pick, session_bounds, sha256, write_csv, zip_members

BOUNDARY = "2019-12-31"
TX_CALENDAR = "TAIFEX annual and predecessor-day dated regular TX outright listings"
EXPIRY_SOURCE = "TAIFEX official index futures final-settlement CSV; TX contract terms"
STOCK_CALENDAR = "Original supplied Top100@Y panel; TX contract uses TWSE stock trading days"


def original_calendar(root=ROOT):
    info = json.loads((root / "data/info.json").read_text(encoding="utf-8"))
    universe, target = info["Top100@Y"], info["Top50@Y"]
    if (len(set(universe)), len(set(target))) != (100, 50) or not set(target).issubset(universe):
        raise ValueError("Unexpected supplied stock universe")
    counts, target_counts = Counter(), Counter()
    for stock in universe:
        with (root / "data/market" / (stock + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            days = [as_date(row["date"]) for row in csv.DictReader(stream)]
        if len(days) != len(set(days)):
            raise ValueError(f"Duplicated calendar date for stock {stock}")
        dates = [day for day in days if "2020-01-01" <= day <= "2025-12-31"]
        counts.update(dates)
        if stock in target:
            target_counts.update(dates)
    return counts, target_counts


def cached(output, path, manifest):
    file, metadata = output / path, output / manifest
    if not file.exists() or not metadata.exists():
        return None
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if record["sha256"] != sha256(file):
        raise ValueError(f"Cached input hash differs: {file}")
    return file, record


def read_historical(output):
    rows, schemas, issues, archives, dated = [], [], [], {}, {}
    for year in CONFIG["archive_years"]:
        try:
            bundle = cached(output, f"data/raw_archive/{year}_fut.zip", f"manifests/raw_archive/{year}.json")
            if not bundle:
                archives[year] = {"status": "incomplete", "error": "Missing ZIP or manifest"}
                continue
            path, manifest = bundle
            year_rows = []
            with zipfile.ZipFile(path) as file:
                for member in zip_members(file):
                    with file.open(member) as data:
                        year_rows.extend(archive_csv(data, f"{year}/{member.filename}", schemas, issues))
            if not year_rows or any(int(row["trade_date"][:4]) != year for row in year_rows):
                raise ValueError("Unexpected trade dates in annual ZIP")
            rows.extend(year_rows)
            archives[year] = {**manifest, "status": "complete"}
        except (OSError, UnicodeError, ValueError, zipfile.BadZipFile, IndexError) as exc:
            archives[year] = {"status": "incomplete", "error": str(exc)}
    for day in CONFIG["dated_check_dates"]:
        try:
            item = cached(output, f"data/raw_dated/{day}.csv", f"manifests/raw_dated/{day}.json")
            if item:
                with item[0].open("rb") as stream:
                    dated[day] = list(archive_csv(stream, f"dated/{day}", schemas, issues))
        except (OSError, UnicodeError, ValueError, IndexError) as exc:
            issues.append({"source_id": f"dated/{day}", "error": str(exc)})
    return rows, schemas, issues, archives, dated


def month_for(prior, expirations):
    eligible = [month for month, expires in sorted(expirations.items()) if expires > prior]
    return eligible[0] if eligible else None


def coverage(stock, targets, rows, boundary, expirations, archives, closures):
    reports = defaultdict(list)
    regular = defaultdict(set)
    for row in [*rows, *boundary]:
        day = row["trade_date"]
        reports[day].append(row)
        if row["session_code"] == "一般":
            regular[day].add(row["delivery_month"])
    exchange_days = sorted(regular)
    previous_month = None
    result = []
    stock_days = sorted(stock)
    for i, day in enumerate(stock_days):
        pos = bisect_left(exchange_days, day)
        prior = exchange_days[pos - 1] if pos else ""
        stock_prior = stock_days[i - 1] if i else BOUNDARY
        month = month_for(prior, expirations) if prior else None
        row = {"trade_date": day, "stock_rows": stock[day], "target_rows": targets[day],
               "prior_regular_date": prior, "prior_stock_date": stock_prior,
               "date_gap_days": (date.fromisoformat(day) - date.fromisoformat(prior)).days if prior else "",
               "calendar_mismatch": day not in regular or prior != stock_prior,
               "regular_calendar_evidence": TX_CALENDAR, "stock_calendar_evidence": STOCK_CALENDAR,
               "expiration_evidence": EXPIRY_SOURCE, "delivery_month": month or "",
               "expiration_date": expirations.get(month, ""), "rollover": bool(previous_month and month and month != previous_month),
               "selected_key": f"{day}|TX|{month}|盤後" if month else "",
               "historical_pre_cutoff_status": "unverified", "contract": "TX", "session_code": "盤後",
               "prior_listing_verified": bool(prior and month in regular[prior]),
               "selection_rule": "nearest official monthly expiry strictly after prior regular close"}
        previous_month = month or previous_month
        if archives.get(int(day[:4]), {}).get("status") != "complete":
            status, selected = "archive_download_incomplete", None
        elif row["calendar_mismatch"]:
            status, selected = "calendar_mismatch", None
        elif day in closures:
            status, selected = "scheduled_no_overnight", None
            row["closure_evidence"] = closures[day]
        elif not month or not row["prior_listing_verified"]:
            status, selected = "prior_listing_or_expiration_unverified", None
        else:
            status, selected = pick(reports[day], day, month)
            if status == "missing_selected_key" and not any(r["session_code"] == "盤後" for r in reports[day]):
                status = "no_overnight_rows_unexplained"
        if prior and status != "scheduled_no_overnight":
            row.update(session_bounds(prior))
            row["session_time_basis"] = "official hours applied to preceding regular date; not a publication timestamp"
        if selected:
            row.update({field: selected[field] for field in ("source_id", "raw_record_hash", *PRICES)})
            row["row_error"] = selected.get("error", "")
        row["archive_status"] = status
        row["historical_pre_cutoff_status"] = "unverified" if status == "valid" else "no_valid_selected_row"
        result.append(row)
    return result, sorted(set(regular) - set(stock_days) - {BOUNDARY})


def key(row):
    return tuple(row[field] for field in ("trade_date", "contract", "delivery_month", "session_code"))


def dated_checks(dated, archive):
    indexed = defaultdict(list)
    for row in archive:
        indexed[key(row)].append(row)
    results = []
    for day in CONFIG["dated_check_dates"]:
        sample = dated.get(day)
        if not sample:
            results.append({"trade_date": day, "status": "dated_download_incomplete"})
            continue
        if day[:4] not in {str(year) for year in CONFIG["archive_years"]}:
            results.append({"trade_date": day, "status": "outside_annual_scope", "rows": len(sample)})
            continue
        dated_index = defaultdict(list)
        for row in sample:
            dated_index[key(row)].append(row)
        all_keys = set(dated_index) | {k for k in indexed if k[0] == day}
        for k in sorted(all_keys):
            left, right = dated_index[k], indexed[k]
            result = dict(zip(("trade_date", "contract", "delivery_month", "session_code"), k))
            if len(left) != 1 or len(right) != 1:
                result.update(status="ambiguous_key" if len(left) > 1 or len(right) > 1 else "missing_counterpart",
                              dated_count=len(left), annual_count=len(right))
            else:
                changed = [field for field in PRICES if left[0][field] != right[0][field]]
                result.update(status="field_discrepancy" if changed else "exact_match", differences=",".join(changed))
                for field in changed:
                    result["dated_" + field] = left[0][field]
                    result["annual_" + field] = right[0][field]
            results.append(result)
    return results


def feature_sample(rows):
    result = []
    years = set()
    for row in rows:
        year = row["trade_date"][:4]
        if row["archive_status"] != "valid" or year in years:
            continue
        years.add(year)
        o, h, l, c, v = (Decimal(row[field]) for field in PRICES)
        result.append({"trade_date": row["trade_date"], "delivery_month": row["delivery_month"],
                       "availability": "unverified_historical_timing",
                       "tx_overnight_return": str((c - o) / o), "tx_overnight_range": str((h - l) / o),
                       "tx_overnight_volume_log1p": math.log1p(int(v)), "tx_overnight_missing": 0})
    return result


def report(output, coverage_rows, archives, schemas, changes, issues, extra, expirations):
    hist_valid = sum(r["archive_status"] == "valid" for r in coverage_rows)
    lines = ["# M1 historical archive audit", "",
             f"Verified {len(coverage_rows):,} original stock trading dates across 100 training and 50 target IDs. "
             f"{hist_valid:,} dates have structurally valid selected overnight rows. "
             "All structurally valid rows retain unverified historical pre-08:30 availability.", "",
             "| Year | Dates | Coverage by status |", "| --- | ---: | --- |"]
    for year in CONFIG["archive_years"]:
        statuses = Counter(row["archive_status"] for row in coverage_rows if int(row["trade_date"][:4]) == year)
        lines.append(f"| {year} | {sum(statuses.values())} | " + ", ".join(f"{label} {n}" for label, n in sorted(statuses.items())) + " |")
    lines += ["", "| Annual ZIP | Bytes | SHA-256 or acquisition issue |", "| --- | ---: | --- |"]
    for year, item in archives.items():
        lines.append(f"| {year} | {item.get('size_bytes', '—')} | {item.get('sha256', item.get('error', ''))} |")
    exceptions = []
    for month, actual in expirations.items():
        year, month_index = int(month[:4]), int(month[4:])
        third_wednesday = 15 + (calendar.WEDNESDAY - date(year, month_index, 15).weekday()) % 7
        if date.fromisoformat(actual).day != third_wednesday:
            exceptions.append(f"{month} on {actual}")
    annual = [row for row in schemas if row["source_id"][:4].isdigit()]
    lines += ["", f"Official settlement CSVs supplied {len(expirations)} distinct standard monthly TX expirations. "
              "The selection uses the nearest expiry strictly after the preceding regular session and requires "
              "evidence of that listing in the preceding exchange report. Missing or ambiguous selected contracts "
              "remain missing. Actual regular trading dates come from the official archive and the dated "
              "2019-12-31 boundary report, cross-checked against the stock panel. "
              f"Futures-only regular dates in scope: {', '.join(extra) or 'none'}.",
              f"Observed expirations other than the third Wednesday: {', '.join(exceptions) or 'none'}.",
              "", f"The audit inspected {len(schemas)} CSV members/samples and recorded {len(issues)} parser issues. "
              f"Exact annual-vs-dated comparison counts: {dict(Counter(item['status'] for item in changes))}.",
              f"Annual members have {', '.join(sorted({r['encoding'] for r in annual})) or 'no'} encoding. "
              f"The audit observed {sum(r['empty_trailing_rows'] for r in annual):,} empty trailing fields, "
              f"{sum(r['nonempty_trailing_rows'] for r in annual):,} nonempty trailing fields, and "
              f"{sum(r['dos_eof_markers'] for r in annual)} DOS EOF markers in the annual CSVs.",
              f"The date table records {sum(row['rollover'] for row in coverage_rows)} contract rolls, "
              f"{sum(int(row['date_gap_days'] or 0) >= 3 for row in coverage_rows)} gaps of at least three "
              f"calendar days, and {sum(row['calendar_mismatch'] for row in coverage_rows)} calendar disagreements.",
              "Session bounds apply official hours to the preceding regular date. They are schedule-derived "
              "and separate from publication time.", ""]
    statuses = sorted({r["archive_status"] for r in coverage_rows} - {"valid"})
    if statuses:
        lines += ["| Other archive statuses | Dates |", "| --- | --- |"]
        for status in statuses:
            lines.append(f"| {status} | " + ", ".join(r["trade_date"] for r in coverage_rows if r["archive_status"] == status) + " |")
    lines += ["", "The local tables retain row issues, raw record hashes, annual and dated schema checks, "
              "and the source of each calendar and contract choice. Feature calculations use at most one valid "
              "structural sample per year.", "",
              "[Coverage by stock trading date](M1_HISTORICAL_COVERAGE.csv)",
              "[TAIFEX data download](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView) · "
              "[Exchange settlement download](https://www.taifex.com.tw/cht/5/fSPView) · "
              "[TX contract specification](https://www.taifex.com.tw/cht/2/tX?menuid1=12)"]
    atomic(output / "outputs/M1_HISTORICAL_ARCHIVE_AUDIT.md", lambda f: f.write("\n".join(lines) + "\n"), encoding="utf-8")


def run(output):
    stock, targets = original_calendar()
    rows, schemas, issues, archives, dated = read_historical(output)
    expirations = read_expirations(output)
    closures = json.loads((PILOT / "config/closures.json").read_text(encoding="utf-8"))
    rows_out, extra = coverage(stock, targets, rows, dated.get(BOUNDARY, []), expirations, archives, closures)
    changes = dated_checks(dated, rows)
    write_csv(output / "data/normalized/tx_outright_annual.csv", rows)
    write_csv(output / "outputs/M1_HISTORICAL_COVERAGE.csv",
              [{field: value for field, value in row.items() if field not in PRICES} for row in rows_out])
    write_csv(output / "outputs/M1_ARCHIVE_SCHEMAS.csv", schemas)
    write_csv(output / "outputs/M1_ARCHIVE_ROW_ISSUES.csv", issues, ("source_id", "line", "error", "values"))
    write_csv(output / "outputs/M1_DATED_ARCHIVE_CHECK.csv", changes)
    write_csv(output / "outputs/M1_FEATURE_FORMULA_SAMPLE.csv", feature_sample(rows_out))
    report(output, rows_out, archives, schemas, changes, issues, extra, expirations)
    print(f"{len(rows_out)} stock dates: {dict(Counter(row['archive_status'] for row in rows_out))}")
    return 0 if all(item["status"] == "complete" for item in archives.values()) else 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    raise SystemExit(run(parser.parse_args().output))
