"""Recompute structural M1-Lag coverage from the existing official exchange cache."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime

from collector import LOCAL, PILOT, historical_calendar, plan, preceding
from audit import BOUNDARY, cached, month_for, original_calendar, read_historical
from calendar_data import read_expirations
from collect import acquire_dated
from policy.availability import cutoff, utc
from sources import archive_csv, atomic, pick, write_csv

OUTPUT = LOCAL.parent / "outputs"


def boundary_rows(download):
    boundary = "2019-12-30"
    entry = cached(LOCAL, f"data/raw_dated/{boundary}.csv", f"manifests/raw_dated/{boundary}.json")
    if not entry and not download:
        return []
    path, _ = entry or acquire_dated(boundary, LOCAL)
    with path.open("rb") as file:
        return list(archive_csv(file, f"dated/{boundary}", [], []))


def recompute(download_boundary=False):
    old_calendar, regular_days = historical_calendar()
    stock, targets = original_calendar()
    if set(stock) != set(old_calendar):
        raise ValueError("Original stock date keys changed")
    rows, _, _, archives, dated = read_historical(PILOT)
    expiries = read_expirations(PILOT)
    reports = defaultdict(list)
    listings = defaultdict(set)
    for row in [*rows, *dated.get(BOUNDARY, []), *boundary_rows(download_boundary)]:
        day = row["trade_date"]
        reports[day].append(row)
        if row["session_code"] == "一般":
            listings[day].add(row["delivery_month"])
    out = []
    previous_month = None
    for target in sorted(stock):
        lag = preceding(target, regular_days)
        selector = preceding(lag, regular_days)
        month = month_for(selector, expiries)
        item = {**plan(target, regular_days, month), "stock_rows": stock[target], "target_rows": targets[target],
                "prior_listing_verified": month in listings[selector],
                "rollover": previous_month is not None and previous_month != month,
                "expiration_date": expiries[month]}
        selected = None
        if month not in listings[selector]:
            status = "prior_listing_unverified"
        elif lag != BOUNDARY and archives.get(int(lag[:4]), {}).get("status") != "complete":
            status = "archive_download_incomplete"
        else:
            status, selected = pick(reports[lag], lag, month)
        if selected:
            item.update(source_id=selected["source_id"], raw_record_hash=selected["raw_record_hash"])
        closes_before = utc(datetime.fromisoformat(item["scheduled_end_utc"])) < utc(cutoff(date.fromisoformat(target)))
        item.update(archive_status=status, session_end_before_cutoff=closes_before,
                    availability_status=("unverified_timing_or_version" if closes_before else "known_late")
                    if status == "valid" else ("invalid_record" if status.startswith(
                        ("invalid", "duplicate", "conflicting")) else "incomplete_source_coverage"))
        out.append(item)
        previous_month = month
    return out


def run(download_boundary=False):
    rows = recompute(download_boundary)
    write_csv(OUTPUT / "M1_LAG_HISTORICAL_COVERAGE.csv", rows)
    first = rows[0]
    summary = Counter(row["availability_status"] for row in rows)
    structural = Counter(row["archive_status"] for row in rows)
    text = [
        "# M1-Lag historical mapping and availability audit", "",
        f"Recomputed {len(rows):,} dates from the verified stock and TAIFEX calendar union. "
        f"The original archive data yield {structural['valid']:,} structurally valid lagged selected rows "
        f"and {summary['known_eligible']} historically cleared versions.", "",
        "| Target year | Stock trading dates | Valid lagged rows | Historical availability |",
        "| --- | ---: | ---: | --- |",
    ]
    for year in sorted({row["target_date"][:4] for row in rows}):
        group = [row for row in rows if row["target_date"].startswith(year)]
        text.append(f"| {year} | {len(group)} | {sum(row['archive_status'] == 'valid' for row in group)} | "
                    f"{dict(Counter(r['availability_status'] for r in group))} |")
    text += [
        "", f"First target {first['target_date']} maps to exchange trade date {first['trade_date']}, "
        f"using regular listing date {first['selection_regular_date']} and month {first['delivery_month']}. "
        f"Structural status is `{first['archive_status']}`.", "",
        f"The mapping passes {sum(row['calendar_day_age'] >= 3 for row in rows)} calendar gaps of three or more days "
        f"and {sum(row['rollover'] for row in rows)} month changes. "
        "A selection never falls back to another exchange date or contract. All session bounds are schedule-derived. "
        "Listing checks use the regular report preceding the selected overnight trade date. "
        "Original stock dates and stock/target counts are preserved.", "",
        "The original pilot verified 59 historical exact archive/daily comparisons. TAIFEX documents "
        "publication after each session ends. A session schedule and a successful present-day archival lookup "
        "leave historical public receipt times and corrections unverified. The separate FCM 07:00 "
        "schedule concerns a different report.", "",
        "The government catalogue specifies the Open Government Data License v1.0 on the futures daily "
        "quotes listing and links TAIFEX OpenAPI documentation. Confirm retention and redistribution "
        "coverage for the exact annual ZIP, dated POST and live OpenAPI payloads independently. "
        "Downloaded payloads and evidence manifests stay in ignored local paths.", "",
        "The branch remains **conditional**. Send the drafted source questions for review and seek an "
        "official historical first-public and revision policy before any model fitting.", "",
        "[Coverage CSV](M1_LAG_HISTORICAL_COVERAGE.csv) · [Prior audit](../../../m1/pilot/outputs/M1_HISTORICAL_ARCHIVE_AUDIT.md) · "
        "[Draft exchange inquiry](TAIFEX_MIDNIGHT_QUESTIONS.md)", "",
        "[TAIFEX 2026 calendar](https://www.taifex.com.tw/file/taifex/CHINESE/4/2026Calendar.pdf) · "
        "[TAIFEX publication rule](https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl) · "
        "[Dated and annual download](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView) · "
        "[OpenAPI specification](https://openapi.taifex.com.tw/swagger.json) · "
        "[Dataset terms](https://data.gov.tw/dataset/11319) · [License](https://data.gov.tw/license)",
    ]
    atomic(OUTPUT / "M1_LAG_AVAILABILITY_AUDIT.md", lambda f: f.write("\n".join(text) + "\n"), encoding="utf-8")
    print(f"{len(rows)} dates, structural {dict(structural)}, availability {dict(summary)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-boundary", action="store_true")
    run(parser.parse_args().download_boundary)
