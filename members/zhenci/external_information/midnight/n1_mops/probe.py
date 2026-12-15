"""Bounded primary-source MOPS coverage diagnostics. Record metadata only."""

import argparse
import calendar
import csv
import hashlib
import io
import json
import re
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from policy.availability import TAIPEI

SOURCES = {
    "twse_catalog_csv": "https://mopsfin.twse.com.tw/opendata/t187ap04_L.csv",
    "tpex_catalog_csv": "https://mopsfin.twse.com.tw/opendata/t187ap04_O.csv",
    "twse_openapi": "https://openapi.twse.com.tw/v1/opendata/t187ap04_L",
    "tpex_openapi": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap04_O",
    "mops_historical_page": "https://mops.twse.com.tw/mops/web/t05st01",
    "mops_current_app": "https://mops.twse.com.tw/mops/#/web/t05st01",
}
SAMPLE = [
    ("2020-01-02", "2330", "TWSE", "semiconductor", "year boundary"),
    ("2020-01-01", "8069", "TPEx", "electronic paper", "holiday"),
    ("2021-02-17", "1216", "TWSE", "food", "Lunar New Year reopening"),
    ("2021-02-16", "3293", "TPEx", "games", "holiday"),
    ("2022-03-11", "2881", "TWSE", "financial", "ordinary session"),
    ("2022-03-12", "8069", "TPEx", "electronic paper", "weekend"),
    ("2023-01-30", "2330", "TWSE", "semiconductor", "Lunar New Year reopening"),
    ("2023-01-29", "3293", "TPEx", "games", "weekend"),
    ("2024-07-24", "1216", "TWSE", "food", "typhoon closure"),
    ("2024-07-25", "8069", "TPEx", "electronic paper", "typhoon closure"),
    ("2025-11-19", "2881", "TWSE", "financial", "ordinary session"),
    ("2025-11-22", "3293", "TPEx", "games", "weekend"),
    ("2026-11-27", "2330", "TWSE", "semiconductor", "recent Friday"),
    ("2026-11-28", "8069", "TPEx", "electronic paper", "recent weekend"),
]
MAX_BYTES = 2_000_000
HISTORICAL_API = "https://mops.twse.com.tw/mops/api/t05st01"
ANNUAL = [("2020", "2330", "TWSE"), ("2025", "8069", "TPEx"), ("2026", "3293", "TPEx")]
MONTHLY = [("2020-01", "8069", "TPEx"), ("2023-01", "8069", "TPEx"),
           ("2025-11", "3293", "TPEx"), ("2026-11", "8069", "TPEx"), ("2020-01", "2330", "TWSE"),
           ("2021-02", "1216", "TWSE"), ("2024-07", "8069", "TPEx")]
CORRECTIONS = [("2026-11-28", "8104", "TWSE", "incoming snapshot correction"),
               ("2026-11-02", "8104", "TWSE", "referenced original date")]


def roc_day(value):
    digits = "".join(char for char in value if char.isdigit())
    if len(digits) == 7:
        digits = str(int(digits[:3]) + 1911) + digits[3:]
    if len(digits) != 8:
        raise ValueError("Unexpected MOPS date field")
    return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8])).isoformat()


def metrics(body, source):
    text = body.decode("utf-8-sig")
    if source in {"mops_historical_page", "mops_current_app"}:
        title = re.search(r"<title[^>]*>([^<]*)", text, flags=re.IGNORECASE)
        scripts = re.findall(r'<script[^>]*src=["\']([^"\']+)', text, flags=re.IGNORECASE)
        return {"status": "historical_route_unverified", "html_title": title.group(1) if title else "",
                "script_count": len(scripts), "script_names": ";".join(scripts[:4]),
                "forms": len(re.findall(r"<form\b", text, flags=re.IGNORECASE))}
    rows = json.loads(text) if source.endswith("openapi") else list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return {"status": "empty_unknown_coverage", "rows": 0}
    rows = [{key.strip(): value for key, value in row.items() if key is not None} for row in rows]
    if source == "tpex_openapi":
        aliases = {"Date": "出表日期", "SecuritiesCompanyCode": "公司代號", "CompanyName": "公司名稱"}
        rows = [{aliases.get(key, key): value for key, value in row.items()} for row in rows]
    required = {"出表日期", "發言日期", "發言時間", "公司代號", "主旨"}
    if any(not required.issubset(row) for row in rows):
        raise ValueError("Unexpected daily disclosure schema")
    days = sorted({roc_day(row["發言日期"]) for row in rows})
    snapshot_dates = sorted({roc_day(row["出表日期"]) for row in rows})
    return {"status": "daily_snapshot", "rows": len(rows), "announcement_start": days[0],
            "announcement_end": days[-1], "report_dates": ";".join(snapshot_dates),
            "timestamp_fields": "發言日期+發言時間 (no explicit offset in feed)",
            "weekend_rows": sum(date.fromisoformat(roc_day(row["發言日期"])).weekday() >= 5 for row in rows),
            "correction_title_rows": sum(bool(re.search("更正|補充|變更公告|撤回", row["主旨"])) for row in rows),
            "schema": ";".join(rows[0])}


def history_metrics(body, parameters):
    payload = json.loads(body)
    result = {"application_code": payload.get("code"), "application_message": payload.get("message")}
    table = payload.get("result")
    if payload.get("code") != 200 or not isinstance(table, dict):
        if payload.get("code") == 406:
            return {**result, "status": "empty_unknown_coverage"}
        return {**result, "status": "historical_application_failure"}
    rows = table.get("data")
    if table.get("companyId") != parameters["companyId"] or not isinstance(rows, list):
        raise ValueError("Historical query returned an unexpected issuer or table")
    if not rows:
        return {**result, "status": "empty_unknown_coverage", "rows": 0}
    if any(len(row) < 6 or row[0] != parameters["companyId"] for row in rows):
        raise ValueError("Unexpected historical row layout or issuer")
    days = [roc_day(row[2]) for row in rows]
    year_month = f"{int(parameters['year']) + 1911}-{int(parameters['month']):02d}" if parameters["month"] != "all" else (
        str(int(parameters["year"]) + 1911))
    if any(not day.startswith(year_month) or ("firstDay" in parameters and
            not int(parameters["firstDay"]) <= int(day[-2:]) <= int(parameters["lastDay"])) for day in days):
        raise ValueError("Historical query returned out-of-range rows")
    references = [row[5].get("parameters", {}) for row in rows if isinstance(row[5], dict)]
    records = [(row[0], day, row[3], row[4], row[5]) for row, day in zip(rows, days)]
    identifiers = {tuple(sorted(reference)) for reference in references if isinstance(reference, dict)}
    digests = {hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
               for row in records}
    return {**result, "status": "historical_sample_returned", "rows": len(rows),
            "announcement_start": min(days), "announcement_end": max(days),
            "timestamp_fields": "發言日期+發言時間 (no explicit offset in feed)",
            "weekend_rows": sum(date.fromisoformat(day).weekday() >= 5 for day in days),
            "correction_title_rows": sum(bool(re.search("更正|補充|變更公告|撤回", row[4])) for row in rows),
            "market_name": table.get("marketName"), "distinct_record_hashes": len(digests),
            "record_digest": hashlib.sha256("".join(sorted(digests)).encode()).hexdigest(),
            "detail_id_fields": ";".join(",".join(keys) for keys in sorted(identifiers)),
            "response_completeness": "unverified"}


def request(source, url, parameters=None):
    started = datetime.now(UTC)
    clock = time.monotonic()
    result = {"source": source, "url": url, "request_utc": started.isoformat()}
    try:
        headers = {"User-Agent": "University disclosures feasibility audit/1.0"}
        body = None
        if parameters is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(parameters).encode()
            result["parameters"] = body.decode()
        with urlopen(Request(url, data=body, headers=headers),
                     timeout=12) as response:
            result.update(http_status=response.status, final_url=response.geturl(),
                          content_type=response.headers.get("Content-Type"))
            body = response.read(MAX_BYTES + 1)
        received = datetime.now(UTC)
        if len(body) > MAX_BYTES:
            raise ValueError("The response exceeded the audit size limit")
        result.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest(),
                      receipt_taipei=received.astimezone(TAIPEI).isoformat())
        result.update(history_metrics(body, parameters) if parameters else metrics(body, source))
    except HTTPError as error:
        result.update(status="http_error", http_status=error.code, final_url=error.geturl())
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(status="request_or_schema_error", error=f"{type(error).__name__}: {error}")
    result["seconds"] = round(time.monotonic() - clock, 3)
    return result


def planned_history(month_only=False):
    query_plan = []
    if month_only:
        for period, stock, exchange in MONTHLY:
            year, month = map(int, period.split("-"))
            query_plan.append((dict(source="mops_historical_month", probe_date=period, stock_id=stock,
                                    exchange=exchange),
                               dict(companyId=stock, year=str(year - 1911), month=str(month), firstDay="1",
                                    lastDay=str(calendar.monthrange(year, month)[1]))))
        return query_plan
    correction_samples = [(day, stock, exchange, "correction audit", note)
                          for day, stock, exchange, note in CORRECTIONS]
    for probe_date, stock, exchange, industry, boundary in [*SAMPLE, *correction_samples]:
        day = date.fromisoformat(probe_date)
        query_plan.append((dict(source="mops_historical_day", probe_date=probe_date, stock_id=stock,
                                exchange=exchange, industry=industry, boundary=boundary),
                           dict(companyId=stock, year=str(day.year - 1911), month=str(day.month),
                                firstDay=str(day.day), lastDay=str(day.day))))
    for year, stock, exchange in ANNUAL:
        query_plan.append((dict(source="mops_historical_year", probe_date=year, stock_id=stock, exchange=exchange),
                           dict(companyId=stock, year=str(int(year) - 1911), month="all")))
    return query_plan


def historical_probes(query_plan):
    stop = False
    for metadata, parameters in query_plan:
        if stop:
            yield {**metadata, "status": "not_attempted_after_access_or_service_issue"}
            continue
        time.sleep(1)
        result = request(metadata["source"], HISTORICAL_API, parameters)
        yield {**metadata, **result}
        stop = result["status"] in {"http_error", "historical_application_failure", "request_or_schema_error"}


def save(output, results):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in results for key in row))
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/MOPS_COVERAGE_PROBES.csv")
    parser.add_argument("--add-month-samples", action="store_true", help="Append the predefined month probes")
    args = parser.parse_args()
    if args.add_month_samples:
        with args.output.open(encoding="utf-8-sig", newline="") as file:
            results = list(csv.DictReader(file))
        previous = {(row["source"], row.get("probe_date"), row.get("stock_id")) for row in results}
        plan = [(metadata, query) for metadata, query in planned_history(month_only=True)
                if (metadata["source"], metadata["probe_date"], metadata["stock_id"]) not in previous]
    else:
        results = [request(source, url) for source, url in SOURCES.items()]
        plan = planned_history()
    results.extend(historical_probes(plan))
    save(args.output, results)
    for row in results:
        print(row["source"], row.get("probe_date", ""), row.get("stock_id", ""),
              row["status"], row.get("http_status"), row.get("rows"))
