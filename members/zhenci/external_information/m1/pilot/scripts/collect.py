"""Capture public TX session summaries with immutable per-attempt evidence."""

import argparse
import json
import os
import sys
import uuid
from datetime import date, datetime
from http.client import HTTPException
from pathlib import Path

from sources import (
    CONFIG, PILOT, archive_csv, fetch, live_rows, local_time, now, pick, session_bounds, sha256, stamp, write_json,
)


def dated_parameters(day):
    formatted = date.fromisoformat(day).strftime("%Y/%m/%d")
    return {"down_type": "1", "commodity_id": "TX", "commodity_id2": "",
            "queryStartDate": formatted, "queryEndDate": formatted}


def eligibility(mode, scheduled, started, received, cutoff, clock_status, parser_status):
    if mode != "morning":
        return "diagnostic_only" if mode == "diagnostic" else "archive_only"
    if any(value.utcoffset() is None for value in (scheduled, started, received, cutoff)):
        raise ValueError("Timestamp offset is required")
    if received < started:
        return "clock_unverified"
    if received >= cutoff or (started - scheduled).total_seconds() > CONFIG["max_execution_delay_seconds"]:
        return "late_execution"
    if started < scheduled:
        return "early_execution"
    if clock_status != "verified":
        return "clock_unverified"
    return "eligible" if parser_status == "valid" else parser_status


def select_response(path, source, day, month, source_id):
    if source == "live":
        rows = live_rows(path, source_id)
    else:
        with path.open("rb") as stream:
            rows = list(archive_csv(stream, source_id, [], []))
    dates = sorted({row["trade_date"] for row in rows})
    status, selected = pick(rows, day, month)
    if day not in dates:
        status = "stale_or_wrong_trade_date"
    return {"returned_tx_dates": dates, "target_row_count": sum(
        (row["trade_date"], row["delivery_month"], row["session_code"]) == (day, month, "盤後")
        for row in rows), "parser_status": status, "selected_row": selected}


def acquire_dated(day: str, output: Path = PILOT):
    data = output / "data/raw_dated" / (day + ".csv")
    manifest_path = output / "manifests/raw_dated" / (day + ".json")
    if manifest_path.exists() and data.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["sha256"] == sha256(data):
            return data, manifest
        raise ValueError(f"Dated cached response hash changed: {data}")

    def inspect(path):
        schema, issues = [], []
        with path.open("rb") as file:
            rows = list(archive_csv(file, day, schema, issues))
        if not rows or any(row["trade_date"] != day for row in rows):
            raise ValueError("Dated file does not contain the expected TX trade date")
        return {"schema": schema, "issue_count": len(issues), "tx_rows": len(rows)}

    def log_attempt(record):
        path = output / "manifests/dated_attempts" / f"{day}-{uuid.uuid4().hex}.json"
        write_json(path, record)

    manifest = fetch(CONFIG["daily_endpoint"], dated_parameters(day), data,
                     CONFIG["live_or_dated_max_bytes"], method="POST", referer=CONFIG["daily_form"],
                     inspect=inspect, log=log_attempt)
    write_json(manifest_path, manifest)
    return data, manifest


def capture(day: str, scheduled_time: str, source: str, mode: str,
            clock_status: str, output: Path = PILOT) -> int:
    scheduled = local_time(day, scheduled_time)
    cutoff = local_time(day, CONFIG["cutoff"])
    record = {"prediction_date": day, "source": source, "mode": mode, "clock_status": clock_status,
              **stamp("scheduled", scheduled), **stamp("cutoff", cutoff)}
    plan = CONFIG["sessions"].get(day)
    if mode != "diagnostic" and not plan:
        raise ValueError("The date is outside the approved five-session pilot")
    if mode == "morning" and scheduled_time not in CONFIG["morning_schedule"]:
        raise ValueError("The planned time is outside the four morning slots")
    if mode == "archive" and (source != "dated" or now() < local_time(day, CONFIG["archive_schedule"])):
        raise ValueError("Archived reconciliation requires the dated source after 16:00")
    month = plan["delivery_month"] if plan else "202612"
    record.update(delivery_month=month, selected_key=[day, "TX", month, "盤後"])
    if plan:
        record.update(prior_regular_date=plan["prior_regular_date"],
                      calendar_source=CONFIG["pilot_calendar_source"],
                      contract_source=CONFIG["contract_specification"], **session_bounds(plan["prior_regular_date"]))
    capture_dir = output / "manifests/captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    slot = f"{day}-{source}-{mode}-{scheduled_time.replace(':', '')}"
    lock = capture_dir / f".{slot}.lock"
    try:
        guard = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        print(f"An existing run holds the slot {slot}", file=sys.stderr)
        return 4
    os.close(guard)
    try:
        if mode != "diagnostic":
            previous = [json.loads(path.read_text(encoding="utf-8"))
                        for path in capture_dir.glob(f"{slot}-*.json")]
            accepted = any(entry.get("parser_status") == "valid" and entry["eligibility"] in {"eligible", "archive_only"}
                           for entry in previous)
            if accepted or (previous and mode == "morning"):
                print(f"Slot {slot} already recorded")
                return 0 if accepted else 2
        suffix = ".json" if source == "live" else ".csv"
        directory = output / ("data/raw_live" if source == "live" else "data/raw_dated")
        source_id = slot + "-" + uuid.uuid4().hex
        destination = directory / (source_id + suffix)
        endpoint = CONFIG["live_endpoint"] if source == "live" else CONFIG["daily_endpoint"]
        parameters = {} if source == "live" else dated_parameters(day)

        def inspect(path):
            try:
                return select_response(path, source, day, month, source_id)
            except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                return {"parser_status": "parse_error", "parse_error": str(exc)}

        def log(attempt):
            row = {**record, **attempt, "capture_id": source_id}
            if row["status"] != "downloaded":
                row["eligibility"] = "request_failed"
            else:
                started = datetime.fromisoformat(row["request_start_utc"])
                received = datetime.fromisoformat(row["receipt_utc"])
                row["eligibility"] = eligibility(mode, scheduled, started, received, cutoff,
                                                 clock_status, row["parser_status"])
            write_json(capture_dir / f"{source_id}-{attempt['attempt']}.json", row)

        # Late requests may be inspected once. They can never become eligible.
        timely = mode == "morning" and now() < cutoff
        result = fetch(endpoint, parameters, destination, CONFIG["live_or_dated_max_bytes"],
                       method="GET" if source == "live" else "POST",
                       referer=None if source == "live" else CONFIG["daily_form"], inspect=inspect,
                       log=log, deadline=cutoff if timely else None, retry=mode != "morning" or timely)
        saved = json.loads((capture_dir / f"{source_id}-{result['attempt']}.json").read_text(encoding="utf-8"))
        print(json.dumps({"manifest": source_id, "status": saved["parser_status"],
                          "eligibility": saved["eligibility"], "dates": saved.get("returned_tx_dates", [])},
                         ensure_ascii=False))
        return 0 if saved["parser_status"] == "valid" and saved["eligibility"] in {
            "eligible", "diagnostic_only", "archive_only"} else 2
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--scheduled-time", required=True)
    parser.add_argument("--source", choices=("live", "dated"), required=True)
    parser.add_argument("--mode", choices=("morning", "diagnostic", "archive"), required=True)
    parser.add_argument("--clock-status", choices=("verified", "unverified", "failed"), default="unverified")
    parser.add_argument("--output", type=Path, default=PILOT)
    arguments = vars(parser.parse_args())
    arguments["day"] = arguments.pop("date")
    try:
        return capture(**arguments)
    except (ValueError, OSError, RuntimeError, HTTPException) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
