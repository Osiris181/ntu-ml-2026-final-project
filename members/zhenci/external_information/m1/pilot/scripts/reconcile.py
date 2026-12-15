"""Produce the timing and exact same-key archive reconciliation from actual captures."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from audit import cached, key
from sources import CONFIG, PILOT, PRICES, VERSION, archive_csv, atomic, local_time, now, pick, sha256, write_csv

CAPTURE_COLUMNS = ("prediction_date", "source", "mode", "capture_id", "attempt", "scheduled_taipei",
                   "scheduled_utc", "request_start_utc", "request_start_taipei", "receipt_utc", "receipt_taipei",
                   "http_status", "status", "clock_status", "parser_status", "eligibility",
                   "target_row_count", "returned_tx_dates", "selected_key", "selected_row",
                   "sha256", "size_bytes", "url", "parameters", "headers", "parser_version",
                   "path", "parse_error", "error", "cutoff_utc", "cutoff_taipei", "verification_error")
CAPTURE_COLUMNS += ("prior_regular_date", "scheduled_start_utc", "scheduled_start_taipei",
                    "scheduled_end_utc", "scheduled_end_taipei")


def get_captures(output):
    results = []
    for path in sorted((output / "manifests/captures").glob("*.json")):
        capture = json.loads(path.read_text(encoding="utf-8"))
        if capture["status"] == "downloaded":
            file = Path(capture["path"])
            if not file.is_file() or sha256(file) != capture["sha256"]:
                capture["eligibility"] = "evidence_integrity_failed"
                capture["verification_error"] = "Local capture payload missing or changed"
        results.append(capture)
    return sorted(results, key=lambda r: (r.get("receipt_utc", r["request_start_utc"]), r["capture_id"]))


def exact_compare(live, archive):
    if key(live) != key(archive):
        return {"status": "missing_counterpart", "difference_fields": ""}
    changed = [name for name in PRICES if live[name] != archive[name]]
    return {"status": "field_discrepancy" if changed else "exact_match", "difference_fields": ",".join(changed),
            **{f"{name}_{kind}": value for name in PRICES for kind, value in (
                ("live", live[name]), ("archive", archive[name]),
                ("comparison", "different" if name in changed else "equal"))}}


def compare_captures(captures, output):
    first = {}
    checks = []
    for record in captures:
        day, mode, source = (record[k] for k in ("prediction_date", "mode", "source"))
        if record["eligibility"] not in {"eligible", "diagnostic_only"} or record.get("parser_status") != "valid":
            continue
        row = record["selected_row"]
        first_key = (day, source)
        initial = record["eligibility"] == "eligible" and first_key not in first
        if initial:
            first[first_key] = record
        revision = first_key in first and any(first[first_key]["selected_row"][k] != row[k] for k in PRICES)
        result = {"prediction_date": day, "source": source, "mode": mode, "receipt_taipei": record["receipt_taipei"],
                  "receipt_utc": record["receipt_utc"], "capture_id": record["capture_id"],
                  "selected_key": "|".join(key(row)), "first_eligible_capture": initial,
                  "revision_from_first": revision, "first_observed_eligible_taipei": first.get(first_key, {}).get(
                      "receipt_taipei", ""), "receipt_status": record["eligibility"]}
        archive_status, other, archive_id = "pending_archive", None, ""
        if mode == "diagnostic":
            parse = cached(output, f"data/raw_dated/{day}.csv", f"manifests/raw_dated/{day}.json")
            if parse:
                with parse[0].open("rb") as file:
                    archive_status, other = pick(list(archive_csv(file, f"dated/{day}", [], [])), day, row["delivery_month"])
                archive_id = f"dated/{day}"
        else:
            after = [entry for entry in captures if entry["prediction_date"] == day and entry["mode"] == "archive"
                     and entry["source"] == "dated" and entry["eligibility"] == "archive_only"]
            matches = [entry for entry in after if entry["parser_status"] == "valid"
                       and key(entry["selected_row"]) == key(row)]
            if matches:
                first_archive = matches[0]
                archive_status, other, archive_id = "valid", first_archive["selected_row"], first_archive["capture_id"]
                result["archive_revision_observed"] = any(
                    any(entry["selected_row"][field] != other[field] for field in PRICES) for entry in matches[1:])
            elif after:
                archive_status = after[0]["parser_status"]
        if other is not None and archive_status == "valid":
            result.update(exact_compare(row, other))
        else:
            statuses = {"missing_selected_key": "missing_counterpart", "stale_or_wrong_trade_date": "missing_counterpart",
                        "duplicate_selected_key": "ambiguous_key", "conflicting_selected_key": "ambiguous_key"}
            result["status"] = statuses.get(archive_status, archive_status)
        result["archive_source_id"] = archive_id
        checks.append(result)
    return checks, first


def session_status(captures, checks, first, at):
    sessions = []
    for day in CONFIG["sessions"]:
        morning = [r for r in captures if r["prediction_date"] == day and r["mode"] == "morning"]
        cutoff = local_time(day, CONFIG["cutoff"])
        eligible = first.get((day, "live"))
        if eligible:
            outcome = "observed_eligible"
        elif at < cutoff:
            outcome = "pending"
        elif morning:
            outcome = "attempted_without_eligible_capture"
        else:
            outcome = "missed"
        comparators = [c for c in checks if c["prediction_date"] == day
                       and c["source"] == "live" and c["first_eligible_capture"]]
        sessions.append(dict(prediction_date=day, timing_status=outcome, morning_attempts=len(morning),
                            first_observed_taipei=eligible["receipt_taipei"] if eligible else "",
                            reconciliation_status=comparators[0]["status"] if comparators else "pending"))
    return sessions


def write_report(output, sessions, captures, checks):
    coverage = output / "outputs/M1_HISTORICAL_COVERAGE.csv"
    with coverage.open(encoding="utf-8-sig", newline="") as file:
        historical = list(csv.DictReader(file))
    gate_archive = "verified" if historical and all(
        row["archive_status"] != "archive_download_incomplete" for row in historical) else "failed"
    other = Counter(row["archive_status"] for row in historical)
    gaps = sum(n for status, n in other.items() if status not in {"valid", "scheduled_no_overnight"})
    gate_calendar = "verified" if gaps == 0 else "unverified"
    successes = sum(s["timing_status"] == "observed_eligible" for s in sessions)
    missed = sum(s["timing_status"] in {"missed", "attempted_without_eligible_capture"} for s in sessions)
    exact = sum(s["reconciliation_status"] == "exact_match" for s in sessions)
    reconcile_status = ("verified" if exact == len(sessions) else "failed"
                        if any(s["reconciliation_status"] == "field_discrepancy" for s in sessions) else "pending")
    diagnostics = [r for r in checks if r["mode"] == "diagnostic"]
    lines = [
        "# M1.0 overnight TX futures pilot", "",
        f"Historical archive acquisition and structural coverage were audited on {len(historical):,} stock dates. "
        f"The schedule has five prospective sessions. The collector has {len(captures)} actual request-attempt manifests.", "",
        "| Gate | Status | Observation |", "| --- | --- | --- |",
        f"| 2020–2025 archive acquisition | {gate_archive} | {other['valid']:,} valid selected rows, {other['scheduled_no_overnight']} documented closures, {gaps} other gaps |",
        f"| Session and contract alignment | {gate_calendar} | Official expiry dates, prior regular listing evidence, stock and futures dates audited |",
        f"| Five pre-cutoff observations | {'verified' if successes == 5 else 'failed' if missed else 'pending'} | {successes}/5 eligible, {missed} missed or unsuccessful to date |",
        f"| Same-key morning versus archive | {reconcile_status} | {exact}/5 exact first-capture matches |",
        "| 2020–2025 historical availability and revisions | unverified | No documented historical before-cutoff version evidence |",
        "| Source and redistribution terms | unverified | Official catalog license identified, exact archive/live retention and redistribution scope awaiting confirmation |",
        "", "| Prediction date | Timing | Requests | First eligible receipt Taipei | Archive check |",
        "| --- | --- | ---: | --- | --- |"]
    for s in sessions:
        lines.append(f"| {s['prediction_date']} | {s['timing_status']} | {s['morning_attempts']} | "
                     f"{s['first_observed_taipei'] or '—'} | {s['reconciliation_status']} |")
    lines += ["", f"Diagnostic-only archive comparisons: {dict(Counter(d['status'] for d in diagnostics))}. "
              "Those checks establish parser and field equivalence for the observed examples.",
              "", "Keep the stock-model gate closed while collecting the five prospective sessions "
              "and resolving historical publication and licensing evidence.", "",
              "[Historical audit](M1_HISTORICAL_ARCHIVE_AUDIT.md) · [Availability evidence](M1_AVAILABILITY_EVIDENCE.md) · "
              "[License audit](M1_LICENSE_AUDIT.md) · [Operating instructions](../README.md)"]
    atomic(output / "outputs/M1_PILOT_REPORT.md", lambda f: f.write("\n".join(lines) + "\n"), encoding="utf-8")


def run(output):
    captures = get_captures(output)
    rows = [{key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (list, dict)) else value
             for key, value in capture.items()} for capture in captures]
    write_csv(output / "outputs/M1_PROSPECTIVE_CAPTURE_LOG.csv", rows, CAPTURE_COLUMNS)
    checks, first = compare_captures(captures, output)
    write_csv(output / "outputs/M1_ARCHIVE_LIVE_RECONCILIATION.csv", checks,
              None if checks else ("prediction_date", "source", "capture_id", "status"))
    sessions = session_status(captures, checks, first, now())
    write_csv(output / "outputs/M1_PROSPECTIVE_SESSION_STATUS.csv", sessions)
    write_report(output, sessions, captures, checks)
    print(f"{VERSION}: {len(captures)} actual attempts, {len(checks)} checks, "
          f"{sum(row['timing_status'] == 'observed_eligible' for row in sessions)}/5 eligible")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT)
    run(parser.parse_args().output)
