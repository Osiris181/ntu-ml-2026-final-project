"""One-shot, version-bound audit of the preceding TX exchange session."""

import argparse
import csv
import hashlib
import json
import math
import sys
import uuid
from bisect import bisect_left
from datetime import UTC, date, datetime
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "m1/pilot"
sys.path.extend([str(HERE.parent), str(PILOT / "scripts")])

from audit import BOUNDARY, cached, month_for, read_historical
from calendar_data import read_expirations
from collect import dated_parameters, select_response
from policy.availability import Evidence, TAIPEI, availability, cutoff, utc, validate_run
from sources import CONFIG, PRICES, archive_csv, fetch, pick, session_bounds, sha256, write_json

LOCAL = HERE / "local"
HISTORICAL = PILOT / "outputs/M1_HISTORICAL_COVERAGE.csv"
CALENDAR_2026 = ("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27",
                 "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04")
FEATURES = ("tx_lag_overnight_return", "tx_lag_overnight_range", "tx_lag_overnight_volume_log1p")


def preceding(target, regular_days):
    position = bisect_left(regular_days, target)
    return regular_days[position - 1] if position else None


def historical_calendar():
    with HISTORICAL.open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["trade_date"]: r for r in csv.DictReader(stream)}
    if len(rows) != 1459 or any(r["calendar_mismatch"] != "False" for r in rows.values()):
        raise ValueError("The verified stock/TX regular calendar audit is incomplete")
    return rows, sorted({"2019-12-30", BOUNDARY, *rows})


def plan(target, calendar, month):
    if target not in calendar:
        raise ValueError(f"No verified target exchange session in scope for {target}")
    lag = preceding(target, calendar)
    prior = preceding(lag, calendar) if lag else None
    if not prior or not month:
        raise ValueError(f"Missing authoritative preceding-session or contract evidence for {target}")
    return {"target_date": target, "trade_date": lag, "selection_regular_date": prior,
            "delivery_month": month, "calendar_day_age": (date.fromisoformat(target) - date.fromisoformat(lag)).days,
            "canonical_id": f"{lag}|TX|{month}|盤後", **session_bounds(prior)}


def verified_plan(target):
    if target in CALENDAR_2026:
        calendar = CALENDAR_2026
        # The November contract had already expired. The Nov 24 and 27 dated
        # exchange reports list December TX, which remains nearest through this scope.
        return plan(target, calendar, "202612")
    _, calendar = historical_calendar()
    lag = preceding(target, calendar)
    prior = preceding(lag, calendar) if lag else None
    return plan(target, calendar, month_for(prior, read_expirations(PILOT)) if prior else None)


def version(row):
    fields = [row[name] for name in ("trade_date", "contract", "delivery_month", "session_code", *PRICES)]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def features(row, status):
    if row is None or status != "known_eligible":
        return dict.fromkeys(FEATURES) | {"tx_lag_overnight_missing": 1}
    o, h, low, close, volume = (Decimal(row[field]) for field in PRICES)
    return dict(zip(FEATURES, (float((close - o) / o), float((h - low) / o), math.log1p(int(volume))))) | {
        "tx_lag_overnight_missing": 0}


def probe_report(selection, source, output, deadline=None):
    target, day, month = (selection[k] for k in ("target_date", "trade_date", "delivery_month"))
    stem = f"{target}-{source}-{uuid.uuid4().hex}"
    file = output / "raw" / (stem + (".csv" if source == "dated" else ".json"))
    official_dated = source == "dated"

    def inspect(path):
        try:
            return select_response(path, source, day, month, stem)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return {"parser_status": "parse_error", "selected_row": None,
                    "parse_error": f"{type(exc).__name__}: {exc}"}

    return fetch(
        CONFIG["daily_endpoint"] if official_dated else CONFIG["live_endpoint"],
        dated_parameters(day) if official_dated else {}, file, CONFIG["live_or_dated_max_bytes"],
        method="POST" if official_dated else "GET", referer=CONFIG["daily_form"] if official_dated else None,
        deadline=deadline, inspect=inspect,
        log=lambda attempt: write_json(output / "attempts" / f"{stem}-{attempt['attempt']}.json", attempt),
    )


def trusted_observations(selection, output):
    """Use only local pre-midnight manifests paired to their intact response bytes."""
    for path in sorted((output / "manifests").glob(f"{selection['target_date']}-observe-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["availability_status"] != "known_eligible" or record["canonical_id"] != selection["canonical_id"]:
            continue
        receipt = record["receipt"]
        raw = Path(receipt["path"])
        if raw.is_file() and sha256(raw) == receipt["sha256"]:
            normalized = select_response(raw, record["source"], selection["trade_date"],
                                         selection["delivery_month"], receipt["selected_row"]["source_id"])
            if normalized["parser_status"] != "valid" or version(normalized["selected_row"]) != record["version_hash"]:
                continue
            proof = Evidence(record["canonical_id"], record["version_hash"],
                             datetime.fromisoformat(receipt["receipt_utc"]), record["evidence_source"])
            if resolved_status(selection, "valid", normalized["selected_row"], proof) == "known_eligible":
                yield proof, {**receipt, **normalized}


def resolved_status(selection, parser_status, row, observed):
    if parser_status == "valid" and row is not None:
        expected = selection["canonical_id"]
        actual = "|".join(row[field] for field in ("trade_date", "contract", "delivery_month", "session_code"))
        if expected != actual:
            return "invalid_record"
        return availability(date.fromisoformat(selection["target_date"]), expected, version(row),
                            datetime.fromisoformat(selection["scheduled_end_utc"]), observed)
    if parser_status in {"missing_selected_key", "stale_or_wrong_trade_date"}:
        return "incomplete_source_coverage"
    return "invalid_record"


def cached_row(selection):
    day, month = selection["trade_date"], selection["delivery_month"]
    found = cached(PILOT, f"data/raw_dated/{day}.csv", f"manifests/raw_dated/{day}.json")
    if found:
        path, receipt = found
        return {**receipt, **select_response(path, "dated", day, month, f"prior-pilot/{day}")}
    rows, _, _, archives, _ = read_historical(PILOT)
    archive = archives.get(int(day[:4]), {})
    status, selected = pick(rows, day, month)
    return {**archive, "parser_status": status, "selected_row": selected}


def current_time():
    return datetime.now(UTC)


def run(target, mode, source, output, fixture=None, clock_verified=False):
    day = date.fromisoformat(target)
    run_at = current_time()
    validate_run(day, run_at, mode)
    if fixture and (mode != "replay" or source == "cache"):
        raise ValueError("Fixture input requires offline replay and a dated or live response schema")
    if source == "cache" and mode != "replay":
        raise ValueError("The historical archive cache is available only in replay mode")
    selection = verified_plan(target)
    receipt = {}
    effective_source = source
    evidence = None
    evidence_source = None
    try:
        candidates = list(trusted_observations(selection, output)) if not fixture else []
        first = min(candidates, key=lambda item: utc(item[0].available_at), default=None)
        if fixture:
            receipt = select_response(fixture, source, selection["trade_date"],
                                      selection["delivery_month"], "offline-fixture")
        elif mode == "live" and first:
            evidence, receipt = first
            effective_source = "retained_verified_observation"
        elif source == "cache":
            receipt = cached_row(selection)
        else:
            receipt = probe_report(selection, source, output, utc(cutoff(day)) if mode == "observe" else None)
        row = receipt["selected_row"]
        if row and not fixture:
            if mode == "observe" and clock_verified:
                evidence_source = f"manual verified-clock receipt from official {source} route"
                evidence = Evidence(selection["canonical_id"], version(row),
                                    datetime.fromisoformat(receipt["receipt_utc"]), evidence_source)
            same_version = [proof for proof, _ in candidates if proof.version_hash == version(row)]
            if evidence:
                same_version.append(evidence)
            if same_version:
                evidence = min(same_version, key=lambda proof: utc(proof.available_at))
                evidence_source = evidence.source
        status = resolved_status(selection, receipt["parser_status"], row, evidence)
    except (OSError, RuntimeError, HTTPException) as exc:
        receipt, row, status = {"error": f"{type(exc).__name__}: {exc}"}, None, "acquisition_failure"
    if mode == "live":
        validate_run(day, current_time(), mode)
    audit = {**selection, "mode": mode, "source": source, "effective_source": effective_source,
             "run_utc": run_at.isoformat(),
             "cutoff_taipei": cutoff(day).isoformat(), "cutoff_utc": utc(cutoff(day)).isoformat(),
             "timezone": TAIPEI.key, "availability_status": status,
             "documented_publication_time": None, "evidence_source": evidence_source,
             "observed_public_utc": utc(evidence.available_at).isoformat() if evidence else None,
             "version_hash": version(row) if row else None, "receipt": receipt, "features": features(row, status)}
    path = output / "manifests" / f"{target}-{mode}-{uuid.uuid4().hex}.json"
    write_json(path, audit)
    print(json.dumps({k: audit[k] for k in ("target_date", "canonical_id", "availability_status", "features")},
                     ensure_ascii=False))
    print(path)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--mode", choices=("live", "replay", "observe"), required=True)
    parser.add_argument("--source", choices=("dated", "live", "cache"), default="dated")
    parser.add_argument("--fixture", type=Path, help="Offline CSV or JSON using the specified source schema")
    parser.add_argument("--clock-verified", action="store_true",
                        help="Attest the machine clock was independently verified before an observe run")
    parser.add_argument("--output", type=Path, default=LOCAL)
    args = parser.parse_args()
    try:
        run(args.target, args.mode, args.source, args.output, args.fixture, args.clock_verified)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
