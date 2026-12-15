"""Offline reconstruction of the matched frequency and sentiment matrices."""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

import pandas as pd

from corpus import LOCAL, ROOT, TAIPEI, Acquisition, Query, plan, read_json, stable_hash, write_json
from policy.availability import cutoff, utc

sys.path.insert(0, str(ROOT))
from shared.data_loader import KEYS, validate_keys
from shared.features import load_f0_dataset
from shared.submission import load_submission_template

WINDOWS = (1, 3, 5)
COUNT = tuple(f"mops_count_{w}d" for w in WINDOWS)
MISSING = tuple(f"mops_missing_{w}d" for w in WINDOWS)
POS = tuple(f"mops_mean_pos_{w}d" for w in WINDOWS)
NEG = tuple(f"mops_mean_neg_{w}d" for w in WINDOWS)
AVAILABLE = tuple(f"mops_sentiment_available_{w}d" for w in WINDOWS)
FREQUENCY = (*COUNT, *MISSING)
SENTIMENT = (*POS, *NEG, *AVAILABLE)
FEATURE_VERSION = "mops_midnight_v1"


def days(start, end):
    for offset in range((end - start).days + 1):
        yield start + timedelta(days=offset)


def verified_explicit_empties(source):
    probes = pd.read_csv(Path(__file__).resolve().parent / "outputs" / "MOPS_COVERAGE_PROBES.csv",
                         dtype={"stock_id": str, "probe_date": str})
    valid = []
    for row in probes.itertuples(index=False):
        if (row.source != "mops_historical_day" or row.status != "empty_unknown_coverage"
                or row.application_code != 406 or row.probe_date > "2025-12-31"):
            continue
        day = pd.Timestamp(row.probe_date).date()
        year = Query(row.stock_id, day.replace(month=1, day=1), day.replace(month=12, day=31))
        response = source.request(year)
        if response and response["status"] == "returned":
            matches = sum(e["disclosed_taipei"][:10] == day.isoformat() for e in response["events"])
            valid.append({"stock_id": row.stock_id, "date": day.isoformat(), "exchange": row.exchange,
                          "annual_events_on_same_day": matches})
    return valid


def source_snapshot(directory, keys):
    receipt = read_json(directory / "route_check.json")
    if not receipt["passed"]:
        raise ValueError("MOPS year and month checks must agree before coverage may be used")
    source = Acquisition(directory)
    empties = verified_explicit_empties(source)
    explicitly_confirmed = {e["exchange"] for e in empties} == {"TWSE", "TPEx"} and all(
        not e["annual_events_on_same_day"] for e in empties)
    active_from = keys.groupby("stock_id")["date"].min().dt.date.to_dict()
    coverage, events, records, cache_hashes = {}, [], [], {}
    for query in plan():
        cached = source.request(query)
        status = cached["status"] if cached else "not_acquired"
        # Confirmed public application "no matches" is distinct from an empty
        # HTTP result. Require both market calibration and independent issuer
        # activity evidence preceding the range.
        complete = status == "returned" or (
            status == "source_no_match" and explicitly_confirmed
            and query.stock_id in active_from and active_from[query.stock_id] <= query.start
        )
        for day in days(query.start, query.end):
            coverage[query.stock_id, day] = complete
        records.append({"stock_id": query.stock_id, "start": query.start.isoformat(), "end": query.end.isoformat(),
                        "request_id": query.key, "status": status, "complete_range_proxy": complete,
                        "exchange": cached.get("exchange") if cached else None,
                        "rows": cached.get("rows") if cached else None,
                        "expected_count": cached.get("expected_count") if cached else None,
                        "pagination": cached.get("pagination") if cached else None,
                        "response_sha256": cached.get("response_sha256") if cached else None})
        if cached and cached.get("response_sha256"):
            cache_hashes[query.key] = cached["response_sha256"]
            events.extend(cached["events"])
    return coverage, events, records, cache_hashes, {"calibrated": explicitly_confirmed, "checks": empties}


def resolve_events(events):
    indexed = defaultdict(list)
    for event in events:
        indexed[event["event_id"]].append(event)
    selected, unresolved, issues = [], set(), []
    repetitions = 0
    for identity, records in sorted(indexed.items()):
        versions = {}
        for event in sorted(records, key=lambda e: e["retrieval_utc"]):
            fingerprint = (event["disclosed_utc"], event["title_sha256"], event["version_published_utc"])
            versions.setdefault(fingerprint, event)
        repetitions += len(records) - len(versions)
        timestamps = {event["disclosed_utc"] for event in versions.values()}
        if len(timestamps) != 1:
            for event in versions.values():
                unresolved.add((event["stock_id"], datetime.fromisoformat(event["disclosed_taipei"]).date()))
            issues.append({"event_id": identity, "status": "ambiguous_disclosure_time", "versions": len(versions)})
            continue
        ordered = list(versions.values())
        first = ordered[0]
        if len(ordered) > 1:
            known = [event for event in ordered if event["version_published_utc"]]
            if len(known) == len(ordered):
                first = min(known, key=lambda e: utc(datetime.fromisoformat(e["version_published_utc"])))
            else:
                first = {**first, "title": None, "title_version_status": "unresolved_overwrite"}
                issues.append({"event_id": identity, "status": "ambiguous_title_version", "versions": len(versions)})
        if first.get("title_version_status") is None:
            first = {**first, "title_version_status": "statement_proxy" if first["title"] else "missing_title"}
        selected.append({"event_time": None, **first})
    return selected, unresolved, issues, repetitions


def key_table():
    ids = read_json(ROOT / "data" / "info.json")["Top50@Y"]
    history = load_f0_dataset(ROOT / "data/processed/f0.csv")
    original = history.loc[history["date"].between("2020-01-01", "2025-12-31"), KEYS]
    stocks, dates = load_submission_template(ROOT / "sample_submission.csv", ids)
    phase1 = pd.MultiIndex.from_product([stocks, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    result = pd.concat([original, phase1], ignore_index=True)
    validate_keys(result)
    return result


def build_windows(keys, coverage, events, unresolved):
    by_stock_day = defaultdict(list)
    for event in events:
        timestamp = event.get("first_public_utc") or event["disclosed_taipei"]
        public = utc(datetime.fromisoformat(timestamp)).astimezone(TAIPEI)
        by_stock_day[(event["stock_id"], public.date())].append((utc(public), event))
    result, occupied, titles = [], {}, {}
    for row in keys.itertuples(index=False):
        target = row.date.date()
        end = utc(cutoff(target))
        available_days, events_in_window = [], []
        values = {}
        for offset in range(1, max(WINDOWS) + 1):
            source = row.stock_id, target - timedelta(days=offset)
            available_days.append(coverage.get(source, False) and source not in unresolved)
            lower = end - timedelta(days=offset)
            events_in_window.extend(event for key, event in by_stock_day.get(source, []) if lower <= key < end)
            if offset not in WINDOWS:
                continue
            complete = all(available_days)
            values[f"mops_count_{offset}d"] = len(events_in_window) if complete else math.nan
            values[f"mops_missing_{offset}d"] = int(not complete)
            if complete and events_in_window:
                versions = []
                for event in events_in_window:
                    version = event["version_published_utc"]
                    if not event["title"]:
                        versions.append((None, event["title_version_status"]))
                    elif version and utc(datetime.fromisoformat(version)) >= end:
                        versions.append((None, "known_late_title_version"))
                    else:
                        content = event["title_sha256"]
                        titles[content] = event["title"]
                        versions.append((content, "eligible_proxy"))
                occupied[(len(result), offset)] = versions
        result.append(values)
    return pd.concat([keys.reset_index(drop=True), pd.DataFrame(result).loc[:, list(FREQUENCY)]], axis=1), occupied, titles


def append_sentiment(frequency, occupied, outcomes):
    result = frequency.copy()
    statuses = Counter()
    for w, pos, neg, available in zip(WINDOWS, POS, NEG, AVAILABLE):
        result[pos], result[neg], result[available] = math.nan, math.nan, 0
        statuses[w, "incomplete_event_window"] += int(frequency[f"mops_missing_{w}d"].sum())
        statuses[w, "confirmed_no_announcements"] += int(frequency[f"mops_count_{w}d"].eq(0).sum())
    for (idx, width), entries in occupied.items():
        inferred = []
        failures = set()
        for key, status in entries:
            if status != "eligible_proxy":
                failures.add(status)
            elif key not in outcomes:
                failures.add("missing_or_failed_inference")
            else:
                p = outcomes[key]["probabilities"]
                if (set(p) != {"positive", "neutral", "negative"}
                        or not all(math.isfinite(v) and 0 <= v <= 1 for v in p.values())
                        or not math.isclose(sum(p.values()), 1, abs_tol=1e-6)):
                    failures.add("invalid_inference")
                else:
                    inferred.append(p)
        if failures:
            statuses[width, "+".join(sorted(failures))] += 1
            continue
        if len(inferred) != len(entries) or not inferred:
            raise ValueError("Sentiment window has inconsistent title support")
        result.at[idx, f"mops_mean_pos_{width}d"] = sum(p["positive"] for p in inferred) / len(inferred)
        result.at[idx, f"mops_mean_neg_{width}d"] = sum(p["negative"] for p in inferred) / len(inferred)
        result.at[idx, f"mops_sentiment_available_{width}d"] = 1
        statuses[width, "available"] += 1
    pd.testing.assert_frame_equal(result.loc[:, frequency.columns], frequency)
    return result.loc[:, [*frequency.columns, *SENTIMENT]], [
        {"window": w, "status": status, "rows": n} for (w, status), n in sorted(statuses.items())]


def summarize_features(features):
    coverage = []
    for year, group in features.groupby(features["date"].dt.year):
        for width in WINDOWS:
            count = group[f"mops_count_{width}d"]
            coverage.append({"year": int(year), "window_days": width, "keys": len(group),
                             "complete_keys": int(count.notna().sum()), "zero_keys": int(count.eq(0).sum()),
                             "nonzero_keys": int(count.gt(0).sum()), "missing_keys": int(count.isna().sum()),
                             "mean_count_complete": None if not count.notna().any() else float(count.mean())})
    return coverage


def write_csv(path, records):
    if records:
        with path.open("w", encoding="utf-8", newline="") as handle:
            names = list(dict.fromkeys(k for row in records for k in row))
            writer = csv.DictWriter(handle, fieldnames=names)
            writer.writeheader()
            writer.writerows(records)


def build(directory, output, with_sentiment):
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    keys = key_table()
    coverage, snapshot, requests, hashes, empty_check = source_snapshot(directory, keys)
    events, unresolved, issues, repetitions = resolve_events(snapshot)
    freq, occupied, titles = build_windows(keys, coverage, events, unresolved)
    output.mkdir(parents=True)
    freq.to_csv(output / "n1_features.csv", index=False)
    with (output / "normalized_events.jsonl").open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
    write_csv(output / "coverage_manifest.csv", requests)
    write_csv(output / "identity_issues.csv", issues)
    write_csv(output / "window_coverage.csv", summarize_features(freq))
    records = Counter(row["status"] for row in requests)
    write_json(output / "build_manifest.json", {"feature_version": FEATURE_VERSION, "query_status_counts": dict(records),
               "raw_normalized_rows": len(snapshot), "unique_events": len(events), "identical_duplicate_rows": repetitions,
               "distinct_eligible_titles": len(titles), "ambiguous_event_dates": len(unresolved),
               "version_issues": len(issues), "archive_basis": "unverified_statement_time_proxy",
               "title_or_market_fields_retained_locally_only": True, "response_hash_digest": stable_hash(hashes),
               "explicit_empty_query_check": empty_check,
               "complete_collection_pass": not bool(records["not_acquired"]), "feature_seconds": perf_counter()-started})
    print(f"Snapshot {len(events):,} events and {len(freq):,} official keys; {dict(records)}", flush=True)
    if with_sentiment:
        infer_dataset(output, freq, occupied, titles)


def infer_dataset(output, freq, occupied, titles):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "n2_mops"))
    from sentiment import Classifier

    if not titles:
        raise ValueError("No usable titles exist in complete windows")
    classifier = Classifier()
    start = perf_counter()
    outcomes = classifier.infer(list(titles.values()), LOCAL / "sentiment_cache")
    if not outcomes:
        raise ValueError("Checkpoint inference yielded no valid title probabilities")
    result, status = append_sentiment(freq, occupied, outcomes)
    result.to_csv(output / "n2_retrospective_features.csv", index=False)
    write_csv(output / "sentiment_window_status.csv", status)
    diagnostic = []
    for year, group in result.groupby(result["date"].dt.year):
        for w, pos, neg, available in zip(WINDOWS, POS, NEG, AVAILABLE):
            yes = group.loc[group[available].eq(1)]
            row = {"year": year, "window_days": w, "keys": len(group),
                   "sentiment_available": len(yes), "positive_mean": yes[pos].mean(), "negative_mean": yes[neg].mean()}
            for field, prefix in ((pos, "positive"), (neg, "negative")):
                row.update({f"{prefix}_p{p}": yes[field].quantile(p / 100) for p in (10, 50, 90)})
            diagnostic.append(row)
    pd.DataFrame(diagnostic).to_csv(output / "sentiment_coverage_by_year.csv", index=False)
    write_json(output / "sentiment_manifest.json", {
        "signature": classifier.signature, "hashes": classifier.hashes, "dependencies": classifier.versions,
        "titles": len(titles), "successes": len(outcomes), "failures": len(titles) - len(outcomes),
        "truncated": sum(row["truncated"] for row in outcomes.values()), "seconds": perf_counter()-start,
        "point_in_time": False})


def warm_cache(directory):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "n2_mops"))
    from sentiment import Classifier

    keys = key_table()
    coverage, snapshot, _, _, _ = source_snapshot(directory, keys)
    events, unresolved, _, _ = resolve_events(snapshot)
    _, _, titles = build_windows(keys, coverage, events, unresolved)
    if titles:
        start = perf_counter()
        classifier = Classifier()
        outcomes = classifier.infer(list(titles.values()), LOCAL / "sentiment_cache")
        print(f"Cached {len(outcomes):,}/{len(titles):,} eligible titles in {perf_counter()-start:.1f}s", flush=True)


def resume_sentiment(directory, output):
    if (output / "n2_retrospective_features.csv").exists():
        raise FileExistsError("N2 feature block is already materialized")
    keys = key_table()
    coverage, snapshot, _, hashes, empty_check = source_snapshot(directory, keys)
    manifest = read_json(output / "build_manifest.json")
    if (stable_hash(hashes) != manifest["response_hash_digest"]
            or empty_check != manifest["explicit_empty_query_check"]):
        raise ValueError("The corpus changed after the N1 features were frozen")
    events, unresolved, _, _ = resolve_events(snapshot)
    freq, occupied, titles = build_windows(keys, coverage, events, unresolved)
    frozen = pd.read_csv(output / "n1_features.csv", dtype={"stock_id": str}, parse_dates=["date"])
    pd.testing.assert_frame_equal(freq, frozen)
    infer_dataset(output, freq, occupied, titles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=LOCAL / "corpus_v1")
    parser.add_argument("--output", type=Path, default=LOCAL / "features_v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sentiment", action="store_true")
    mode.add_argument("--warm-cache", action="store_true", help="Infer titles for currently cached complete windows only")
    mode.add_argument("--resume-sentiment", action="store_true", help="Append sentiment to a verified frozen N1 matrix")
    args = parser.parse_args()
    if args.warm_cache:
        warm_cache(args.directory)
    elif args.resume_sentiment:
        resume_sentiment(args.directory, args.output)
    else:
        build(args.directory, args.output, args.sentiment)
