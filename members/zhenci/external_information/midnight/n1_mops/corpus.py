"""Versioned MOPS issuer-date corpus, with separate request and coverage evidence."""

import argparse
import calendar
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parent))
from policy.availability import TAIPEI

LOCAL = HERE / "local"
ENDPOINT = "https://mops.twse.com.tw/mops/api/t05st01"
VERSION = "mops_issuer_history_v1"
SPACING = 1.0
MAX_BODY = 2_000_000
SOURCE_MARKETS = {"sii": "TWSE", "otc": "TPEx", "L": "TWSE", "O": "TPEx"}
DISPLAY_MARKETS = {"上市公司": "TWSE", "上櫃公司": "TPEx", "上市": "TWSE", "上櫃": "TPEx"}
CORRECTION = "更正|補充|變更公告|撤回|重行公告"


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as opened:
        temp = Path(opened.name)
        json.dump(value, opened, ensure_ascii=False, allow_nan=False)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Query:
    stock_id: str
    start: date
    end: date  # inclusive

    @property
    def key(self):
        return f"{self.stock_id}_{self.start}_{self.end}"

    def parameters(self):
        if self.start.year != self.end.year:
            raise ValueError("A MOPS query cannot cross ROC years")
        args = {"companyId": self.stock_id, "year": str(self.start.year - 1911)}
        if (self.start.month, self.start.day, self.end.month, self.end.day) == (1, 1, 12, 31):
            return {**args, "month": "all", "firstDay": "", "lastDay": ""}
        if self.start.month != self.end.month:
            raise ValueError("Partial queries must stay within one month")
        return {**args, "month": str(self.start.month),
                "firstDay": str(self.start.day), "lastDay": str(self.end.day)}


def source_day(raw):
    raw = raw.strip()
    if re.fullmatch(r"(?:[0-9]{3}|[0-9]{4})[-/][0-9]{1,2}[-/][0-9]{1,2}", raw):
        parts = re.split("[-/]", raw)
    elif re.fullmatch(r"[0-9]{7,8}", raw):
        parts = [raw[:-4], raw[-4:-2], raw[-2:]]
    else:
        raise ValueError(f"Invalid disclosure date {raw!r}")
    year, month, day = map(int, parts)
    return date(year + (1911 if len(parts[0]) == 3 else 0), month, day)


def source_time(day, raw):
    raw = raw.strip()
    if re.fullmatch(r"[0-9]{6}", raw):
        raw = f"{raw[:2]}:{raw[2:4]}:{raw[4:]}"
    if not re.fullmatch(r"[0-9]{2}:[0-9]{2}:[0-9]{2}", raw):
        raise ValueError(f"Invalid disclosure time {raw!r}")
    return datetime.fromisoformat(f"{day.isoformat()}T{raw}").replace(tzinfo=TAIPEI)


def event_from_row(row, stock_id, mapping, request_key, receipt):
    issuer, _, raw_date, raw_time, title, detail = row
    if str(issuer) != stock_id or not isinstance(detail, dict) or not isinstance(title, str):
        raise ValueError("Incorrect issuer or malformed row")
    params = detail["parameters"]
    raw_market, p_issuer, raw_entry, serial = (str(params[key]).strip() for key in
                                             ("marketKind", "companyId", "enterDate", "serialNumber"))
    if p_issuer != stock_id or not serial:
        raise ValueError("Invalid MOPS detail identity")
    market = SOURCE_MARKETS.get(raw_market)
    if market is None:
        # The form's issuer-level market is only a fallback when the detail
        # record makes the same, documented market designation.
        market = DISPLAY_MARKETS.get(raw_market)
    if market is None:
        raise ValueError(f"Unknown detail market value {raw_market!r}; issuer query market {mapping!r}")
    day = source_day(raw_date)
    disclosure = source_time(day, raw_time)
    identity = [market, stock_id, source_day(raw_entry).isoformat(), serial]
    title = unicodedata.normalize("NFC", title).strip()
    return {"event_id": "|".join(identity), "stock_id": stock_id, "exchange": market, "source": ENDPOINT,
            "raw_date": raw_date, "raw_time": raw_time, "raw_entry_date": raw_entry,
            "disclosed_taipei": disclosure.isoformat(), "disclosed_utc": disclosure.astimezone(UTC).isoformat(),
            "raw_market_kind": raw_market, "source_timezone": TAIPEI.key, "publication_basis": "statement_time_proxy",
            "first_public_utc": None, "version_published_utc": None, "title": title,
            "title_sha256": hashlib.sha256(title.encode()).hexdigest(), "correction_notice": bool(re.search(CORRECTION, title)),
            "request_id": request_key, "retrieval_utc": receipt}


def parse(payload, query, receipt):
    code = payload.get("code")
    result = payload.get("result")
    metadata = {"app_code": code, "message": payload.get("message"), "expected_count": None,
                "pagination": "none_advertised", "events": [], "issues": []}
    if code == 406 and payload.get("message") == "查無相符資料" and result in (None, {}):
        return {**metadata, "status": "source_no_match", "rows": 0}
    if code != 200 or not isinstance(result, dict) or str(result.get("companyId")) != query.stock_id:
        return {**metadata, "status": "acquisition_failure"}
    rows = result.get("data")
    if not isinstance(rows, list):
        return {**metadata, "status": "invalid_schema"}
    expected = result.get("totalCount", payload.get("totalCount"))
    next_page = result.get("hasMore") or result.get("nextPage") or payload.get("hasMore") or payload.get("nextPage")
    truncated = bool(next_page) or (expected is not None and str(expected) != str(len(rows)))
    exchange = DISPLAY_MARKETS.get(result.get("marketName"))
    if exchange is None:
        metadata["issues"].append({"reason": "unrecognized_query_market", "value": result.get("marketName")})
    for idx, row in enumerate(rows):
        try:
            event = event_from_row(row, query.stock_id, exchange, query.key, receipt)
            day = source_day(event["raw_date"])
            if not query.start <= day <= query.end:
                raise ValueError("Disclosure outside requested range")
            metadata["events"].append(event)
        except (TypeError, KeyError, ValueError, AttributeError) as exc:
            metadata["issues"].append({"row": idx, "reason": str(exc)})
    return {**metadata, "rows": len(rows), "exchange": exchange, "expected_count": expected,
            "pagination": "unresolved" if truncated else "single_response",
            "status": "incomplete_pagination" if truncated else
            "invalid_rows" if metadata["issues"] else ("returned" if rows else "empty_unverified")}


def load_universes():
    user = read_json(ROOT / "data" / "info.json")
    lookup = (user["Top100@Y"], user["Top50@Y"])
    if tuple(map(len, lookup)) != (100, 50) or any(
        len(set(ids)) != len(ids) or any(not isinstance(i, str) for i in ids) for ids in lookup
    ) or not set(lookup[1]).issubset(lookup[0]):
        raise ValueError("Unexpected official issuer universes")
    return tuple(tuple(sorted(ids)) for ids in lookup)


def plan():
    universe, targets = load_universes()
    for stock in universe:
        yield Query(stock, date(2019, 12, 28), date(2019, 12, 31))
        for year in range(2020, 2026):
            yield Query(stock, date(year, 1, 1), date(year, 12, 31))
        if stock in targets:
            yield Query(stock, date(2026, 5, 27), date(2026, 5, 31))
            for month in range(6, 10):
                yield Query(stock, date(2026, month, 1), date(2026, month, calendar.monthrange(2026, month)[1]))


class Acquisition:
    def __init__(self, directory):
        self.directory = directory
        self.next_request = 0

    def request(self, query, fetch=False):
        dest = self.directory / "requests" / f"{query.key}.json"
        if dest.is_file():
            saved = read_json(dest)
            if saved["version"] != VERSION or saved["parameters"] != query.parameters():
                raise ValueError("Existing MOPS cache has a different query or parser version")
            return saved
        if not fetch:
            return None
        errors = []
        for i in range(2):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            started_at, start = datetime.now(UTC).isoformat(), time.monotonic()
            self.next_request = start + SPACING
            state = {"version": VERSION, "source": ENDPOINT, "request_id": query.key,
                     "stock_id": query.stock_id, "start": query.start.isoformat(), "end": query.end.isoformat(),
                     "parameters": query.parameters(), "request_utc": started_at, "http_status": None,
                     "attempt": i + 1, "events": []}
            try:
                request = Request(ENDPOINT, data=json.dumps(query.parameters()).encode(),
                                  headers={"Content-Type": "application/json", "Accept": "application/json",
                                           "User-Agent": "University disclosures research/1.0"})
                with urlopen(request, timeout=15) as response:
                    state["http_status"] = response.status
                    if response.geturl() != ENDPOINT:
                        raise OSError("Historical endpoint redirected unexpectedly")
                    body = response.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    raise ValueError("Response exceeded the 2 MB query limit")
                state.update(receipt_utc=datetime.now(UTC).isoformat(), response_bytes=len(body),
                             response_sha256=hashlib.sha256(body).hexdigest())
                state.update(parse(json.loads(body), query, state["receipt_utc"]))
            except HTTPError as exc:
                state.update(http_status=exc.code, status="http_error", error=str(exc),
                             retry_after=exc.headers.get("Retry-After"))
            except OSError as exc:
                state.update(status="request_error", error=str(exc))
            except (TypeError, ValueError, AttributeError) as exc:
                state.update(status="invalid_response", error=str(exc))
            state["seconds"] = time.monotonic() - start
            write_json(self.directory / "attempts" / f"{query.key}_{time.time_ns()}.json",
                       {key: value for key, value in state.items() if key != "events"})
            retry = state["status"] == "request_error" or state["http_status"] in {408, 500, 502, 503, 504}
            if not retry:
                break
            errors.append(state.get("error", state["status"]))
            self.next_request = time.monotonic() + 2.0
        state["retry_errors"] = errors
        # Keep normalized title text in the ignored research cache only.
        if state["http_status"] not in {401, 403, 429} and not retry:
            write_json(dest, state)
        return state


def check_route(acquisition):
    results = []
    for stock in ("2330", "8069"):
        whole = Query(stock, date(2020, 1, 1), date(2020, 12, 31))
        subset = Query(stock, date(2020, 1, 1), date(2020, 1, 31))
        annual = acquisition.request(whole, True)
        january = acquisition.request(subset, True)
        first = {(e["event_id"], e["title_sha256"]) for e in annual["events"] if "2020-01-" in e["disclosed_taipei"]}
        second = {(e["event_id"], e["title_sha256"]) for e in january["events"]}
        results.append({"stock_id": stock, "annual_status": annual["status"], "january_status": january["status"],
                        "annual_rows": annual.get("rows"), "january_rows": january.get("rows"),
                        "January_event_and_title_match": bool(first and first == second),
                        "exchange": annual.get("exchange")})
    valid = all(row["January_event_and_title_match"] and row["annual_status"] == "returned"
                and row["january_status"] == "returned" for row in results)
    write_json(acquisition.directory / "route_check.json", {"passed": valid, "checks": results})
    print(json.dumps(results, ensure_ascii=True), flush=True)
    if not valid:
        raise ValueError("MOPS annual and date-range checks did not reconcile")


def collect(directory, limit, check_only=False):
    acquisition = Acquisition(directory)
    check_route(acquisition)
    if check_only:
        return
    newly_requested = 0
    failures = 0
    for query in plan():
        if acquisition.request(query) is not None:
            continue
        if limit is not None and newly_requested >= limit:
            break
        result = acquisition.request(query, True)
        newly_requested += 1
        ok = result["status"] in {"returned", "source_no_match"}
        failures = 0 if ok else failures + 1
        if newly_requested % 25 == 0 or not ok:
            print(f"new={newly_requested} {query.key} {result['status']}", flush=True)
        if result["http_status"] in {401, 403, 429} or failures >= 3:
            print("Stopped after access response or repeated source/schema failures", flush=True)
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=LOCAL / "corpus_v1")
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    collect(args.directory, args.max_new, args.check_only)
