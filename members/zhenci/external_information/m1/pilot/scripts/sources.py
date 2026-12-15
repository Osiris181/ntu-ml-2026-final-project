"""M1.0 source transport, timestamp evidence, and exact row normalization."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
import tempfile
import time
import zipfile
from http.client import HTTPException
from datetime import date, datetime, time as wall_time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PILOT = Path(__file__).resolve().parents[1]
ROOT = PILOT.parents[4]
CONFIG = json.loads((PILOT / "config/pilot.json").read_text(encoding="utf-8"))
VERSION = CONFIG["version"]
TAIPEI = timezone(timedelta(hours=8), "Asia/Taipei")
UTC = timezone.utc
PRICES = ("open", "high", "low", "close_or_last", "volume")
OFFICIAL_HOSTS = {"www.taifex.com.tw", "openapi.taifex.com.tw", "www.twse.com.tw"}
ALIASES = {
    "trade_date": ("交易日期", "日期", "Date", "TradingDate"),
    "contract": ("契約", "契約代號", "Contract"),
    "delivery_month": ("到期月份(週別)", "到期月份", "ContractMonth(Week)"),
    "session_code": ("交易時段", "TradingSession"),
    "open": ("開盤價", "Open"),
    "high": ("最高價", "High"),
    "low": ("最低價", "Low"),
    "close_or_last": ("收盤價", "最後成交價", "Last", "Close"),
    "volume": ("成交量", "合計成交量", "Volume"),
}


def now() -> datetime:
    return datetime.now(UTC)


def stamp(prefix: str, value: datetime) -> dict:
    if value.utcoffset() is None:
        raise ValueError("Evidence timestamps must have an explicit offset")
    return {prefix + "_utc": value.astimezone(UTC).isoformat(),
            prefix + "_taipei": value.astimezone(TAIPEI).isoformat()}


def local_time(day: str, clock: str) -> datetime:
    return datetime.combine(date.fromisoformat(day), wall_time.fromisoformat(clock), TAIPEI)


def session_bounds(prior: str) -> dict:
    start_clock, end_clock = CONFIG["draft_session_bounds"]
    next_date = (date.fromisoformat(prior) + timedelta(days=1)).isoformat()
    return {**stamp("scheduled_start", local_time(prior, start_clock)),
            **stamp("scheduled_end", local_time(next_date, end_clock))}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic(path: Path, writer, *, encoding=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if encoding else "wb"
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, encoding=encoding, newline="" if encoding else None,
                                     prefix=".m1-", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open(mode, encoding=encoding, newline="" if encoding else None) as file:
            writer(file)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic(path, lambda f: json.dump(value, f, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))

    def write(file):
        output = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        output.writeheader()
        output.writerows(rows)

    atomic(path, write, encoding="utf-8-sig")


def fetch(url: str, parameters: dict, destination: Path, limit: int, *, method="GET",
          deadline: datetime | None = None, log=None, referer=None, retry=True, inspect=None) -> dict:
    """Save one bounded successful response, logging each actual request attempt."""
    from urllib.parse import urlsplit

    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in OFFICIAL_HOSTS:
        raise ValueError("The pilot accepts only the configured public exchange origins")
    if method == "GET" and parameters:
        url += "?" + urlencode(parameters)
    headers = {"User-Agent": "TX-session-summary-course-feasibility/1.0", "Accept-Encoding": "identity"}
    if referer:
        headers["Referer"] = referer
    destination.parent.mkdir(parents=True, exist_ok=True)
    attempts = CONFIG["max_attempts"] if retry else 1
    for attempt in range(1, attempts + 1):
        start = now()
        if deadline and start >= deadline:
            raise TimeoutError("No request was started after the acquisition deadline")
        timeout = CONFIG["timeout_seconds"]
        if deadline:
            timeout = min(timeout, (deadline - start).total_seconds())
        req = Request(url, data=urlencode(parameters).encode() if method == "POST" else None,
                      headers=headers, method=method)
        record = {"url": url, "method": method, "parameters": parameters, "attempt": attempt,
                  "parser_version": VERSION, **stamp("request_start", start)}
        temporary = None
        elapsed_start = time.monotonic()
        try:
            with urlopen(req, timeout=timeout) as response:
                end_url = urlsplit(response.geturl())
                if end_url.scheme != "https" or end_url.hostname not in OFFICIAL_HOSTS:
                    raise ValueError("Unexpected redirect origin for exchange data")
                record["http_status"] = response.status
                record["headers"] = {name: response.headers[name] for name in
                    ("Date", "ETag", "Last-Modified", "Age", "Content-Type", "Content-Length", "Content-Disposition")
                    if name in response.headers}
                length = response.headers.get("Content-Length")
                if length and int(length) > limit:
                    raise ValueError(f"Content-Length exceeds the {limit:,}-byte limit")
                hasher, size = hashlib.sha256(), 0
                with tempfile.NamedTemporaryFile("wb", dir=destination.parent, prefix=".m1-", delete=False) as file:
                    temporary = Path(file.name)
                    while chunk := response.read(65536):
                        size += len(chunk)
                        if size > limit:
                            raise ValueError("Response exceeded its byte budget")
                        hasher.update(chunk)
                        file.write(chunk)
                        if deadline and now() >= deadline and (not length or size < int(length)):
                            raise TimeoutError("Response exceeded acquisition deadline")
                received = now()
                record.update(stamp("receipt", received))
                record.update(size_bytes=size, sha256=hasher.hexdigest(),
                              elapsed_seconds=round(time.monotonic() - elapsed_start, 6))
                if length and size != int(length):
                    raise ValueError("Response body length differs from Content-Length")
                if inspect:
                    record.update(inspect(temporary))
                os.replace(temporary, destination)
                record.update(status="downloaded", path=str(destination))
        except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, HTTPException) as exc:
            if isinstance(exc, HTTPError):
                record["http_status"] = exc.code
                record["headers"] = {name: exc.headers[name] for name in ("Date", "Retry-After") if name in exc.headers}
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}", **stamp("ended", now()))
            if log:
                log(record)
            if (attempt == attempts or (isinstance(exc, HTTPError) and exc.code not in {408, 500, 502, 503, 504})
                    or isinstance(exc, (ValueError, zipfile.BadZipFile))):
                raise
            if deadline and (deadline - now()).total_seconds() <= 1:
                raise
            time.sleep(1)
        else:
            if log:
                log(record)
            return record
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError("Request attempts exhausted")


def zip_members(zip_file: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = zip_file.infolist()
    if not members or sum(info.file_size for info in members) > CONFIG["annual_uncompressed_max_bytes"]:
        raise ValueError("Empty ZIP or uncompressed-size budget exceeded")
    seen = set()
    for item in members:
        name = PurePosixPath(item.filename)
        if (name.is_absolute() or ".." in name.parts or ":" in item.filename or "\\" in item.filename
                or stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1
                or item.filename.casefold() in seen):
            raise ValueError(f"Unsafe ZIP member: {item.filename!r}")
        seen.add(item.filename.casefold())
    csvs = [item for item in members if not item.is_dir() and item.filename.lower().endswith((".csv", ".txt"))]
    if not csvs:
        raise ValueError("ZIP has no CSV or text members")
    return csvs


def validate_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        members = zip_members(zf)
        bad = zf.testzip()
        if bad:
            raise ValueError(f"ZIP CRC failure: {bad}")
        return {"zip_members": [item.filename for item in members],
                "zip_uncompressed_bytes": sum(item.file_size for item in members)}


def as_date(value: str) -> str:
    v = value.strip()
    for form, shape in (("%Y/%m/%d", r"\d{4}/\d{2}/\d{2}"),
                        ("%Y-%m-%d", r"\d{4}-\d{2}-\d{2}"), ("%Y%m%d", r"\d{8}")):
        if not re.fullmatch(shape, v):
            continue
        try:
            return datetime.strptime(v, form).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Invalid trade date {value!r}")


def fields_for(header) -> dict[str, str]:
    result = {}
    for field, choices in ALIASES.items():
        matches = [key for key in header if key.strip() in choices]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one column for {field}: {header}")
        result[field] = matches[0]
    return result


def number(value, field: str) -> str:
    text = str(value).strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", text):
        raise ValueError(f"{field}: malformed or missing numeric value {text!r}")
    try:
        decimal = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"{field}: invalid decimal") from exc
    if (field == "volume" and (decimal < 0 or decimal != decimal.to_integral_value())
            or field != "volume" and decimal <= 0):
        raise ValueError(f"{field}: out of domain")
    exact = format(decimal, "f")
    return exact.rstrip("0").rstrip(".") if "." in exact else exact


def canonical(raw: dict, fields: dict, source_id: str, extras=()) -> dict | None:
    contract = str(raw[fields["contract"]]).strip()
    if contract != "TX":
        return None
    month = str(raw[fields["delivery_month"]]).strip()
    if not re.fullmatch(r"[0-9]{4}(0[1-9]|1[0-2])", month):
        return None
    session = str(raw[fields["session_code"]]).strip()
    raw_hash = hashlib.sha256(json.dumps([raw, list(extras)], ensure_ascii=False, sort_keys=True)
                              .encode("utf-8")).hexdigest()
    row = {"trade_date": as_date(str(raw[fields["trade_date"]])), "contract": contract,
           "delivery_month": month, "session_code": session, "source_id": source_id,
           "raw_record_hash": raw_hash, "availability_status": "unverified", "validation": "valid"}
    reasons = []
    if session not in {"一般", "盤後"}:
        reasons.append("unexpected session code")
    if any(str(v).strip() for v in extras):
        reasons.append("nonempty extra fields")
        row["unexpected_fields"] = json.dumps(extras, ensure_ascii=False)
    for field in PRICES:
        try:
            row[field] = number(raw[fields[field]], field)
        except ValueError as exc:
            row[field] = ""
            reasons.append(str(exc))
    if all(row[key] for key in PRICES[:-1]):
        o, h, l, c = (Decimal(row[key]) for key in PRICES[:-1])
        if not l <= min(o, c) <= max(o, c) <= h:
            reasons.append("OHLC ordering error")
    if reasons:
        row.update(validation="invalid", error="; ".join(reasons))
    return row


def archive_csv(stream, source_id: str, schema: list, issues: list):
    header_lines = stream.peek(2048).splitlines()
    if not header_lines:
        raise ValueError(f"Empty archive CSV {source_id}")
    head = header_lines[0]
    for encoding in ("utf-8-sig", "cp950"):
        try:
            readable = head.decode(encoding)
            delimiter = next(sep for sep in (",", "\t") if len(next(csv.reader([readable], delimiter=sep))) > 5)
            fields_for(next(csv.reader([readable], delimiter=delimiter)))
            break
        except (UnicodeError, ValueError, StopIteration):
            pass
    else:
        raise ValueError(f"No recognized TX CSV header in {source_id}")
    reader = csv.reader(io.TextIOWrapper(stream, encoding=encoding, newline=""), delimiter=delimiter)
    header = next(reader)
    fields = fields_for(header)
    contract_index = header.index(fields["contract"])
    summary = {"source_id": source_id, "encoding": encoding, "delimiter": delimiter,
               "header": json.dumps(header, ensure_ascii=False), "rows": 0, "short_rows": 0,
               "empty_trailing_rows": 0, "nonempty_trailing_rows": 0, "tx_outright_rows": 0,
               "dos_eof_markers": 0}
    schema.append(summary)
    for line, values in enumerate(reader, 2):
        if not any(value.strip() for value in values):
            continue
        if values == ["\x1a"]:
            summary["dos_eof_markers"] += 1
            continue
        if summary["dos_eof_markers"]:
            issues.append({"source_id": source_id, "line": line, "error": "data after DOS EOF marker",
                           "values": values})
        summary["rows"] += 1
        extras = values[len(header):]
        if len(values) < len(header):
            summary["short_rows"] += 1
        elif extras:
            field = "nonempty_trailing_rows" if any(v.strip() for v in extras) else "empty_trailing_rows"
            summary[field] += 1
        if len(values) <= contract_index or values[contract_index].strip() != "TX":
            if extras and any(v.strip() for v in extras):
                issues.append({"source_id": source_id, "line": line, "error": "nonempty trailing fields", "values": extras})
            continue
        if len(values) < len(header):
            issues.append({"source_id": source_id, "line": line, "error": "short TX row", "values": values})
            extras = [*extras, "short row"]
            values += [""] * (len(header) - len(values))
        try:
            row = canonical(dict(zip(header, values)), fields, source_id, extras)
        except ValueError as exc:
            issues.append({"source_id": source_id, "line": line, "error": str(exc), "values": values})
            continue
        if row is not None:
            summary["tx_outright_rows"] += 1
            yield row


def live_rows(path: Path, source_id: str) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8-sig"), parse_int=str, parse_float=str)
    if not isinstance(records, list) or not records:
        raise ValueError("Live response must be a nonempty record array")
    output = []
    for raw in records:
        if not isinstance(raw, dict) or "Contract" not in raw:
            raise ValueError("Unexpected live schema")
        if str(raw["Contract"]).strip() != "TX":
            continue
        row = canonical(raw, fields_for(raw), source_id)
        if row is not None:
            output.append(row)
    return output


def pick(rows: list[dict], day: str, month: str) -> tuple[str, dict | None]:
    candidates = [row for row in rows if (row["trade_date"], row["delivery_month"], row["session_code"])
                  == (day, month, "盤後") and row["contract"] == "TX"]
    if len(candidates) > 1:
        states = {tuple(row[name] for name in (*PRICES, "validation")) for row in candidates}
        return ("duplicate_selected_key" if len(states) == 1 else "conflicting_selected_key"), None
    if not candidates:
        return "missing_selected_key", None
    return ("valid" if candidates[0]["validation"] == "valid" else "invalid_selected_row"), candidates[0]
