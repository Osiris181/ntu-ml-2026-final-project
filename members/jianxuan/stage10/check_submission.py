"""Check one Phase 2 submission against its actual session template.

Uses only the Python standard library and never changes either input file.
The caller must supply the official template for the requested session.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path
import sys


def iso_date(value: str) -> str:
    """Accept only a real calendar date written as YYYY-MM-DD."""
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid session date {value!r}; expected YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"Invalid session date {value!r}; expected YYYY-MM-DD")
    return value


def read_session_csv(path: Path, session_date: str, label: str) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))
    if not rows or rows[0] != ["id", session_date]:
        raise ValueError(f"{label} header must be exactly id,{session_date}")
    body = rows[1:]
    if len(body) != 50:
        raise ValueError(f"{label} must have exactly 50 data rows; got {len(body)}")
    for line, row in enumerate(body, start=2):
        if len(row) != 2:
            raise ValueError(f"{label} line {line} must have exactly 2 columns")
        if not row[0] or row[0].strip() != row[0]:
            raise ValueError(f"{label} line {line} has an empty or padded stock ID")
    ids = [row[0] for row in body]
    if len(set(ids)) != 50:
        raise ValueError(f"{label} contains duplicate stock IDs")
    return body


def check_submission(submission: Path, template: Path, session_date: str) -> None:
    session_date = iso_date(session_date)
    template_rows = read_session_csv(template, session_date, "Template")
    submission_rows = read_session_csv(submission, session_date, "Submission")
    expected_ids = [row[0] for row in template_rows]
    actual_ids = [row[0] for row in submission_rows]
    if actual_ids != expected_ids:
        missing = sorted(set(expected_ids) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_ids))
        if missing or extra:
            raise ValueError(f"Submission IDs differ from template; missing={missing}, extra={extra}")
        raise ValueError("Submission stock ID order differs from template")
    for line, row in enumerate(submission_rows, start=2):
        if row[1] not in {"0", "1"}:
            raise ValueError(f"Submission line {line} prediction must be literal 0 or 1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, help="Submission CSV to check")
    parser.add_argument("--date", required=True, help="Phase 2 session date, YYYY-MM-DD")
    parser.add_argument("--template", required=True, type=Path, help="Actual official session template")
    args = parser.parse_args()
    try:
        check_submission(args.submission, args.template, args.date)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: 50 binary predictions for {args.date} match template IDs and order")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
