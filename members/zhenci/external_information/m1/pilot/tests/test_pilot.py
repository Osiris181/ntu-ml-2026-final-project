import io
import json
import sys
import tempfile
import unittest
import zipfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit import coverage, month_for, session_bounds
from collect import capture, eligibility, select_response
from reconcile import compare_captures, exact_compare, session_status
from sources import CONFIG, archive_csv, canonical, fields_for, local_time, number, pick, stamp, validate_zip

DAY = "2026-11-30"
HEADER = "交易日期,契約,到期月份(週別),交易時段,開盤價,最高價,最低價,收盤價,成交量"


def raw(day=DAY, month="202612", session="盤後", close="100.0"):
    return {"Date": day, "Contract": "TX", "ContractMonth(Week)": month, "TradingSession": session,
            "Open": "100", "High": "102", "Low": "99", "Last": close, "Volume": "1,000"}


def row(*args, **kwargs):
    value = raw(*args, **kwargs)
    return canonical(value, fields_for(value), "test")


def parse_csv(text, encoding="cp950"):
    schema, issues = [], []
    buffer = io.BufferedReader(io.BytesIO(text.encode(encoding)))
    return list(archive_csv(buffer, "fixture", schema, issues)), schema, issues


class M1Tests(unittest.TestCase):
    def test_cp950_and_empty_trailing_column(self):
        valid, schema, issues = parse_csv(HEADER + "\n2026/11/30,TX,202612,盤後,100,102,99,100,1000,\n\x1a\n")
        self.assertEqual(schema[0]["encoding"], "cp950")
        self.assertEqual((schema[0]["empty_trailing_rows"], schema[0]["dos_eof_markers"]), (1, 1))
        self.assertFalse(issues)
        self.assertEqual(exact_compare(row(), valid[0])["status"], "exact_match")

    def test_nonempty_trailing_and_alternate_header(self):
        data = HEADER.replace("收盤價", "最後成交價").replace("成交量", "合計成交量")
        parsed, schema, _ = parse_csv(data + "\n20261130,TX,202612,盤後,100,102,99,100,0,extra\n", "utf-8-sig")
        self.assertEqual(parsed[0]["volume"], "0")
        self.assertEqual(parsed[0]["validation"], "invalid")
        self.assertEqual(schema[0]["nonempty_trailing_rows"], 1)
        self.assertIn("extra", parsed[0]["unexpected_fields"])

    def test_zip_crc_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("daily.csv", b"exampledata")
            self.assertEqual(validate_zip(path)["zip_members"], ["daily.csv"])
            path.write_bytes(path.read_bytes().replace(b"exampledata", b"badfiledata"))
            with self.assertRaises(ValueError):
                validate_zip(path)
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("../escaped.csv", "data")
            with self.assertRaises(ValueError):
                validate_zip(path)

    def test_monthly_and_spread_rules(self):
        self.assertIsNone(row(month="202612W1"))
        self.assertIsNone(row(month="202612/202701"))
        self.assertEqual(pick([row(month="202701"), row(session="一般")], DAY, "202612"),
                         ("missing_selected_key", None))

    def test_expiration_exception_and_no_fallback(self):
        expiries = {"202601": "2026-01-22", "202602": "2026-02-18"}
        self.assertEqual(month_for("2026-01-21", expiries), "202601")
        self.assertEqual(month_for("2026-01-22", expiries), "202602")
        self.assertEqual(pick([row(month="202602")], DAY, "202601")[0], "missing_selected_key")

    def test_monday_and_year_boundary(self):
        bounds = session_bounds("2026-11-27")
        self.assertIn("2026-11-27T15:00", bounds["scheduled_start_taipei"])
        self.assertIn("2026-11-28T05:00", bounds["scheduled_end_taipei"])
        boundary = row("2019-12-31", "202001", "一般")
        new_day = "2020-01-02"
        regular, overnight = row(new_day, "202001", "一般"), row(new_day, "202001", "盤後")
        rows, extra = coverage({new_day: 100}, {new_day: 50}, [regular, overnight], [boundary],
                               {"202001": "2020-01-15"}, {2020: {"status": "complete"}}, {})
        self.assertFalse(extra)
        self.assertEqual((rows[0]["prior_regular_date"], rows[0]["archive_status"]), ("2019-12-31", "valid"))
        self.assertEqual(rows[0]["historical_pre_cutoff_status"], "unverified")

    def test_scheduled_no_overnight(self):
        day = "2020-01-02"
        rows, _ = coverage({day: 100}, {day: 50}, [row(day, "202001", "一般")],
                           [row("2019-12-31", "202001", "一般")],
                           {"202001": "2020-01-15"}, {2020: {"status": "complete"}}, {day: "fixture closure"})
        self.assertEqual(rows[0]["archive_status"], "scheduled_no_overnight")

    def test_duplicates_and_numeric_validation(self):
        self.assertEqual(pick([row(), row()], DAY, "202612")[0], "duplicate_selected_key")
        self.assertEqual(pick([row(), row(close="101")], DAY, "202612")[0], "conflicting_selected_key")
        self.assertEqual(pick([row(close="-")], DAY, "202612")[0], "invalid_selected_row")
        self.assertEqual(pick([row(close="103")], DAY, "202612")[0], "invalid_selected_row")
        with self.assertRaises(ValueError):
            number("1.1", "volume")
        with self.assertRaises(ValueError):
            number("12,00", "volume")
        self.assertEqual(number("1.123456789012345678901234567890123", "open"),
                         "1.123456789012345678901234567890123")

    def test_stale_and_wrong_live_month(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(json.dumps([raw("2026-11-27")]), encoding="utf-8")
            self.assertEqual(select_response(path, "live", DAY, "202612", "a")["parser_status"], "stale_or_wrong_trade_date")
            path.write_text(json.dumps([raw(month="202701")]), encoding="utf-8")
            self.assertEqual(select_response(path, "live", DAY, "202612", "b")["parser_status"], "missing_selected_key")

    def test_cutoff_completion_clock_and_late_execution(self):
        scheduled = local_time(DAY, "08:25")
        cutoff = local_time(DAY, "08:30")
        for received in (cutoff, cutoff + timedelta(microseconds=1)):
            self.assertEqual(eligibility("morning", scheduled, scheduled, received, cutoff, "verified", "valid"),
                             "late_execution")
        self.assertEqual(eligibility("morning", scheduled, scheduled + timedelta(minutes=2),
                                     cutoff - timedelta(seconds=1), cutoff, "verified", "valid"), "late_execution")
        self.assertEqual(eligibility("morning", scheduled, scheduled, cutoff - timedelta(seconds=1),
                                     cutoff, "failed", "valid"), "clock_unverified")
        self.assertEqual(eligibility("morning", scheduled, scheduled, cutoff - timedelta(seconds=1),
                                     cutoff, "verified", "valid"), "eligible")
        with self.assertRaises(ValueError):
            stamp("naive", cutoff.replace(tzinfo=None))
        self.assertIn("T00:30:00+00:00", stamp("cutoff", cutoff)["cutoff_utc"])

    def test_first_capture_and_later_revision(self):
        def stored(identifier, hour, value, mode="morning", source="live"):
            return {"prediction_date": DAY, "mode": mode, "source": source, "parser_status": "valid",
                    "capture_id": identifier, "eligibility": "eligible" if mode == "morning" else "archive_only",
                    "selected_row": row(close=value), **stamp("receipt", local_time(DAY, hour))}
        input_rows = [stored("first", "07:30", "100"), stored("later", "08:25", "101"),
                      stored("afternoon", "16:00", "101", "archive", "dated")]
        checks, first = compare_captures(input_rows, Path("."))
        self.assertEqual(first[(DAY, "live")]["capture_id"], "first")
        self.assertEqual([r["status"] for r in checks], ["field_discrepancy", "exact_match"])
        self.assertTrue(checks[1]["revision_from_first"])
        self.assertEqual(checks[0]["close_or_last_comparison"], "different")

    def test_missed_and_pending_sessions_are_retained(self):
        sessions = session_status([], [], {}, local_time(DAY, "08:31"))
        self.assertEqual(len(sessions), len(CONFIG["sessions"]))
        self.assertEqual(sessions[0]["timing_status"], "missed")
        self.assertTrue(all(row["timing_status"] == "pending" for row in sessions[1:]))

    def test_rerun_existing_slot_uses_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifests" / "captures"
            path.mkdir(parents=True)
            (path / f"{DAY}-live-morning-0515-key-1.json").write_text(
                '{"parser_status":"valid","eligibility":"eligible"}')
            with patch("collect.fetch") as fetch:
                self.assertEqual(capture(DAY, "05:15", "live", "morning", "verified", Path(tmp)), 0)
                fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
