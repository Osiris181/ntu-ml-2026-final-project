import csv
import io
import json
import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

MIDNIGHT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MIDNIGHT))

from m1_lag import collector
from n1_mops.announcement_counts import Announcement, count_windows
from n1_mops.probe import roc_day
from policy.availability import Evidence, availability, cutoff, utc, validate_run
from audit import month_for
from sources import PRICES, pick, sha256, write_json

TARGET = date(2026, 11, 30)
PLAN = {"target_date": TARGET.isoformat(), "canonical_id": "2026-11-27|TX|202612|盤後",
        "trade_date": "2026-11-27", "delivery_month": "202612",
        "scheduled_end_utc": "2026-11-26T21:00:00+00:00"}
ROW = dict(zip(("trade_date", "contract", "delivery_month", "session_code", *PRICES),
               ("2026-11-27", "TX", "202612", "盤後", "100", "104", "99", "102", "10")),
           source_id="test", validation="valid")


class AvailabilityTests(unittest.TestCase):
    def test_exclusive_cutoff_and_utc_normalization(self):
        end = utc(cutoff(TARGET)) - timedelta(days=1)
        self.assertEqual(utc(cutoff(TARGET)).isoformat(), "2026-11-29T16:00:00+00:00")
        for milliseconds, expect in ((-1, "known_eligible"), (0, "unverified_timing_or_version"),
                                     (1, "unverified_timing_or_version")):
            proof = Evidence("key", "v1", utc(cutoff(TARGET)) + timedelta(milliseconds=milliseconds), "sample")
            self.assertEqual(availability(TARGET, "key", "v1", end, proof), expect)
        with self.assertRaises(ValueError):
            utc(datetime(2026, 11, 30))

    def test_revised_version_and_late_event(self):
        cutoff_at = cutoff(TARGET)
        proof = Evidence("row", "original", cutoff_at - timedelta(hours=1), "sample")
        self.assertEqual(availability(TARGET, "row", "revision", cutoff_at - timedelta(days=1), proof),
                         "unverified_timing_or_version")
        self.assertEqual(availability(TARGET, "row", "original", cutoff_at, proof), "known_late")
        self.assertEqual(availability(TARGET, "row", "original", cutoff_at - timedelta(days=1), None,
                                      documented_late=True), "known_late")

    def test_manual_live_replay_and_observe_windows(self):
        for instant in (cutoff(TARGET) - timedelta(seconds=1), cutoff(TARGET) + timedelta(hours=9)):
            with self.assertRaises(ValueError):
                validate_run(TARGET, instant, "live")
            validate_run(TARGET, instant, "replay")
        validate_run(TARGET, cutoff(TARGET), "live")
        with self.assertRaises(ValueError):
            validate_run(TARGET, cutoff(TARGET), "observe")


class FuturesTests(unittest.TestCase):
    def test_monday_holiday_and_year_boundary(self):
        self.assertEqual(collector.verified_plan("2026-11-30")["trade_date"], "2026-11-27")
        self.assertEqual(collector.verified_plan("2024-07-26")["trade_date"], "2024-07-23")
        self.assertEqual(collector.verified_plan("2020-01-02")["trade_date"], "2019-12-31")

    def test_expiry_and_no_missing_row_fallback(self):
        expiries = {"202301": "2023-01-30", "202302": "2023-02-15"}
        self.assertEqual(month_for("2023-01-27", expiries), "202301")
        self.assertEqual(month_for("2023-01-30", expiries), "202302")
        alternatives = [{**ROW, "delivery_month": "202701"}, {**ROW, "session_code": "一般"},
                        {**ROW, "trade_date": TARGET.isoformat()}]
        status, selected = pick(alternatives, PLAN["trade_date"], PLAN["delivery_month"])
        self.assertEqual(status, "missing_selected_key")
        self.assertIsNone(selected)

    def test_mismatched_invalid_duplicate_and_stale_values(self):
        for row in ({**ROW, "trade_date": TARGET.isoformat()}, {**ROW, "session_code": "一般"}):
            self.assertEqual(collector.resolved_status(PLAN, "valid", row, None), "invalid_record")
        for status in ("invalid_selected_row", "conflicting_selected_key", "duplicate_selected_key"):
            self.assertEqual(collector.resolved_status(PLAN, status, None, None), "invalid_record")
        self.assertEqual(collector.resolved_status(PLAN, "stale_or_wrong_trade_date", None, None),
                         "incomplete_source_coverage")
        self.assertEqual(pick([ROW, ROW], PLAN["trade_date"], PLAN["delivery_month"])[0],
                         "duplicate_selected_key")
        self.assertEqual(pick([{**ROW, "validation": "invalid"}], PLAN["trade_date"], PLAN["delivery_month"])[0],
                         "invalid_selected_row")

    def test_two_live_runs_reuse_the_same_eligible_snapshot_without_network(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            raw = output / "captured.json"
            raw.write_text("synthetic receipt", encoding="utf-8")
            receipt_at = cutoff(TARGET) - timedelta(minutes=5)
            write_json(output / "manifests/2026-11-30-observe-one.json",
                       {**PLAN, "availability_status": "known_eligible", "source": "dated",
                        "version_hash": collector.version(ROW), "evidence_source": "test",
                        "receipt": {"path": str(raw), "sha256": sha256(raw), "selected_row": ROW,
                                    "receipt_utc": utc(receipt_at).isoformat()}})
            with patch.object(collector, "select_response", return_value={"parser_status": "valid", "selected_row": ROW}), \
                    patch.object(collector, "probe_report") as request, patch("sys.stdout", io.StringIO()):
                outputs = []
                for minutes in (1, 31):
                    with patch.object(collector, "current_time", return_value=cutoff(TARGET) + timedelta(minutes=minutes)):
                        outputs.append(collector.run(TARGET.isoformat(), "live", "dated", output))
                self.assertEqual(outputs[0]["features"], outputs[1]["features"])
                self.assertEqual(outputs[0]["features"]["tx_lag_overnight_missing"], 0)
                request.assert_not_called()

    def test_offline_fixture_has_no_network_and_no_availability_proof(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            fixture = output / "sample.json"
            sample = {"Date": PLAN["trade_date"], "Contract": "TX", "ContractMonth(Week)": "202612",
                      "TradingSession": "盤後", "Open": "100", "High": "104", "Low": "99",
                      "Last": "102", "Volume": "10"}
            fixture.write_text(json.dumps([sample]), encoding="utf-8")
            with patch.object(collector, "probe_report") as request, patch("sys.stdout", io.StringIO()):
                result = collector.run(TARGET.isoformat(), "replay", "live", output, fixture)
                request.assert_not_called()
                self.assertEqual(result["availability_status"], "unverified_timing_or_version")
                self.assertEqual(result["receipt"]["parser_status"], "valid")
                self.assertTrue(all(result["features"][field] is None for field in collector.FEATURES))

    def test_historical_output_preserves_stock_date_index_and_counts(self):
        historical, _ = collector.historical_calendar()
        path = MIDNIGHT / "m1_lag/outputs/M1_LAG_HISTORICAL_COVERAGE.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            actual = list(csv.DictReader(stream))
        self.assertEqual([row["target_date"] for row in actual], sorted(historical))
        for row in actual:
            stock = historical[row["target_date"]]
            self.assertEqual((row["stock_rows"], row["target_rows"]), (stock["stock_rows"], stock["target_rows"]))
            self.assertLess(row["trade_date"], row["target_date"])


class AnnouncementTests(unittest.TestCase):
    def test_windows_deduplication_corrections_and_exact_boundary(self):
        end = cutoff(TARGET)
        first = Announcement("2330", "one", end - timedelta(days=1), "v1", end - timedelta(days=1))
        correction = Announcement("2330", "two", end - timedelta(hours=2), "v2", end - timedelta(hours=2), "one")
        later_copy = Announcement("2330", "one", end - timedelta(days=1), "v3", end)
        prior = Announcement("2330", "three", end - timedelta(days=3), "v1", end - timedelta(days=3))
        old = Announcement("2330", "four", end - timedelta(days=5), "v1", end - timedelta(days=5))
        late = Announcement("2330", "five", end, "late", end, "one")
        other = Announcement("8069", "six", end - timedelta(hours=3), "v1", end - timedelta(hours=3))
        result = count_windows("2330", TARGET, [first, first, correction, prior, old, later_copy, late, other], {1, 3, 5})
        self.assertEqual([result[f"mops_count_{day}d"] for day in (1, 3, 5)], [2, 3, 4])

    def test_complete_zero_unknown_and_version_first_seen_after_cutoff(self):
        end = cutoff(TARGET)
        revised = Announcement("2330", "one", end - timedelta(days=2), "revised", end)
        result = count_windows("2330", TARGET, [revised], {1, 3})
        self.assertEqual((result["mops_count_1d"], result["mops_missing_1d"]), (0, 0))
        self.assertEqual((result["mops_count_3d"], result["mops_missing_3d"]), (None, 1))
        self.assertEqual((result["mops_count_5d"], result["mops_missing_5d"]), (None, 1))
        self.assertEqual(roc_day("115/11/28"), "2026-11-28")


if __name__ == "__main__":
    unittest.main()
