import sys
import unittest
from datetime import UTC, date
from pathlib import Path

import numpy as np
import pandas as pd

MIDNIGHT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MIDNIGHT / "n1_mops"))
sys.path.insert(0, str(MIDNIGHT / "n2_mops"))

from build_mops import append_sentiment, build_windows, resolve_events
from corpus import Query, plan, source_day, source_time, parse
from experiment import join_features, preprocessing, transform, F0_FEATURES
from sentiment import LABELS, inference_key, content_hash, map_probabilities
from shared.evaluation import OPEN, CLOSE, evaluate_predictions
from shared.submission import build_submission


def event(identity, day, clock, title="公告", **extra):
    timestamp = source_time(day, clock)
    return {"event_id": identity, "stock_id": "0123", "exchange": "TWSE",
            "title": title, "title_sha256": content_hash(title), "disclosed_taipei": timestamp.isoformat(),
            "disclosed_utc": timestamp.astimezone(UTC).isoformat(),
            "retrieval_utc": "2026-11-29T00:00:00+00:00", "version_published_utc": None, **extra}


class AcquisitionTests(unittest.TestCase):
    def test_plan_includes_only_designated_stocks_and_warmups(self):
        queries = list(plan())
        self.assertEqual(len(queries), 950)
        self.assertEqual(len({q.stock_id for q in queries if q.start.year == 2026}), 50)
        self.assertEqual(len({q.stock_id for q in queries if q.start.year == 2019}), 100)
        self.assertEqual(min(q.start for q in queries if q.start.year == 2026), date(2026, 5, 27))
        self.assertEqual(len({q.key for q in queries}), 950)

    def test_roc_and_gregorian_normalize_to_same_time(self):
        actual = source_day("109/1/2")
        self.assertEqual(actual, date(2020, 1, 2))
        self.assertEqual(source_day("20200102"), actual)
        self.assertEqual(source_time(actual, "000501").isoformat(), "2020-01-02T00:05:01+08:00")
        with self.assertRaises(ValueError):
            source_day("2020-99-99")

    def test_pagination_and_issuer_identity_guard(self):
        row = ["0123", "", "109/01/02", "08:50:15", "標題", {"parameters": {
            "marketKind": "sii", "companyId": "0123", "enterDate": "1090102", "serialNumber": "2"}}]
        query = Query("0123", date(2020, 1, 1), date(2020, 1, 31))
        response = {"code": 200, "result": {"companyId": "0123", "data": [row], "marketName": "上市公司",
                                            "totalCount": 2}}
        answer = parse(response, query, "2026-11-29T00:00:00+00:00")
        self.assertEqual(answer["status"], "incomplete_pagination")
        self.assertEqual(answer["events"][0]["event_id"], "TWSE|0123|2020-01-02|2")
        response["result"]["companyId"] = "123"
        self.assertEqual(parse(response, query, "today")["status"], "acquisition_failure")
        blank = {"code": 406, "message": "查無相符資料", "result": None}
        self.assertEqual(parse(blank, query, "today")["status"], "source_no_match")


class FeatureTests(unittest.TestCase):
    def test_monday_year_boundary_cutoff_and_exact_window_start(self):
        target = pd.Timestamp("2024-01-01")
        keys = pd.DataFrame([("0123", target)], columns=["stock_id", "date"])
        coverage = {("0123", date(2023, 12, d)): True for d in range(27, 32)}
        raw = [event("one", date(2023, 12, 31), "00:00:00"),
               event("three", date(2023, 12, 29), "00:00:00"),
               event("five", date(2023, 12, 27), "00:00:00"),
               event("too_early", date(2023, 12, 26), "23:59:59"),
               event("midnight", date(2024, 1, 1), "00:00:00")]
        events, conflicts, _, _ = resolve_events(raw)
        result, active, _ = build_windows(keys, coverage, events, conflicts)
        self.assertEqual([result[f"mops_count_{n}d"].item() for n in (1, 3, 5)], [1, 2, 3])
        self.assertEqual(len(active[0, 5]), 3)

    def test_complete_zero_and_partial_are_distinct(self):
        keys = pd.DataFrame([("0123", pd.Timestamp("2020-01-02"))], columns=["stock_id", "date"])
        coverage = {("0123", date(2020, 1, 1)): True}
        result, active, _ = build_windows(keys, coverage, [], set())
        self.assertEqual((result["mops_count_1d"].item(), result["mops_missing_1d"].item()), (0, 0))
        self.assertTrue(result["mops_count_3d"].isna().all())
        self.assertEqual(result["mops_missing_3d"].item(), 1)
        self.assertEqual(active, {})

    def test_cross_feed_repeat_and_separately_posted_correction(self):
        a = event("a", date(2020, 1, 1), "10:00:01")
        copy = {**a, "source": "secondary official feed"}
        b = event("b", date(2020, 1, 1), "10:00:02", "更正公告")
        events, conflicts, _, duplicates = resolve_events([copy, a, b])
        self.assertEqual(len(events), 2)
        self.assertFalse(conflicts)
        self.assertEqual(duplicates, 1)

    def test_unresolved_overwrite_clears_sentiment_but_preserves_frequency(self):
        a = event("a", date(2020, 1, 1), "10:00:01", "原始")
        b = event("a", date(2020, 1, 1), "10:00:01", "已更正")
        events, conflicts, issues, _ = resolve_events([a, b])
        keys = pd.DataFrame([("0123", pd.Timestamp("2020-01-02"))], columns=["stock_id", "date"])
        freq, active, _ = build_windows(keys, {("0123", date(2020, 1, 1)): True}, events, conflicts)
        self.assertEqual(issues[0]["status"], "ambiguous_title_version")
        augmented, _ = append_sentiment(freq, active, {})
        pd.testing.assert_frame_equal(augmented[freq.columns], freq)
        self.assertEqual(augmented["mops_count_1d"].item(), 1)
        self.assertEqual(augmented["mops_sentiment_available_1d"].item(), 0)

    def test_late_title_version_is_not_signaled(self):
        raw = event("a", date(2020, 1, 1), "12:00:00")
        raw["version_published_utc"] = "2020-01-01T16:00:00+00:00"
        events, conflicts, _, _ = resolve_events([raw])
        keys = pd.DataFrame([("0123", pd.Timestamp("2020-01-02"))], columns=["stock_id", "date"])
        freq, active, titles = build_windows(keys, {("0123", date(2020, 1, 1)): True}, events, conflicts)
        self.assertEqual(freq["mops_count_1d"].item(), 1)
        self.assertEqual(active[0, 1], [(None, "known_late_title_version")])
        self.assertFalse(titles)

    def test_known_first_public_after_midnight_does_not_enter_frequency(self):
        raw = event("a", date(2020, 1, 1), "12:00:00")
        raw["first_public_utc"] = "2020-01-01T16:00:00+00:00"
        events, conflicts, _, _ = resolve_events([raw])
        keys = pd.DataFrame([("0123", pd.Timestamp("2020-01-02"))], columns=["stock_id", "date"])
        freq, active, _ = build_windows(keys, {("0123", date(2020, 1, 1)): True}, events, conflicts)
        self.assertEqual(freq["mops_count_1d"].item(), 0)
        self.assertEqual(active, {})

    def test_sentiment_success_requires_every_title(self):
        frequency = pd.DataFrame({**{f"mops_count_{w}d": [2] for w in (1, 3, 5)},
                                  **{f"mops_missing_{w}d": [0] for w in (1, 3, 5)}})
        p = {"probabilities": {"positive": .7, "neutral": .2, "negative": .1}}
        active = {(0, w): [("first", "eligible_proxy"), ("second", "eligible_proxy")] for w in (1, 3, 5)}
        missing, _ = append_sentiment(frequency, active, {"first": p})
        self.assertTrue(missing["mops_mean_pos_1d"].isna().all())
        success, _ = append_sentiment(frequency, active, {"first": p, "second": p})
        self.assertEqual(success["mops_mean_pos_1d"].item(), .7)
        pd.testing.assert_frame_equal(success[frequency.columns], frequency)


class ModelTests(unittest.TestCase):
    def test_label_map_and_content_cache_keys(self):
        self.assertEqual(map_probabilities([.4, .5, .1], LABELS)["neutral"], .5)
        self.assertEqual(inference_key(" 標題 ", "a"), inference_key("標題", "a"))
        self.assertNotEqual(inference_key("標題", "a"), inference_key("標題", "b"))
        with self.assertRaises(ValueError):
            map_probabilities([.4, .5, .2], LABELS)
        with self.assertRaises(ValueError):
            map_probabilities([.4, .5, .1], {0: "neutral", 1: "positive", 2: "negative"})

    def test_training_preprocessing_and_exact_stock_keys(self):
        data = {k: [1., 2.] for k in F0_FEATURES}
        data.update(stock_id=["0123", "0124"], day_of_week=["Monday", "Monday"],
                    date=pd.to_datetime(["2020-01-06"] * 2), count=[1., 3.])
        training = pd.DataFrame(data)
        features = training[["stock_id", "date", "count"]].iloc[::-1]
        pd.testing.assert_frame_equal(join_features(training.drop(columns="count"), features, ("count",)), training)
        with self.assertRaises(ValueError):
            join_features(training.drop(columns="count"), features.iloc[:1], ("count",))
        state = preprocessing(training, ("count",))
        out = transform(training.assign(count=[100000., np.nan]), state)
        self.assertEqual(state["medians"]["count"], 2.)
        self.assertEqual(out["count"].iloc[1], 0.)

    def test_signed_scorer_and_template_rejection(self):
        test = pd.DataFrame({"stock_id": ["0123"], "date": pd.to_datetime(["2020-01-02"]),
                             OPEN: [10.], CLOSE: [9.]})
        call = test[["stock_id", "date"]].assign(predicted_y=np.array([0], dtype=np.uint8).astype(int))
        self.assertAlmostEqual(evaluate_predictions(test, call)["official_score"], .1)
        template = MIDNIGHT.parents[3] / "sample_submission.csv"
        template_ids = pd.read_csv(template, dtype={"id": str})["id"].tolist()
        with self.assertRaises(ValueError):
            build_submission(call, template, template_ids)


if __name__ == "__main__":
    unittest.main()
