"""Regression checks for regime alignment, the bounded probe and frozen scoring."""

import unittest
from datetime import date

import numpy as np
import pandas as pd

from common import BASE, LOCAL, TEMPLATE, align, daily_score, digest, frame, read_frozen
from probe_news import anchors, relevant, utc_label
from regime import FIELDS, append_block, build_regime
from train import decisions
from shared.data_loader import load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.submission import build_submission


class RegimeTests(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2026-01-02", periods=44)
        self.level = 100 + np.linspace(0, 10, len(self.calendar)) + np.cos(np.arange(len(self.calendar))) * 3
        self.source = pd.DataFrame({"date": self.calendar, "^TWII": self.level})

    def test_strict_prior_and_exact_window(self):
        day = self.calendar[32]
        levels = self.level[:32]
        calculated = build_regime([day], self.source.sample(frac=1, random_state=42), self.calendar).iloc[0]
        expected = [levels[-1] / levels[-6] - 1, levels[-1] / levels[-21] - 1,
                    np.std(levels[-20:] / levels[-21:-1] - 1), levels[-1] / max(levels[-20:]) - 1]
        np.testing.assert_allclose(calculated[list(FIELDS)].astype(float), expected, rtol=0, atol=1e-12)
        self.assertEqual(calculated.eligible_source_date, self.calendar[31])

    def test_changes_on_or_after_prediction_cannot_change_earlier_features(self):
        day = self.calendar[32]
        original = build_regime([day], self.source, self.calendar)
        changed = self.source.copy()
        changed.loc[changed.date.ge(day), "^TWII"] = 1e9
        pd.testing.assert_frame_equal(original, build_regime([day], changed, self.calendar))

    def test_missing_internal_observations_are_not_shortened_or_filled(self):
        day = self.calendar[32]
        changed = self.source.loc[~self.source.date.eq(self.calendar[21])]
        values = build_regime([day], changed, self.calendar).iloc[0]
        self.assertTrue(pd.notna(values[FIELDS[0]]))
        self.assertTrue(values[list(FIELDS[1:])].isna().all())
        self.assertTrue(values.anchor_eligible)
        # An off-calendar Saturday cannot replace a missing expected Friday.
        close = self.calendar[30]
        self.assertEqual(close.weekday(), 4)
        changed = pd.concat([self.source.loc[~self.source.date.eq(close)],
                             pd.DataFrame({"date": [close + pd.Timedelta(days=1)], "^TWII": [999.]})])
        values = build_regime([close + pd.Timedelta(days=3)], changed, self.calendar).iloc[0]
        self.assertFalse(values.anchor_eligible)
        self.assertTrue(values[list(FIELDS)].isna().all())

    def test_staleness_five_calendar_days_inclusive(self):
        last = self.calendar[-1]
        calculated = build_regime([last + pd.Timedelta(days=n) for n in (5, 6)], self.source, self.calendar)
        self.assertEqual(calculated.anchor_eligible.tolist(), [True, False])
        self.assertTrue(calculated.loc[1, list(FIELDS)].isna().all())

    def test_missing_features_preserve_input_rows_and_thresholds(self):
        day = self.calendar[0]
        raw = pd.DataFrame({"stock_id": ["0050", "2330", "1234"], "date": day, "taiex_return": [-1., 0., np.nan]})
        matrix = build_regime([day], self.source, self.calendar)
        result = append_block(raw, matrix)
        pd.testing.assert_frame_equal(raw, result[raw.columns])
        self.assertTrue(result[list(FIELDS)].isna().all().all())
        self.assertEqual(decisions(np.array([.1, -.1, 0.]), result, .1)["B"].tolist(), [0, 0, 0])
        self.assertEqual(decisions(np.array([.101, -.099, .001]), result, .1)["B"].tolist(), [1, 1, 1])

    def test_cutoff_calendar_anchors_and_neutral_query(self):
        self.assertEqual(utc_label(date(2026, 11, 23)), "20261122160000")
        self.assertEqual(utc_label(date(2026, 11, 28)), "20261127160000")
        weeks = list(anchors())
        self.assertEqual(len(weeks), 13)
        self.assertTrue(all(day.weekday() == 0 and day.day <= 7 for day in weeks[:-1]))
        self.assertTrue(relevant("www.cna.com.tw", "臺灣半導體"))
        self.assertFalse(relevant("www.cna.com.tw.test", "臺灣半導體"))
        self.assertFalse(relevant("www.cna.com.tw", "臺灣休閒"))

    def test_official_arithmetic_and_key_validation(self):
        keys = pd.DataFrame({"stock_id": ["0001", "0002"], "date": self.calendar[0]})
        outcomes = keys.assign(**{OPEN: [100., 100.], CLOSE: [104., 97.]})
        calls = keys.assign(predicted_y=np.array([1, 0], dtype=np.uint8))
        score = daily_score(outcomes, calls)
        self.assertAlmostEqual(score["official_score"], .035)
        self.assertAlmostEqual(score["market_direction"] + score["stock_selection"], score["official_score"])
        with self.assertRaises(ValueError):
            align(keys, calls.iloc[[0, 0]])
        with self.assertRaises(ValueError):
            align(keys, calls.iloc[[0]])

    def test_saved_outputs_match_keys_and_repeated_inference(self):
        paths = [LOCAL / name for name in ("phase1", "phase2", "phase2_repeat")]
        if not all((path / "manifest.json").exists() for path in paths):
            self.skipTest("Run both phases and a repeated Phase 2 inference first")
        ids, _ = load_metadata(BASE)
        predictions, _ = read_frozen(paths[0])
        n4 = predictions.loc[predictions.arm.eq("N4-B")]
        expected = build_submission(n4, TEMPLATE, ids)
        self.assertEqual(expected.shape, (50, 85))
        actual = pd.read_csv(paths[0] / "N4-B_exploratory.csv", dtype={"id": str})
        pd.testing.assert_frame_equal(expected, actual)
        self.assertEqual(digest(paths[1] / "predictions.csv"), digest(paths[2] / "predictions.csv"))
        first = frame(paths[1] / "predictions.csv")
        self.assertTrue(first.groupby(["date", "arm"]).size().eq(50).all())


if __name__ == "__main__":
    unittest.main()
