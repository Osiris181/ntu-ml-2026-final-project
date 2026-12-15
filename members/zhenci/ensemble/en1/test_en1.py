import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, TRAIN, aligned, blend, frame, margins, read_json, training_scale
from generate_predictions import DEFAULT_PH1, DEFAULT_PH2, run_frozen, replay_f0
from score import original_scopes, require_complete_prices, score_day, summarize
from shared.evaluation import OPEN, CLOSE


class EnsembleTests(unittest.TestCase):
    def test_signed_boundaries_and_missing_taiex(self):
        rule = {"negative": .525, "nonnegative": .475, "missing": .5}
        regimes = np.array([-.01, .02, np.nan, np.nan])
        p, _ = margins("L2-B", [.525, .475, .5, .5001], regimes, rule)
        ridge, _ = margins("L3-B", [.01, -.01, 0, .0001], regimes, None, .01)
        for signal in (p, ridge):
            np.testing.assert_array_equal(signal > 0, [False, False, False, True])

    def test_train_scale_and_rescaling_invariance(self):
        train = [-.5, .1, .6, -.2]
        val = {"a": np.array([0., .2, -.3]), "b": np.array([-.2, -.1, .9])}
        scale = training_scale(train)
        self.assertAlmostEqual(scale, .35)
        expected = (val["a"] / scale + val["b"] / .7) / 2
        np.testing.assert_allclose(blend(("a", "b"), val, {"a": scale, "b": .7}), expected)
        val["a"] = val["a"] * 19
        np.testing.assert_allclose(blend(("a", "b"), val, {"a": training_scale(np.array(train) * 19), "b": .7}), expected)
        self.assertAlmostEqual(training_scale(train), scale)
        self.assertEqual(blend(("a", "b"), {"a": [.5], "b": [-.5]}, {"a": .5, "b": .5}).item(), 0.)

    def test_degenerate_and_missing_members_fail(self):
        for values in ([], [0, 0], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                training_scale(values)
        with self.assertRaises(KeyError):
            blend(("a", "b"), {"a": [1.]}, {"a": 1., "b": 1.})
        with self.assertRaises(ValueError):
            blend(("a", "b"), {"a": [1.], "b": [2.]}, {"a": -1., "b": 1.})

    def test_exact_keys_and_full_price_coverage(self):
        keys = pd.DataFrame({"date": pd.to_datetime(["2026-11-18"] * 2), "stock_id": ["1234", "5678"]})
        with self.assertRaises(ValueError):
            aligned(keys, keys.iloc[[0, 0]])
        with self.assertRaises(ValueError):
            aligned(keys, keys.assign(stock_id=["1234", "7777"]))
        with self.assertRaises(ValueError):
            require_complete_prices(keys.assign(**{OPEN: 1., CLOSE: np.nan}), 2)

    def test_signed_score_and_sum_of_dates(self):
        outcome = pd.DataFrame({"stock_id": ["1234"], "date": pd.to_datetime(["2026-11-18"]),
                                OPEN: [10.], CLOSE: [9.]})
        calls = outcome[["stock_id", "date"]].assign(predicted_y=np.array([0], dtype=np.uint8))
        self.assertAlmostEqual(score_day(outcome, calls)["official_score"], .1)
        parts = [{"scope": "local", "arm": "L2-B", "date": day, "n_eval": 50, "official_score": score,
                  "up_rate": .3, "accuracy": .4, "market_direction": 0., "stock_selection": score}
                 for day, score in (("2026-11-18", .1), ("2026-11-23", -.04))]
        table, _ = summarize(pd.DataFrame(parts))
        self.assertAlmostEqual(table.cumulative.item(), .06)
        self.assertAlmostEqual(table.average_daily.item(), .03)

    def test_saved_phase1_templates(self):
        import csv

        template = ROOT / "sample_submission.csv"
        with template.open(newline="", encoding="utf-8-sig") as handle:
            expected = list(csv.reader(handle))
        saved = sorted(DEFAULT_PH1.glob("EN1-*_exploratory.csv"))
        self.assertEqual(len(saved), 4)
        for file in saved:
            with file.open(newline="", encoding="utf-8") as handle:
                data = list(csv.reader(handle))
            self.assertEqual(data[0], expected[0])
            self.assertEqual([row[0] for row in data[1:]], [row[0] for row in expected[1:]])
            self.assertTrue(all(len(row) == 85 and set(row[1:]) <= {"0", "1"} for row in data[1:]))

    def test_frozen_replay_deterministic_and_ignores_outcome_columns(self):
        raw, _, _ = replay_f0()
        state = read_json(TRAIN / "frozen_scales.json")
        members, _ = run_frozen(raw, state, "EN1-L2L3")
        second, _ = run_frozen(raw.assign(**{OPEN: 8e4, CLOSE: 1e-4, "y": 1}), state, "EN1-L2L3")
        pd.testing.assert_frame_equal(members, second)
        archive = frame(DEFAULT_PH2 / "predictions.csv")
        for name in ("EN1-L2L3", "L2-B", "L3-B"):
            a = archive.loc[archive.arm.eq(name)].reset_index(drop=True)
            b = members.loc[members.arm.eq(name)].reset_index(drop=True)
            np.testing.assert_array_equal(a.predicted_y, b.predicted_y)
            np.testing.assert_allclose(a.normalized_margin, b.normalized_margin, rtol=0, atol=1e-14)
        self.assertEqual({name: len(days) for name, days in original_scopes().items()},
                         {"official_template_keys": 4, "roster_diagnostic": 10})


if __name__ == "__main__":
    unittest.main()
