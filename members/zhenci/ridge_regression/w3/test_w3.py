import unittest

import numpy as np
import pandas as pd

from common import BASE, KEYS, LOCAL, MODELS, P1_TEMPLATE, PREDICTIONS, digest, read_json, table
from audit import EMPTY, GLOBAL_COLUMNS
from generate_predictions import as_of
from score import compare, validate_arms
from train import validate_training
from shared.data_loader import load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.submission import build_submission


class W3Tests(unittest.TestCase):
    def test_fit_cutoff_and_suspension(self):
        keys = pd.DataFrame({"stock_id": ["2330", "3665"], "date": pd.to_datetime(["2026-06-09", "2026-06-09"])})
        target = keys.assign(realized_return=[.05, 0.], y=[1, 0])
        np.testing.assert_array_equal(validate_training(keys, target, "2026-06-09", {"2330", "3665"}), [.05, 0.])
        with self.assertRaises(ValueError):
            validate_training(keys, target, "2026-06-08", {"2330", "3665"})
        wrong = keys.copy()
        wrong.loc[1, "date"] = pd.Timestamp("2026-06-10")
        with self.assertRaises(ValueError):
            validate_training(wrong, wrong.assign(realized_return=[.05, 0.], y=[1, 0]), "2026-06-10", {"2330", "3665"})

    def test_inference_excludes_target_rows_and_preserves_independent_global_closures(self):
        dates = pd.to_datetime(["2026-08-31", "2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27"])
        market = pd.DataFrame({c: 10. for c in EMPTY}, index=range(len(dates))).assign(date=dates, stock_id="2330")
        market.loc[2, CLOSE] = 12.
        market.loc[[3, 4], list(EMPTY)] = -1.
        index = pd.DataFrame({c: 20. for c in GLOBAL_COLUMNS}, index=range(len(dates))).assign(date=dates)
        index.loc[4, "^VIX"] = 25.
        key = market.iloc[[5]][KEYS]
        args = (market.iloc[:1], index.iloc[:1], market.iloc[1:], index.iloc[1:], key, "2026-10-22")
        _, corrected = as_of(*args)
        self.assertAlmostEqual(corrected.intraday_return_1d.item(), .2)
        self.assertAlmostEqual(corrected.vix_normalized.item(), .25)
        market.loc[5, list(EMPTY)] = 1000.
        index.loc[5, GLOBAL_COLUMNS] = 1000.
        _, same = as_of(market.iloc[:1], index.iloc[:1], market.iloc[1:], index.iloc[1:], key, "2026-10-22")
        pd.testing.assert_frame_equal(corrected, same)

    def test_exact_key_and_official_score(self):
        keys = pd.DataFrame({"stock_id": ["A", "B"], "date": pd.Timestamp("2025-02-03")})
        prices = keys.assign(**{OPEN: [10., 10.], CLOSE: [11., 8.]})
        left = keys.assign(arm="left", predicted_y=[1, 0])
        right = keys.assign(arm="right", predicted_y=[0, 0])
        pred = pd.concat([left, right.reindex(index=[1, 0])], ignore_index=True)
        validate_arms(pred, ("left", "right"))
        days, pairs = compare({"toy": keys.date.unique()}, pred, prices, full_day=False)
        self.assertAlmostEqual(days.loc[days.arm.eq("left"), "official_score"].item(), .15)
        self.assertAlmostEqual(pairs.daily_score_delta.item(), -.1)
        self.assertEqual(pairs.disagreements.item(), 1)
        with self.assertRaises(ValueError):
            validate_arms(pred.iloc[:-1], ("left", "right"))

    def test_repeat_fit_and_submission_replay(self):
        rerun = LOCAL / "frozen_repeat"
        if not (rerun / "manifest.json").is_file() or not (PREDICTIONS / "manifest.json").is_file():
            self.skipTest("Run a repeat fit and the full replay before checking the artifacts")
        for arm in ("W3-1", "W3-2"):
            first, second = MODELS / arm, rerun / arm
            for file in ("model.joblib", "preprocessor.json"):
                self.assertEqual(digest(first / file), digest(second / file))
            self.assertEqual(read_json(first / "manifest.json")["delta"], read_json(second / "manifest.json")["delta"])
        p1 = table(PREDICTIONS / "phase1_predictions.csv")
        validate_arms(p1, ("L3-B-original", "L3-B-corrected", "W3-1-A", "W3-1-B"))
        ids, _ = load_metadata(BASE)
        official = build_submission(p1.loc[p1.arm.eq("W3-1-B")], P1_TEMPLATE, ids)
        self.assertEqual(official.shape, (50, 85))
        pd.testing.assert_frame_equal(official, pd.read_csv(PREDICTIONS / "phase1_W3-1-B_exploratory.csv", dtype={"id": str}))
        p2 = table(PREDICTIONS / "phase2_predictions.csv")
        replay = p2.loc[p2.date.eq("2026-12-01") & p2.arm.eq("W3-1-B")]
        manual = pd.read_csv(LOCAL / "manual_check/W3-1-B_2026-12-01_exploratory.csv", dtype={"id": str})
        np.testing.assert_array_equal(replay.stock_id, manual.id)
        np.testing.assert_array_equal(replay.predicted_y, manual["2026-12-01"])


if __name__ == "__main__":
    unittest.main()
