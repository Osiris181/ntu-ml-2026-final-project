import unittest

import numpy as np
import pandas as pd

from settings import ARMS, CONFIG, EXT, EXT_ARMS, EXT_CONFIG, EXT_MODELS, MODELS, PREDICTIONS
from common import KEYS, align, digest, read_json, table
from members.zhenci.ridge_regression.w4.score import EXTENDED_PRIMARY
from members.zhenci.ridge_regression.w4.train import weights_for


class TestW4Extension(unittest.TestCase):
    def test_short_half_lives_and_concentration(self):
        self.assertEqual(EXT_ARMS, {"W4-3": .5, "W4-4": .25})
        self.assertEqual(read_json(EXT_CONFIG)["primary_candidate"], read_json(CONFIG)["primary"])
        end = pd.Timestamp("2026-10-31")
        for years in EXT_ARMS.values():
            trading = end - pd.to_timedelta([round(365.25 * years), 1, 1, 0], unit="D")
            raw, w = weights_for(trading, end, years)
            self.assertAlmostEqual(raw[0] / raw[-1], .5, delta=.002)
            self.assertEqual(w[1], w[2])
            self.assertAlmostEqual(w.mean(), 1.)
        if not (EXT_MODELS / "all_effective_sample_size.csv").is_file():
            return
        ess = pd.read_csv(EXT_MODELS / "all_effective_sample_size.csv").set_index("arm")
        for col in ("row_ess", "date_ess"):
            self.assertTrue(ess.loc[["W3-2", *ARMS, *EXT_ARMS], col].is_monotonic_decreasing)
        for period in ("yearly", "quarterly"):
            weights = pd.read_csv(EXT_MODELS / f"all_{period}_weights.csv")
            np.testing.assert_allclose(weights.groupby("arm").weight_sum.sum(), 165646, atol=1e-9, rtol=0)
            np.testing.assert_allclose(weights.groupby("arm").weight_share.sum(), 1, atol=1e-13, rtol=0)

    def test_repeat_artifacts_and_replay_keys(self):
        if not (EXT / "predictions_repeat/manifest.json").is_file():
            self.skipTest("Run the extension repeat fit and prediction replay first")
        for arm in EXT_ARMS:
            meta = read_json(EXT_MODELS / arm / "manifest.json")
            self.assertEqual((meta["training_rows"], meta["training_stocks"], meta["last_training_date"]), (165646, 100, "2026-10-30"))
            for file in ("model.joblib", "preprocessor.json"):
                self.assertEqual(digest(EXT_MODELS / arm / file), digest(EXT / "frozen_repeat" / arm / file))
            self.assertEqual(digest(EXT_MODELS / arm / "preprocessor.json"), digest(MODELS / "W4-1/preprocessor.json"))
        self.assertEqual(read_json(EXT_MODELS / "manifest.json")["base_config_sha256"], digest(CONFIG))
        file = "phase2_predictions.csv"
        self.assertEqual(digest(EXT / "predictions" / file), digest(EXT / "predictions_repeat" / file))
        extended, old = table(EXT / "predictions" / file), table(PREDICTIONS / file)
        pd.testing.assert_frame_equal(extended.loc[extended.arm.isin(old.arm)].reset_index(drop=True), old)
        for arm in EXT_ARMS:
            for rule in ("A", "B"):
                result = extended.loc[extended.arm.eq(f"{arm}-{rule}")]
                align(old.loc[old.arm.eq("W3-2-B"), KEYS], result, exact=True)
                self.assertTrue(result.date.gt("2026-10-31").all())

    def test_historical_controls_and_interval_coverage(self):
        if not (EXT / "historical/manifest.json").is_file():
            self.skipTest("Run the historical extension first")
        values = pd.read_csv(EXT / "historical/historical_summary.csv")
        self.assertEqual(len(values.loc[values.arm.isin(["W4-3-B", "W4-4-B"])]), 6)
        intervals = pd.read_csv(EXT / "historical/paired_intervals.csv")
        b = intervals.loc[intervals.period.eq("equal_year") & intervals.candidate.str.endswith("-B")]
        self.assertEqual(len(b), 8)
        self.assertTrue(b.trading_dates.eq(128).all())
        influence = pd.read_csv(EXT / "historical/leave_one_date_out.csv")
        self.assertTrue(influence.groupby(["candidate", "reference"]).size().eq(128).all())

    def test_shadow_retrospective_includes_all_seven_arms(self):
        smoke = EXT / "shadow_smoke"
        records = sorted((smoke / "retrospective").glob("2026-12-01_*"))
        if not records:
            self.skipTest("Run the December 1 extension smoke example first")
        folder = records[-1]
        meta = read_json(folder / "manifest.json")
        self.assertEqual(meta["status"], "retrospective_or_late")
        self.assertEqual(set(meta["arms"]), set(EXTENDED_PRIMARY))
        self.assertFalse(any((smoke / "prospective").iterdir()))
        predictions = table(EXT / "predictions/phase2_predictions.csv")
        for arm, stamp in meta["arms"].items():
            self.assertEqual(digest(folder / stamp["csv"]), stamp["csv_sha256"])
            files = pd.read_csv(folder / stamp["csv"], dtype={"id": str})
            fitted = predictions.loc[predictions.arm.eq(arm) & predictions.date.eq("2026-12-01")]
            np.testing.assert_array_equal(files.id, fitted.stock_id)
            np.testing.assert_array_equal(files["2026-12-01"], fitted.predicted_y)


if __name__ == "__main__":
    unittest.main()
