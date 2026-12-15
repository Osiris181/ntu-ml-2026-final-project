"""Weight alignment, cutoff safety and artifact reproducibility checks."""

import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from settings import ARMS, DESIGN, LOCAL, MODELS, PREDICTIONS, W3_LOCAL
from common import BASE, KEYS, digest, read_json, table, write_json
from members.zhenci.ridge_regression.w4.train import fit_weighted, weights_for
from members.zhenci.ridge_regression.w4.generate_predictions import is_prospective, weighted
from members.zhenci.ridge_regression.w4.score import PHASE2_PRIMARY, score_shadow
from members.zhenci.ridge_regression.w3.generate_predictions import as_of
from audit import EMPTY, GLOBAL_COLUMNS
from shared.data_loader import load_metadata
from shared.evaluation import CLOSE, OPEN


class TestW4(unittest.TestCase):
    def test_half_lives_and_monotone_normalization(self):
        end = pd.Timestamp("2026-10-31")
        for years in ARMS.values():
            ages = [round(365.25 * years), 1, 1, 0]
            dates = pd.DatetimeIndex([end - pd.Timedelta(days=n) for n in ages])
            raw, w = weights_for(dates, end, years)
            self.assertAlmostEqual(raw[0] / raw[-1], .5, delta=.001)
            self.assertTrue((np.diff(w) >= 0).all())
            self.assertEqual(w[1], w[2])
            self.assertAlmostEqual(w.mean(), 1.)

    def test_invalid_dates_and_weight_alignment(self):
        for dates in ([], [pd.NaT], ["2026-11-01"], ["2026-10-30 00:00:01"], ["2026-10-30T00:00:00+08:00"]):
            with self.assertRaises(ValueError):
                weights_for(dates, "2026-10-31", 2.)
        with self.assertRaises(ValueError):
            fit_weighted(pd.DataFrame({"x": [0., 1.]}, index=[1, 0]), np.array([0., 1.]), np.ones(2))
        with self.assertRaises(ValueError):
            fit_weighted(pd.DataFrame({"x": [0., 1.]}), np.array([0., 1.]), np.ones(1))

    def test_inference_preserves_global_closure_and_excludes_future(self):
        dates = pd.to_datetime(["2026-08-31", "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27"])
        market = pd.DataFrame({c: 10. for c in EMPTY}, index=range(len(dates))).assign(date=dates, stock_id="2330")
        market.loc[1, CLOSE] = 12.
        market.loc[[2, 3], list(EMPTY)] = -1.
        index = pd.DataFrame({c: 20. for c in GLOBAL_COLUMNS}, index=range(len(dates))).assign(date=dates)
        index.loc[3, "^VIX"] = 25.
        keys = market.iloc[[4]][KEYS]
        def f0():
            return as_of(market.iloc[:1], index.iloc[:1], market.iloc[1:], index.iloc[1:], keys, "2026-10-22")[1]
        raw = f0()
        self.assertAlmostEqual(raw.intraday_return_1d.item(), .2)
        self.assertAlmostEqual(raw.vix_normalized.item(), .25)
        market.loc[4, list(EMPTY)] = 1000.
        index.loc[4, GLOBAL_COLUMNS] = 1000.
        pd.testing.assert_frame_equal(raw, f0())
        with self.assertRaises(ValueError):
            weighted(raw, MODELS)

    def test_shadow_cutoff_is_exclusive(self):
        start = datetime(2026, 12, 2, 0, 59, 59, tzinfo=timezone.utc)
        self.assertTrue(is_prospective(start, "2026-12-02"))
        self.assertFalse(is_prospective(start, "2026-12-01"))
        self.assertFalse(is_prospective(start.replace(hour=1, minute=0, second=0), "2026-12-02"))
        self.assertFalse(is_prospective(start.replace(tzinfo=None), "2026-12-02"))

    def test_repeat_fits_and_replay_hashes(self):
        repeated = LOCAL / "frozen_repeat"
        repeated_pred = LOCAL / "predictions_repeat"
        if not (repeated_pred / "manifest.json").is_file():
            self.skipTest("Generate a repeated fit and replay first")
        for arm in ARMS:
            for file in ("model.joblib", "preprocessor.json"):
                self.assertEqual(digest(MODELS / arm / file), digest(repeated / arm / file))
            self.assertEqual(digest(MODELS / arm / "preprocessor.json"),
                             digest(W3_LOCAL / "frozen/W3-2/preprocessor.json"))
        for f in ("corrected_f0.csv", "phase2_predictions.csv"):
            self.assertEqual(digest(PREDICTIONS / f), digest(repeated_pred / f))
        self.assertEqual(read_json(MODELS / "uniform_parity.json")["prediction_keys"], 650)

    def test_manual_shadow_smoke_is_labeled_retrospective(self):
        records = sorted((LOCAL / "shadow/retrospective").glob("2026-12-01*"))
        if not records:
            self.skipTest("Run the archived December 1 shadow example first")
        folder = records[-1]
        meta = read_json(folder / "manifest.json")
        self.assertEqual(meta["status"], "retrospective_or_late")
        self.assertEqual(len(meta["arms"]), 5)
        pred = table(PREDICTIONS / "phase2_predictions.csv")
        ids, _ = load_metadata(BASE)
        for name, record in meta["arms"].items():
            f = folder / record["csv"]
            self.assertEqual(digest(f), record["csv_sha256"])
            saved = pd.read_csv(f, dtype={"id": str})
            self.assertEqual(saved.id.tolist(), ids)
            calls = pred.loc[pred.date.eq("2026-12-01") & pred.arm.eq(name)]
            np.testing.assert_array_equal(saved["2026-12-01"], calls.predicted_y)

    def test_shadow_score_is_append_only(self):
        day = "2026-12-03"
        ids, _ = load_metadata(BASE)
        prices = pd.DataFrame({"stock_id": ids, "date": pd.Timestamp(day), OPEN: 100., CLOSE: 101.})
        with TemporaryDirectory() as temp:
            ledger = Path(temp)
            folder = ledger / "prospective" / day
            folder.mkdir(parents=True)
            arms = {}
            for arm in PHASE2_PRIMARY:
                path = folder / f"{arm}.csv"
                pd.DataFrame({"id": ids, day: 1}).to_csv(path, index=False)
                arms[arm] = {"csv": path.name, "csv_sha256": digest(path)}
            write_json(folder / "manifest.json", {"status": "prospective", "date": day, "stock_ids_ordered": ids,
                "requested_taipei": f"{day}T06:00:00+08:00", "generated_taipei": f"{day}T06:00:05+08:00", "arms": arms})
            with patch("members.zhenci.ridge_regression.w4.score.load_updated_market", return_value=prices), patch("builtins.print"):
                score_shadow(ledger, day, ledger)
                with self.assertRaises(FileExistsError):
                    score_shadow(ledger, day, ledger)
            score = pd.read_csv(ledger / "scored" / day / "daily.csv")
            np.testing.assert_allclose(score.official_score, .01, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
