import unittest

import numpy as np
import pandas as pd

from audit import COL, EMPTY, GLOBAL_COLUMNS, build_f0_dataset
from w3_import import fix_sessions, outcomes


class SessionImportTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime(["2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27"])
        self.stock = pd.DataFrame({k: 10. for k in EMPTY}, index=range(len(dates))).assign(stock_id="2330", date=dates)
        self.stock[COL["close"]] = [11., 12., -1., -1., 40.]
        self.stock.loc[[2, 3], list(EMPTY)] = -1.
        self.global_data = pd.DataFrame({k: 10. for k in GLOBAL_COLUMNS}, index=range(len(dates))).assign(date=dates)

    def test_closures_preserve_global_dates_and_fix_lags(self):
        stock, index = fix_sessions(self.stock, self.global_data)
        self.assertEqual(len(stock), 3)
        pd.testing.assert_frame_equal(index, self.global_data)
        rows = build_f0_dataset(stock, index)
        self.assertAlmostEqual(rows.iloc[-1].intraday_return_1d, .2)
        self.assertAlmostEqual(rows.iloc[-1].daily_return_1d, 12 / 11 - 1)
        self.assertTrue(np.isfinite(rows.iloc[-1].foreign_net_buy_ratio))

    def test_unknown_and_partial_placeholder_fail(self):
        unexpected = self.stock.copy()
        unexpected.loc[3, "date"] = pd.Timestamp("2026-10-28")
        with self.assertRaises(ValueError):
            fix_sessions(unexpected, self.global_data)
        unexpected = self.stock.copy()
        unexpected.loc[3, COL["close"]] = 10.
        with self.assertRaises(ValueError):
            fix_sessions(unexpected, self.global_data)

    def test_targets_validate_supplied_labels_and_ignore_absent_stock_sessions(self):
        stock, _ = fix_sessions(self.stock, self.global_data)
        self.assertEqual(outcomes(stock).y.tolist(), [1, 1, 1])
        self.assertEqual(len(outcomes(stock)), 3)
        with self.assertRaises(ValueError):
            outcomes(stock.assign(y=0))

    def test_future_observation_changes_cannot_change_earlier_features(self):
        stock, index = fix_sessions(self.stock, self.global_data)
        first = build_f0_dataset(stock, index)
        stock.loc[stock.index[-1], COL["close"]] = 999.
        index.loc[index.index[-1], "^TWII"] = 999.
        pd.testing.assert_frame_equal(first, build_f0_dataset(stock, index))


if __name__ == "__main__":
    unittest.main()
