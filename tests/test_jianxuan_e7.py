"""Checks for 龔建瑄's E7 recency weights."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e7.train_e7 import recency_weights


class RecencyWeightTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.Series(pd.bdate_range("2020-01-01", "2022-12-31"))

    def test_control_is_equal_weight(self):
        np.testing.assert_array_equal(recency_weights(self.dates, None, None), np.ones(len(self.dates)))

    def test_decay_halves_per_half_life_and_has_mean_one(self):
        w = recency_weights(self.dates, "decay", 1.0)
        self.assertAlmostEqual(w.mean(), 1.0)
        self.assertTrue(np.all(np.diff(w) > 0))                     # newer rows weigh more
        last = self.dates.max()
        one_year_earlier = (self.dates - (last - pd.Timedelta(days=365.25))).abs().idxmin()
        self.assertAlmostEqual(w[one_year_earlier] / w[-1], 0.5, places=2)

    def test_window_keeps_only_recent_rows(self):
        w = recency_weights(self.dates, "window", 2.0)
        kept = self.dates[w > 0]
        self.assertGreaterEqual(kept.min(), self.dates.max() - pd.Timedelta(days=2 * 365.25))
        self.assertAlmostEqual(w[w > 0].mean(), 1.0)
        self.assertTrue((w[self.dates < "2020-12-29"] == 0).all())

    def test_weights_depend_only_on_training_dates(self):
        a = recency_weights(self.dates, "decay", 2.0)
        b = recency_weights(self.dates.sample(frac=1, random_state=0).sort_index(), "decay", 2.0)
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
