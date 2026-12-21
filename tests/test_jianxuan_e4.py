"""Checks for 龔建瑄's E4 rank-within-day decision rule."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e4.train_e4 import top_half_by_day


class TopHalfTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.dates = pd.Series(np.repeat(pd.bdate_range("2025-01-01", periods=4), 50))
        self.scores = rng.normal(size=len(self.dates))

    def test_exactly_half_up_each_day(self):
        pred = top_half_by_day(self.dates, self.scores)
        self.assertTrue((pd.Series(pred).groupby(self.dates.to_numpy()).sum() == 25).all())

    def test_picks_highest_scores(self):
        pred = top_half_by_day(self.dates, self.scores)
        day = self.dates == self.dates.iloc[0]
        s, p = self.scores[day], pred[day]
        self.assertGreater(s[p == 1].min(), s[p == 0].max())

    def test_uses_only_same_day_and_ignores_daily_shift(self):
        base = top_half_by_day(self.dates, self.scores)
        shifted = self.scores + self.dates.map({d: 100.0 * i for i, d in enumerate(self.dates.unique())}).to_numpy()
        np.testing.assert_array_equal(base, top_half_by_day(self.dates, shifted))   # per-day constant cancels
        other = self.scores.copy()
        other[self.dates != self.dates.iloc[0]] = 0.0                               # other days changed
        day = (self.dates == self.dates.iloc[0]).to_numpy()
        np.testing.assert_array_equal(base[day], top_half_by_day(self.dates, other)[day])

    def test_odd_count_and_ties_are_deterministic(self):
        dates = pd.Series(pd.to_datetime(["2025-01-02"] * 5))
        self.assertEqual(top_half_by_day(dates, np.array([1.0, 1.0, 1.0, 0.0, 0.0])).tolist(), [1, 1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
