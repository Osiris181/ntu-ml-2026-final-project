"""Checks for 龔建瑄's E5 industry features (no network access)."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e5.train_e5 import RELATIVE_SOURCES, add_industry_features


class IndustryFeatureTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        rng = np.random.default_rng(4)
        self.features = pd.DataFrame([(s, d) for d in dates for s in ("2330", "2303", "2881")], columns=["stock_id", "date"])
        for c in RELATIVE_SOURCES:
            self.features[c] = rng.normal(size=len(self.features))
        self.industry = pd.Series({"2330": "半導體業", "2303": "半導體業", "2881": "金融保險業"})

    def test_relative_to_same_date_industry_mean(self):
        out, onehot, relative = add_industry_features(self.features, self.industry)
        row = out.iloc[0]
        peers = out[(out.date == row.date) & out.stock_id.isin(["2330", "2303"])]
        self.assertAlmostEqual(row["ind_rel_intraday_return_1d"], row["intraday_return_1d"] - peers["intraday_return_1d"].mean())
        self.assertTrue((out.loc[out.stock_id == "2881", "ind_rel_daily_return_1d"] == 0).all())   # singleton industry
        self.assertEqual(set(onehot), {"industry=半導體業", "industry=金融保險業"})

    def test_other_dates_do_not_affect_a_date(self):
        base, _, relative = add_industry_features(self.features, self.industry)
        changed = self.features.copy()
        last = changed["date"].max()
        changed.loc[changed["date"] == last, list(RELATIVE_SOURCES)] = 99999.0
        after, _, _ = add_industry_features(changed, self.industry)
        keep = base["date"] < last
        pd.testing.assert_frame_equal(base.loc[keep, list(relative)], after.loc[keep, list(relative)])


if __name__ == "__main__":
    unittest.main()
