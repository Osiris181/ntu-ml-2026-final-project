"""Leakage and preprocessing checks for 龔建瑄's Random Forest E2 features."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e2.features_e2 import E2Preprocessor, add_derived_features, add_kline_features, us_overnight_features
from shared.preprocessing import F0_FEATURES, NUMERIC_FEATURES


def tiny_f0(n_dates=8, stocks=("1101", "2330")):
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    rows = []
    rng = np.random.default_rng(0)
    for stock in stocks:
        for d in dates:
            row = {name: rng.normal() for name in NUMERIC_FEATURES}
            row.update(stock_id=stock, date=d, day_of_week=d.day_name())
            rows.append(row)
    return pd.DataFrame(rows)


class DerivedFeatureTests(unittest.TestCase):
    def test_rolling_features_do_not_use_future_rows(self):
        f0 = tiny_f0()
        base = add_derived_features(f0)
        changed = f0.copy()
        last = changed["date"].max()
        changed.loc[changed["date"] == last, NUMERIC_FEATURES] = 999.0
        after = add_derived_features(changed)
        earlier = base["date"] < last
        cols = ["foreign_net_buy_ma3", "foreign_net_buy_ma5", "trust_net_buy_ma5", "vix_diff_1d", "rank_intraday_return_1d"]
        pd.testing.assert_frame_equal(base.loc[earlier, cols], after.loc[earlier, cols])

    def test_overnight_gap_formula(self):
        f0 = tiny_f0(n_dates=1, stocks=("1101",))
        f0["daily_return_1d"], f0["intraday_return_1d"] = 0.05, 0.02  # close/prev_close, close/open
        gap = add_derived_features(f0)["overnight_gap_1d"].iloc[0]
        self.assertAlmostEqual(gap, 1.05 / 1.02 - 1)


class KlineFeatureTests(unittest.TestCase):
    def test_uses_previous_session_only_and_formula(self):
        dates = pd.bdate_range("2024-01-01", periods=25)
        market = pd.DataFrame({"stock_id": "2330", "date": dates,
                               "etl:adj_open": 100.0, "etl:adj_close": 101.0,
                               "etl:adj_high": 104.0, "etl:adj_low": 98.0})
        features = market[["stock_id", "date"]].assign(relative_volume_20d=2.0)
        base = add_kline_features(features, market).set_index("date")
        row = base.loc[dates[1]]
        self.assertAlmostEqual(row["upper_shadow_ratio"], 3 / 6)   # (104-101)/(104-98)
        self.assertAlmostEqual(row["lower_shadow_ratio"], 2 / 6)   # (100-98)/(104-98)
        self.assertAlmostEqual(row["vol_spike_lower_shadow"], 2 * 2 / 6)
        self.assertAlmostEqual(row["churn_body"], 2 * (1 - 1 / 6))            # body |101-100| / range 6
        self.assertAlmostEqual(row["vsa_absorption"], 2 / (6 / 100 + 0.005))
        self.assertTrue(np.isnan(base.loc[dates[19], "dist_to_20d_high"]))   # only 19 prior sessions
        self.assertAlmostEqual(base.loc[dates[20], "dist_to_20d_high"], 101 / 104 - 1)
        changed = market.copy()
        changed.loc[changed["date"] == dates[-1], ["etl:adj_high", "etl:adj_low"]] = (999.0, 1.0)
        after = add_kline_features(features, changed).set_index("date")
        pd.testing.assert_frame_equal(base.loc[dates[:-1]], after.loc[dates[:-1]])  # same-day values never used


class UsOvernightTests(unittest.TestCase):
    def test_same_row_then_fallback_with_max_age(self):
        g = pd.DataFrame({"date": pd.to_datetime(["2025-07-02", "2025-07-03", "2025-07-07"]),
                          "^IXIC": [100.0, 110.0, 99.0], "^GSPC": [10.0, 11.0, 12.0], "^VIX": [20.0, 25.0, 30.0]})
        dates = pd.Series(pd.to_datetime(["2025-07-03", "2025-07-04", "2025-07-07", "2025-07-14"]))
        out = us_overnight_features(dates, g).set_index("date")
        self.assertAlmostEqual(out.loc["2025-07-03", "us_nasdaq_overnight"], 0.10)   # same-date row
        self.assertAlmostEqual(out.loc["2025-07-04", "us_nasdaq_overnight"], 0.10)   # no row: earlier row only
        self.assertAlmostEqual(out.loc["2025-07-07", "us_vix_change_overnight"], 0.05)
        self.assertTrue(np.isnan(out.loc["2025-07-14", "us_sp500_overnight"]))      # older than five days


class PreprocessorTests(unittest.TestCase):
    def test_fit_ignores_validation_and_modes(self):
        train, valid = tiny_f0(), tiny_f0()
        train["extra"], valid["extra"] = 1.0, 1e6
        prep = E2Preprocessor(("extra",), "prefix").fit(train)
        median_before = prep.medians_["extra"]
        prep.transform(valid)
        self.assertEqual(prep.medians_["extra"], median_before)
        cols = prep.transform(valid).columns
        self.assertFalse(any(c.startswith("stock_id=") for c in cols))
        self.assertIn("code_prefix=23", cols)
        dropped = E2Preprocessor((), "drop").fit_transform(train[list(F0_FEATURES)])
        self.assertFalse(any(c.startswith(("stock_id=", "code_prefix=")) for c in dropped.columns))


if __name__ == "__main__":
    unittest.main()
