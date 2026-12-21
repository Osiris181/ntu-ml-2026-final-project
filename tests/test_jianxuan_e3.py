"""Leakage checks for 龔建瑄's Random Forest E3 features and beta-alpha model."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e3.features_e3 import (
    BETA_FEATURES, CHOPPY_FEATURES, VSA_KLINE_FEATURES, daily_mean_return, stock_features_e3, strict_prior_return,
)
from members.jianxuan.e3.train_e3 import beta_alpha_scores, soft_weights

OPEN, HIGH, LOW, CLOSE, VOLUME = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close", "price:成交股數"
FEATURES = list(VSA_KLINE_FEATURES + CHOPPY_FEATURES)


def synthetic_market(n_dates=40, stocks=("1101", "2330")):
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    rows = []
    for stock in stocks:
        close = 100 * np.cumprod(1 + rng.normal(0, 0.02, n_dates))
        for i, d in enumerate(dates):
            o = close[i] * (1 + rng.normal(0, 0.01))
            rows.append({"stock_id": stock, "date": d, OPEN: o, CLOSE: close[i],
                         HIGH: max(o, close[i]) * 1.01, LOW: min(o, close[i]) * 0.99,
                         VOLUME: float(rng.integers(1_000, 5_000))})
    market = pd.DataFrame(rows)
    rel_vol = market[["stock_id", "date"]].assign(relative_volume_20d=1.5)
    return market, rel_vol, dates


class StockFeatureLeakageTests(unittest.TestCase):
    def test_mutating_day_t_and_later_never_changes_features_up_to_t(self):
        market, rel_vol, dates = synthetic_market()
        base = stock_features_e3(market, rel_vol).set_index(["stock_id", "date"])
        for t in (dates[25], dates[30]):
            changed = market.copy()
            later = changed["date"] >= t
            changed.loc[later, [OPEN, HIGH, LOW, CLOSE, VOLUME]] = 99999.0
            after = stock_features_e3(changed, rel_vol).set_index(["stock_id", "date"])
            keep = base.index.get_level_values("date") <= t
            pd.testing.assert_frame_equal(base.loc[keep, FEATURES], after.loc[keep, FEATURES])
            # Sanity: the mutation does reach t+1, so the check above is not vacuous.
            nxt = after.index.get_level_values("date") == dates[dates.get_loc(t) + 1]
            self.assertFalse(base.loc[nxt, "body_ratio"].equals(after.loc[nxt, "body_ratio"]))

    def test_formulas_on_previous_session(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        market = pd.DataFrame({"stock_id": "2330", "date": dates, OPEN: 100.0, CLOSE: 102.0,
                               HIGH: 105.0, LOW: 98.0, VOLUME: 1000.0})
        rel_vol = market[["stock_id", "date"]].assign(relative_volume_20d=2.0)
        row = stock_features_e3(market, rel_vol).set_index("date").loc[dates[1]]
        self.assertAlmostEqual(row["body_ratio"], 2 / 7, places=6)
        self.assertAlmostEqual(row["signed_body_ratio"], 2 / 7, places=6)
        self.assertAlmostEqual(row["upper_shadow_ratio"], 3 / 7, places=6)
        self.assertAlmostEqual(row["lower_shadow_ratio"], 2 / 7, places=6)
        self.assertAlmostEqual(row["churn_body"], 2 * (1 - 2 / 7), places=6)
        self.assertAlmostEqual(row["vsa_absorption"], 2 / (7 / 100 + 0.005), places=4)
        self.assertAlmostEqual(row["vol_marubozu_thrust"], 2 * (2 / 7) * 0.02, places=6)
        self.assertTrue(np.isnan(stock_features_e3(market, rel_vol).set_index("date").loc[dates[0], "body_ratio"]))

    def test_choppiness_counts_reversals(self):
        dates = pd.bdate_range("2024-01-01", periods=8)
        closes = [100, 101, 100, 101, 100, 101, 101, 101]   # alternating, then flat
        market = pd.DataFrame({"stock_id": "2330", "date": dates, OPEN: 100.0, CLOSE: closes,
                               HIGH: 102.0, LOW: 99.0, VOLUME: [9, 8, 7, 6, 5, 4, 3, 2]})
        rel_vol = market[["stock_id", "date"]].assign(relative_volume_20d=1.0)
        out = stock_features_e3(market, rel_vol).set_index("date")
        self.assertEqual(out.loc[dates[6], "choppiness_5d"], 4)   # changes t-5..t-1: +,-,+,-,+
        self.assertEqual(out.loc[dates[6], "vol_shrinking_3d"], 1)


class GlobalTimingTests(unittest.TestCase):
    def test_strict_prior_never_uses_same_date_row(self):
        g = pd.DataFrame({"date": pd.to_datetime(["2025-07-01", "2025-07-02", "2025-07-03"]),
                          "^KS11": [100.0, 110.0, 1e6]})
        out = strict_prior_return(pd.Series(pd.to_datetime(["2025-07-03", "2025-07-14"])), g, "^KS11")
        self.assertAlmostEqual(out[0], 0.10)        # 07-02 vs 07-01; the 07-03 row is ignored
        self.assertTrue(np.isnan(out[1]))           # older than five days


class BetaAlphaLeakageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        dates = pd.bdate_range("2024-01-01", periods=60)
        self.train_dates, self.valid_dates = dates[:40], dates[40:]
        def rows(ds):
            f = pd.DataFrame([(s, d) for d in ds for s in ("1101", "2330", "2454")], columns=["stock_id", "date"])
            f[OPEN] = 100.0
            f[CLOSE] = 100 * (1 + rng.normal(0, 0.02, len(f)))
            return f
        self.train, self.valid = rows(self.train_dates), rows(self.valid_dates)
        self.x_train, self.x_valid = rng.normal(size=(len(self.train), 4)), rng.normal(size=(len(self.valid), 4))
        self.daily = pd.DataFrame(rng.normal(size=(len(dates), len(BETA_FEATURES))), columns=list(BETA_FEATURES))
        self.daily.insert(0, "date", dates)

    def test_validation_returns_never_affect_predictions(self):
        base = beta_alpha_scores(self.train, self.valid, self.x_train, self.x_valid, self.daily, seed=42)
        changed = self.valid.copy()
        changed[CLOSE] = 99999.0                  # validation-day returns (and so daily means) change
        after = beta_alpha_scores(self.train, changed, self.x_train, self.x_valid, self.daily, seed=42)
        for name in base:
            np.testing.assert_allclose(base[name], after[name], rtol=1e-12, atol=1e-15)  # parallel tree averaging order
        # Beta is one value per validation date.
        beta = pd.Series(base["beta_hat_ridge"]).groupby(self.valid["date"].to_numpy()).nunique()
        self.assertTrue((beta == 1).all())

    def test_daily_target_uses_training_dates_only(self):
        rbar = daily_mean_return(self.train)
        self.assertTrue(set(rbar.index) <= set(self.train_dates))
        self.assertFalse(set(rbar.index) & set(self.valid_dates))


class SoftWeightTests(unittest.TestCase):
    def test_weights_have_mean_one_and_dayvol_is_per_training_day(self):
        train = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"] * 2)})
        r = np.array([0.01, -0.03, 0.001, 0.0])
        w = soft_weights(train, r)
        for values in w.values():
            self.assertAlmostEqual(values.mean(), 1.0)
        ratio = w["clf_sqrt_dayvol_weight"] / w["clf_sqrt_weight"]
        self.assertAlmostEqual(ratio[0] / ratio[2], 0.02 / 0.0005)   # day means of |r|


if __name__ == "__main__":
    unittest.main()
