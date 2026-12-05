import json
import unittest

import numpy as np
import pandas as pd

from members.jianxuan.final import model as m
from members.jianxuan.final.features import ALPHA_EXTRA, add_all_stock_keys, clean_update, relative_features, vsa_kline_features
from members.jianxuan.final.save_model import training_rows
from shared.preprocessing import NUMERIC_FEATURES


def synthetic(n_dates=30, n_stocks=10, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    rows = pd.DataFrame([(str(1000 + s), d) for d in dates for s in range(n_stocks)], columns=["stock_id", "date"])
    for name in (*NUMERIC_FEATURES, *ALPHA_EXTRA):
        rows[name] = rng.normal(size=len(rows))
    rows["day_of_week"] = rows["date"].dt.day_name()
    rows[m.OPEN] = 100.0
    rows[m.CLOSE] = 100.0 * (1 + 0.01 * rows["intraday_return_1d"] + rng.normal(scale=0.002, size=len(rows)))
    return rows


class FinalModelTests(unittest.TestCase):
    def setUp(self):
        self.old = m.RF_PARAMS
        m.RF_PARAMS = {**self.old, "min_samples_leaf": 5, "n_estimators": 50, "n_jobs": 1}

    def tearDown(self):
        m.RF_PARAMS = self.old

    def test_top_half_marks_half_of_each_date(self):
        dates = ["d1"] * 4 + ["d2"] * 5
        scores = [0.1, 0.4, 0.3, 0.2, 5, 4, 3, 2, 1]
        self.assertEqual(m.top_half_by_day(dates, scores).tolist(), [0, 1, 1, 0, 1, 1, 0, 0, 0])
        with self.assertRaises(ValueError):
            m.top_half_by_day(["d"], [np.nan])

    def test_both_configs_fit_on_training_rows_only_and_learn_signal(self):
        data = synthetic()
        cut = data["date"].unique()[20]
        train, valid = data[data["date"] < cut], data[data["date"] >= cut].drop(columns=[m.OPEN, m.CLOSE])
        for config_id in m.CONFIGS:
            with self.subTest(config_id):
                fitted = m.fit(train, 42, config_id)
                self.assertTrue(np.array_equal(fitted.scores(valid), m.fit(train, 42, config_id).scores(valid)))
                pred = fitted.predict(valid)
                self.assertTrue((pd.Series(pred).groupby(valid["date"].to_numpy()).sum() == 5).all())
                self.assertGreater(valid.loc[pred == 1, "intraday_return_1d"].mean(),
                                   valid.loc[pred == 0, "intraday_return_1d"].mean())
                state = json.dumps(fitted.preprocessor.to_state())
                fitted.scores(valid.assign(intraday_return_1d=1e6, body_ratio=1e6))
                self.assertEqual(state, json.dumps(fitted.preprocessor.to_state()))
                restored = m.FinalPreprocessor.from_state(json.loads(state))
                pd.testing.assert_frame_equal(fitted.preprocessor.transform(valid), restored.transform(valid))

    def test_alpha_drops_globals_and_weekday_and_uses_day_demeaned_target(self):
        data = synthetic()
        fitted = m.fit(data, 42, "alpha__top_half")
        names = fitted.preprocessor.feature_names_
        self.assertFalse(any(n in m.CONFIGS["alpha__top_half"].drop or n.startswith("day_of_week=") for n in names))
        self.assertEqual(names[-len(ALPHA_EXTRA):], list(ALPHA_EXTRA))
        target, _ = m.training_target(data, m.CONFIGS["alpha__top_half"])
        self.assertTrue(np.all(np.abs(target) <= 0.04))
        self.assertLess(abs(pd.Series(target).groupby(data["date"].to_numpy()).mean()).max(), 0.01)
        regressor = m.fit(data, 42, "regressor__top_half").preprocessor.feature_names_
        self.assertTrue(any(n.startswith("day_of_week=") for n in regressor))

    def test_extra_features_use_only_previous_sessions(self):
        dates = pd.bdate_range("2021-01-04", periods=25)
        market = pd.DataFrame({"stock_id": "A", "date": dates, "etl:adj_open": 10.0, "etl:adj_high": 11.0,
                               "etl:adj_low": 9.0, "etl:adj_close": 10.5})
        f0 = market[["stock_id", "date"]].assign(relative_volume_20d=1.0, daily_return_1d=0.01, taiex_return=0.0,
                                                  intraday_return_1d=0.0, foreign_net_buy_ratio=0.0)
        base = vsa_kline_features(market, f0)
        changed = market.copy()
        changed.loc[changed.index[-1], ["etl:adj_close", "etl:adj_high"]] = [50.0, 60.0]   # last day's own prices
        pd.testing.assert_frame_equal(base, vsa_kline_features(changed, f0))
        self.assertTrue(np.isnan(base.loc[0, "body_ratio"]))
        self.assertEqual(relative_features(f0)["rank_intraday_return_1d"].iloc[0], 1.0)

    def test_all_stock_keys_for_future_dates(self):
        market = pd.DataFrame({"stock_id": ["A", "B"], "date": pd.to_datetime(["2026-11-13"] * 2), "x": [1.0, 2.0]})
        out = add_all_stock_keys(market, ["2026-11-16"], ["A", "B"])
        self.assertEqual(len(out), 4)
        self.assertTrue(out.loc[out["date"] == "2026-11-16", "x"].isna().all())
        hist = pd.DataFrame({"stock_id": ["A", "A", "B", "B"], "x": 1.0,
                             "date": pd.to_datetime(["2026-11-12", "2026-11-16", "2026-11-12", "2026-11-13"])})
        self.assertEqual(len(add_all_stock_keys(hist, ["2026-11-13"], ["A", "B"])), 4)   # A halted: stays absent

    def test_clean_update_removes_placeholder_rows_only(self):
        cols = ["etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close", "price:成交股數", "RSI"]
        market = pd.DataFrame({"stock_id": "A", "date": pd.to_datetime(["2026-10-22", "2026-10-23", "2026-10-27"])})
        for c in cols:
            market[c] = [10.0, -1.0, 11.0]
        market.loc[2, "RSI"] = -1.0                                   # a lone -1 is not a placeholder row
        glob = pd.DataFrame({"date": market["date"], "^TWII": [100.0, -1.0, 101.0], "^VIX": [18.0, 19.0, 20.0],
                             "TX_OI": [-5.0, -1.0, -7.0]})
        m, g = clean_update(market, glob)
        self.assertEqual(m["date"].dt.day.tolist(), [22, 27])
        self.assertTrue(np.isnan(g.loc[1, "^TWII"]) and g.loc[1, "^VIX"] == 19.0 and g.loc[0, "TX_OI"] == -5.0)
        self.assertEqual(glob.loc[1, "^TWII"], -1.0)                  # input not modified
        market.loc[0, "etl:adj_close"] = 0.0
        with self.assertRaises(ValueError):
            clean_update(market, glob)

    def test_training_window_rules(self):
        ids = [str(i) for i in range(3)]
        market = pd.DataFrame([(s, pd.Timestamp(d)) for d in ("2025-12-31", "2026-01-02") for s in ids],
                              columns=["stock_id", "date"])
        self.assertEqual(training_rows(market, ids, "2025-12-31")["date"].max(), pd.Timestamp("2025-12-31"))
        with self.assertRaises(ValueError):
            training_rows(market, ids, "2026-09-01")
        with self.assertRaises(ValueError):
            training_rows(market, ids + ["missing"], "2025-12-31")


if __name__ == "__main__":
    unittest.main()
