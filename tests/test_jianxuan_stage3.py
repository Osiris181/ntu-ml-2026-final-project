import unittest

import numpy as np
import pandas as pd

from members.jianxuan.stage3.s3_1_institutional_5d import SOURCES, VOLUME, institutional_5d

from members.jianxuan.stage3.s3_2_risk_profile import NEW_FIELDS, risk_profile

from members.jianxuan.stage3 import s3_3_dealer_flows as dealer
from members.jianxuan.stage3.s3_4_futures_kospi import futures_kospi


class Institutional5dTests(unittest.TestCase):
    def test_uses_sessions_t_minus_6_to_t_minus_2_only(self):
        dates = pd.bdate_range("2021-01-04", periods=10)
        market = pd.DataFrame({"stock_id": "A", "date": dates, VOLUME: 100.0})
        for column in SOURCES.values():
            market[column] = np.arange(10, dtype=float)
        out = institutional_5d(market)
        self.assertTrue(out["foreign_net_buy_ratio_5d"].iloc[:6].isna().all())
        self.assertAlmostEqual(out["foreign_net_buy_ratio_5d"].iloc[6], (0 + 1 + 2 + 3 + 4) / 500)
        changed = market.copy()
        changed.loc[changed.index[-2:], list(SOURCES.values())] = 1e9      # sessions t-1 and t
        changed.loc[changed.index[-2:], VOLUME] = 1.0
        pd.testing.assert_frame_equal(out, institutional_5d(changed))


class RiskProfileTests(unittest.TestCase):
    def test_uses_only_previous_sessions(self):
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2021-01-04", periods=70)
        market = pd.DataFrame([(s, d) for d in dates for s in ("A", "B", "C")], columns=["stock_id", "date"])
        market["etl:adj_close"] = 100 * np.exp(rng.normal(scale=0.02, size=len(market)).cumsum() / 10)
        market["etl:adj_open"] = market["etl:adj_close"] * (1 + rng.normal(scale=0.01, size=len(market)))
        base = risk_profile(market)
        changed = market.copy()
        last = changed["date"] == dates[-1]
        changed.loc[last, ["etl:adj_close", "etl:adj_open"]] = [[500.0, 50.0]] * int(last.sum())   # day t itself
        pd.testing.assert_frame_equal(base, risk_profile(changed))
        final = base.loc[base["date"] == dates[-1], list(NEW_FIELDS)]
        self.assertTrue(final.notna().all().all())
        self.assertTrue(base.loc[base["date"] == dates[20], "idio_vol_20d"].isna().all())          # needs 20 returns before t
        a = market.loc[market["stock_id"] == "A"].reset_index(drop=True)
        expected = (a["etl:adj_close"] / a["etl:adj_open"] - 1).iloc[-21:-1].std()
        self.assertAlmostEqual(base.loc[(base["stock_id"] == "A") & (base["date"] == dates[-1]), "intraday_vol_20d"].item(), expected)


class DealerAndGlobalTests(unittest.TestCase):
    def test_dealer_ratio_uses_session_t_minus_2(self):
        dates = pd.bdate_range("2021-01-04", periods=5)
        market = pd.DataFrame({"stock_id": "A", "date": dates, dealer.VOLUME: [100.0, 200.0, 0.0, 400.0, 500.0]})
        for column in dealer.SOURCES.values():
            market[column] = [10.0, 20.0, 30.0, 40.0, 50.0]
        out = dealer.dealer_flows(market)["dealer_hedge_net_buy_ratio"]
        self.assertTrue(out.iloc[:2].isna().all())
        self.assertAlmostEqual(out.iloc[2], 0.1)
        self.assertAlmostEqual(out.iloc[3], 0.1)
        self.assertTrue(np.isnan(out.iloc[4]))                              # zero volume at t-2

    def test_global_fields_use_rows_strictly_before_t(self):
        market = pd.DataFrame({"stock_id": "A", "date": pd.to_datetime(["2021-01-06", "2021-01-07", "2021-01-20"])})
        glob = pd.DataFrame({"date": pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07"]),
                             "^KS11": [100.0, 110.0, 121.0, 999.0], "TX_OI": [-5.0, -7.0, -4.0, 50.0]})
        out = futures_kospi(market, glob)
        self.assertAlmostEqual(out.loc[0, "kospi_return"], 0.1)             # 01-05 vs 01-04, not the 01-06 row
        self.assertEqual(out.loc[0, "tx_oi"], -7.0)
        self.assertEqual(out.loc[1, "tx_oi_change"], 3.0)
        self.assertTrue(out.loc[2, list(out.columns[2:])].isna().all())     # older than five calendar days


if __name__ == "__main__":
    unittest.main()
