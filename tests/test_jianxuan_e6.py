"""Timing checks for 龔建瑄's E6 US-sector features."""

import unittest

import numpy as np
import pandas as pd

from members.jianxuan.e6.features_e6 import us_sector_features


def us_table():
    dates = pd.to_datetime(["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-07"])
    rows = []
    for ticker in ("^SOX", "SPY"):
        for i, d in enumerate(dates):
            close = 100.0 + 10 * i + (5 if ticker == "^SOX" else 0)
            rows.append({"ticker": ticker, "us_date": d, "open": close - 1, "high": close + 1, "low": close - 2, "close": close})
    return pd.DataFrame(rows)


class UsSectorTimingTests(unittest.TestCase):
    def setUp(self):
        self.industry = pd.Series({"2330": "半導體業", "1101": "水泥工業"})
        self.keys = pd.DataFrame({"stock_id": ["2330", "1101", "2330", "2330"],
                                  "date": pd.to_datetime(["2025-07-03", "2025-07-03", "2025-07-07", "2025-07-20"])})

    def test_uses_us_session_strictly_before_taiwan_date(self):
        out = us_sector_features(self.keys, self.industry, us_table()).set_index(["stock_id", "date"])
        # Taiwan 07-03 uses US 07-02 (SOX 115 vs 105), never US 07-03.
        self.assertAlmostEqual(out.loc[("2330", pd.Timestamp("2025-07-03")), "us_sec_return"], 115 / 105 - 1)
        self.assertAlmostEqual(out.loc[("1101", pd.Timestamp("2025-07-03")), "us_sec_return"], 110 / 100 - 1)   # SPY default
        # Taiwan 07-07 (Monday) uses US 07-03, not the 07-07 session.
        self.assertAlmostEqual(out.loc[("2330", pd.Timestamp("2025-07-07")), "us_sec_return"], 125 / 115 - 1)
        self.assertTrue(np.isnan(out.loc[("2330", pd.Timestamp("2025-07-20")), "us_sec_return"]))   # > 5 days old

    def test_same_or_later_us_sessions_do_not_matter(self):
        base = us_sector_features(self.keys, self.industry, us_table())
        changed = us_table()
        changed.loc[changed["us_date"] >= "2025-07-03", ["open", "high", "low", "close"]] = 99999.0
        after = us_sector_features(self.keys, self.industry, changed)
        first = base["date"] == "2025-07-03"
        pd.testing.assert_frame_equal(base[first], after[first])


if __name__ == "__main__":
    unittest.main()
