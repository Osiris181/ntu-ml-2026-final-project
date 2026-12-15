import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

TRACK = Path(__file__).resolve().parents[1]
for directory in (TRACK / "combined", TRACK / "phase2_replay"):
    sys.path.insert(0, str(directory))

from common import ARMS, join_blocks
from prepare_inputs import f0_as_of, official_keys, SCHEDULE, tx_features
from score import CANDIDATES, daily_score, eligible_scopes, summarize
from acquire_replay import tx_archive
from shared.data_loader import MARKET_COLUMNS, load_metadata
from shared.preprocessing import F0_FEATURES


class ReplayTests(unittest.TestCase):
    def test_identical_blocks_and_declared_order(self):
        base = pd.DataFrame({**dict.fromkeys(F0_FEATURES, [0.0]), "stock_id": ["2330"],
                             "day_of_week": ["Monday"], "date": pd.to_datetime(["2026-11-16"])})
        tx = base[["date"]].assign(**dict.fromkeys(ARMS["M1-Lag"], np.nan))
        tx[ARMS["M1-Lag"][-1]] = 1
        mops = base[["stock_id", "date"]].assign(**dict.fromkeys(ARMS["N2-MOPS-retrospective"], 1.0))
        combined = join_blocks(base, "NM2-retrospective", tx, mops)
        self.assertEqual(list(combined.columns[1:]), [*F0_FEATURES, *ARMS["NM2-retrospective"]])
        pd.testing.assert_frame_equal(combined[list(ARMS["M1-Lag"])], tx[list(ARMS["M1-Lag"])])
        pd.testing.assert_frame_equal(combined[list(ARMS["N2-MOPS-retrospective"])],
                                      mops[list(ARMS["N2-MOPS-retrospective"])])
        with self.assertRaises(ValueError):
            join_blocks(base, "NM2-retrospective", tx, pd.concat([mops, mops]))

    def test_f0_invariant_to_target_and_future_values(self):
        stocks, _ = load_metadata(TRACK.parents[3] / "data")
        dates = pd.bdate_range("2026-10-01", "2026-11-18")
        raw = pd.MultiIndex.from_product([stocks, dates], names=["stock_id", "date"]).to_frame(index=False)
        raw = raw.assign(**dict.fromkeys(MARKET_COLUMNS, 1.0))
        series = pd.DataFrame({"date": dates, **dict.fromkeys(("^VIX", "^IXIC", "^GSPC", "^TWII"), np.arange(len(dates))+1)})
        target = pd.Timestamp("2026-11-16")
        keys = raw.loc[raw["date"].eq(target), ["stock_id", "date"]]
        x, src = f0_as_of(raw, series, keys, target, "2026-11-13")
        raw.loc[raw.date.ge(target), MARKET_COLUMNS] = 1e8
        series.loc[series.date.ge(target), "^TWII"] = -1e9
        other, next_src = f0_as_of(raw, series, keys, target, "2026-11-13")
        pd.testing.assert_frame_equal(x, other)
        pd.testing.assert_frame_equal(src, next_src)
        self.assertTrue(src["stock_t1"].lt(target).all())

    def test_actual_tx_roll_and_template_key_bases(self):
        stock_ids, _ = load_metadata(TRACK.parents[3] / "data")
        keys, metadata = official_keys(stock_ids)
        self.assertEqual(len(keys), 550)
        self.assertEqual(len(metadata), 11)
        self.assertTrue(keys.groupby("date")["stock_id"].nunique().eq(50).all())
        tx, previous = tx_features(tx_archive()[0])
        self.assertEqual(previous["2026-11-16"], "2026-11-13")
        self.assertEqual(previous["2026-11-30"], "2026-11-27")
        self.assertTrue((tx["source_trade_date"].to_numpy() < np.array(SCHEDULE)).all())
        self.assertIn("|202612|", tx.loc[tx.date.eq("2026-11-30"), "canonical_id"].item())

    def test_signed_score_and_cumulative(self):
        date = pd.Timestamp("2026-11-18")
        prices = pd.DataFrame({"date": [date], "stock_id": ["2330"], "etl:adj_open": [10.], "etl:adj_close": [9.]})
        pred = prices[["date", "stock_id"]].assign(predicted_y=np.array([0], dtype=np.uint8))
        self.assertAlmostEqual(daily_score(prices, pred)["official_score"], .1)
        rows = [{"scope": "test", "arm": name, "date": day, "official_score": value, "n_eval": 50, "accuracy": .5,
                 "predicted_up_rate": .5, "market_direction": 0., "stock_selection": value}
                for name in CANDIDATES for day, value in (("first", .1), ("second", -.05))]
        agg, _ = summarize(pd.DataFrame(rows))
        self.assertAlmostEqual(agg.iloc[0].cumulative, .05)
        self.assertAlmostEqual(agg.iloc[0].average_daily, .025)
        self.assertEqual(eligible_scopes({"local_outcome_available": False, "all_arms_coverage": True,
                                          "key_basis": "official_template"}), ())
        self.assertEqual(eligible_scopes({"local_outcome_available": True, "all_arms_coverage": True,
                                          "key_basis": "roster_proxy"}), ("roster_diagnostic",))


if __name__ == "__main__":
    unittest.main()
