"""Stage 11 price-feature regression checks, discoverable with unittest."""
import unittest

from members.jianxuan.stage11 import test_features_s11 as checks


class PriceFeatureTests(unittest.TestCase):
    def test_prediction_day_ohlc_mutation(self):
        checks.test_mutating_target_prices_cannot_change_any_feature()

    def test_stock_session_formulas(self):
        checks.test_compounding_ranks_structure_and_stock_session_alignment()
