"""Training alignment, causal roster construction, and frozen replay tests."""

import unittest

import numpy as np
import pandas as pd

from c1_common import ARMS, KEYS, LOCAL, MODELS, PREDICTIONS, digest, read_json, roster, table
from c1_model import GLOBAL, MEANS, RELATIVE, STOCK, Preprocessor, complete_roster, components, compose, representations
from members.zhenci.ridge_regression.w3.score import compare
from members.zhenci.ridge_regression.w4.train import fit_weighted, weights_for
from members.zhenci.cross_sectional.c1.generate_predictions import infer
from audit import EMPTY, GLOBAL_COLUMNS
from w3_import import fix_sessions
from shared.evaluation import CLOSE, OPEN
from shared.features import build_f0_dataset
from shared.preprocessing import F0_FEATURES


class TestC1(unittest.TestCase):
    def synthetic(self):
        ids = [f"{n:04d}" for n in range(50)]
        days = pd.date_range("2025-01-06", periods=3, freq="D")
        keys = pd.MultiIndex.from_product([days, ids + ["0060"]], names=["date", "stock_id"]).to_frame(index=False)
        values = {c: np.arange(len(keys), dtype=float) / 100 for c in STOCK}
        globals_ = {c: keys.date.map(dict(zip(days, [-.05, np.nan, .05]))) for c in GLOBAL}
        features = keys.assign(**values, **globals_, day_of_week=keys.date.dt.day_name())
        target = keys.assign(realized_return=np.arange(len(keys)) / 10000)
        return features, target, ids

    def fitted(self, raw, target, ids):
        target_features = raw.loc[raw.stock_id.isin(ids)]
        market, stock, _ = representations(raw, target_features, ids)
        truth, day = components(target, ids)
        output = {}
        for part, inputs, y in (("market", market, day.mu), ("stock", stock, truth.residual)):
            pre = Preprocessor(part).fit(inputs)
            x = pre.transform(inputs)
            w = weights_for(inputs.date, "2025-01-08", 1.)[1]
            one = np.ones(len(x))
            output[part] = {"pre": pre, "uniform": fit_weighted(x, y.to_numpy(), one)[0],
                            "recent": fit_weighted(x, y.to_numpy(), w)[0]}
        return output

    def test_target_identity_and_independent_market_aggregation(self):
        raw, labels, ids = self.synthetic()
        features = raw.loc[raw.stock_id.isin(ids)]
        # A target without a realized label still contributes its eligible F0.
        labels = labels.drop(labels.index[0])
        end, coverage = components(labels, ids)
        np.testing.assert_allclose(end.mu + end.residual, end.realized_return)
        self.assertEqual(coverage.target_outcomes.tolist(), [49, 50, 50])
        market, stock, counts = representations(raw, features, ids)
        self.assertEqual(len(market), 3)
        self.assertEqual(len(stock), len(raw))
        self.assertEqual(counts.iloc[0, 1], 50)
        self.assertAlmostEqual(market.iloc[0][MEANS[0]], features.iloc[:50][STOCK[0]].mean())
        self.assertAlmostEqual(stock.iloc[0][RELATIVE[0]], raw.iloc[0][STOCK[0]] - market.iloc[0][MEANS[0]])
        self.assertNotIn("stock_id", market)
        self.assertTrue(set(GLOBAL).isdisjoint(stock))

    def test_missing_values_and_conflicting_global_data(self):
        raw, _, ids = self.synthetic()
        features = raw.loc[raw.stock_id.isin(ids)].copy()
        features.loc[features.date.eq(features.date.min()), STOCK[0]] = np.nan
        market, stock, counts = representations(raw, features, ids)
        self.assertTrue(pd.isna(market.iloc[0][MEANS[0]]))
        self.assertEqual(counts.iloc[0, 1], 0)
        self.assertTrue(stock.loc[stock.date.eq(stock.date.min()), RELATIVE[0]].isna().all())
        features.iloc[0, features.columns.get_loc(GLOBAL[0])] = 123
        with self.assertRaises(ValueError):
            representations(raw, features, ids)
        with self.assertRaises(ValueError):
            representations(raw, features.iloc[1:], ids)

    def test_training_only_preprocessing_and_normalization(self):
        raw, _, ids = self.synthetic()
        train = raw.loc[raw.date.lt(raw.date.max())]
        market, stock, _ = representations(train, train.loc[train.stock_id.isin(ids)], ids)
        pre = Preprocessor("stock").fit(stock)
        saved = dict(pre.state)
        newer = stock.iloc[[0]].assign(stock_id="unseen", **{RELATIVE[0]: 100000})
        encoded = pre.transform(newer)
        self.assertEqual(pre.state, saved)
        self.assertEqual(float(encoded.filter(like="stock_id=").sum(axis=1).item()), 0.)
        market_w = weights_for(market.date, "2025-01-07", 1)[1]
        stock_w = weights_for(stock.date, "2025-01-07", 1)[1]
        self.assertAlmostEqual(market_w.mean(), 1.)
        self.assertAlmostEqual(stock_w.mean(), 1.)
        with self.assertRaises(ValueError):
            weights_for(raw.date, "2025-01-07", 1)

    def test_centering_shared_threshold_and_outcome_isolation(self):
        raw, y, ids = self.synthetic()
        fitted = self.fitted(raw, y, ids)
        fixed = raw.loc[raw.stock_id.isin(ids)].reset_index(drop=True)
        first, _ = compose(fixed, ids, fitted, .001)
        # Attach then mutate evaluation labels without touching pre-open F0 or fit state.
        changed = fixed.assign(realized_return=np.linspace(-100, 100, len(fixed)), y=1)
        for original, edited in zip(representations(fixed, fixed, ids), representations(changed, changed, ids)):
            pd.testing.assert_frame_equal(original, edited)
        second, _ = compose(changed, ids, fitted, .001)
        pd.testing.assert_frame_equal(first, second)
        b = first.loc[first.arm.str.endswith("-B")]
        np.testing.assert_allclose(b.groupby(["date", "arm"]).predicted_relative.mean(), 0, atol=1e-14)
        np.testing.assert_allclose(b.groupby(["date", "arm"]).predicted_return.mean(),
                                   b.groupby(["date", "arm"]).predicted_market.first(), atol=1e-14)
        self.assertEqual(b.groupby("date").decision_threshold.nunique().tolist(), [1, 1, 1])
        self.assertEqual(b.groupby("date").decision_threshold.first().tolist(), [.001, 0., -.001])
        self.assertTrue(set(first.predicted_y).issubset({0, 1}))

    def test_suspended_snapshot_uses_only_prior_sessions_and_keeps_closed_global_row(self):
        days = pd.to_datetime(["2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27", "2026-10-28"])
        market = pd.DataFrame({c: 10. for c in EMPTY}, index=range(len(days))).assign(date=days, stock_id="2330")
        market.loc[0, CLOSE] = 12.
        market.loc[[1, 2], list(EMPTY)] = -1.
        market = market.drop(index=3)
        globals_ = pd.DataFrame({c: 20. for c in GLOBAL_COLUMNS}, index=range(len(days))).assign(date=days)
        globals_.loc[2, "^VIX"] = 25.
        clean, idx = fix_sessions(market, globals_)
        history = build_f0_dataset(clean, idx)
        snap, rebuilt = complete_roster(history, [days[3]], ["2330"], clean, idx)
        clean.loc[4, CLOSE] = 9999.
        changed, _ = complete_roster(history, [days[3]], ["2330"], clean, idx)
        pd.testing.assert_frame_equal(snap, changed)
        self.assertEqual(len(rebuilt), 1)
        self.assertAlmostEqual(snap.intraday_return_1d.item(), .2)
        self.assertAlmostEqual(snap.vix_normalized.item(), .25)
        self.assertFalse(clean.date.eq(days[3]).any())

    def test_daily_official_decomposition(self):
        day = pd.Timestamp("2025-02-04")
        keys = pd.DataFrame({"stock_id": ["001", "002"], "date": day})
        p = keys.assign(arm="forecast", predicted_y=np.array([1, 0], dtype=np.uint8))
        price = keys.assign(**{OPEN: [10., 10.], CLOSE: [11., 8.]})
        detail, _ = compare({"test": [day]}, p, price, full_day=False)
        self.assertAlmostEqual(detail.official_score.item(), .15)
        self.assertAlmostEqual((detail.market_direction + detail.stock_selection).item(), .15)

    def test_repeated_fit_and_phase2_predictions(self):
        duplicate = LOCAL / "frozen_repeat"
        second = LOCAL / "predictions_repeat"
        if not (second / "manifest.json").is_file():
            self.skipTest("Generate a repeated fit and replay first")
        for scope in ("final", "2023_october", "2024_october", "2025_october"):
            for file in read_json(MODELS / scope / "manifest.json")["model_files_sha256"]:
                self.assertEqual(digest(MODELS / scope / file), digest(duplicate / scope / file))
        for name in ("historical_matched.csv", "historical_full_c1_roster.csv", "phase2_predictions.csv"):
            self.assertEqual(digest(PREDICTIONS / name), digest(second / name))

    def test_shadow_template_hashes_and_cutoff(self):
        past = sorted((LOCAL / "shadow/retrospective").glob("2026-12-01_*"))
        if not past:
            self.skipTest("Run the December 1 shadow smoke example first")
        folder = past[-1]
        record = read_json(folder / "manifest.json")
        self.assertEqual(record["status"], "retrospective_or_late")
        self.assertEqual(len(record["arms"]), 11)
        continuous = folder / record["extra_forecasts"]["csv"]
        self.assertEqual(digest(continuous), record["extra_forecasts"]["sha256"])
        continuous = table(continuous)
        self.assertEqual(continuous.groupby("arm").size().to_list(), [50] * 4)
        self.assertTrue(continuous.predicted_return.notna().all())
        ids, _ = roster()
        replay = table(PREDICTIONS / "phase2_predictions.csv")
        for arm in ARMS:
            key = arm + "-B"
            saved = pd.read_csv(folder / f"{key}.csv", dtype={"id": str})
            self.assertEqual(saved.columns.tolist(), ["id", "2026-12-01"])
            self.assertEqual(saved.id.tolist(), ids)
            known = replay.loc[replay.arm.eq(key) & replay.date.eq("2026-12-01")]
            np.testing.assert_array_equal(saved["2026-12-01"], known.predicted_y)
            self.assertEqual(digest(folder / f"{key}.csv"), record["arms"][key]["csv_sha256"])
        raw = table(folder / "corrected_f0.csv")
        with self.assertRaises(ValueError):
            infer(raw.assign(date=pd.Timestamp("2026-10-31")), MODELS, "final", ids)


if __name__ == "__main__":
    unittest.main()
