"""Dummy panel only. Real model fits are restricted to the remote GPU pipeline."""
import unittest
import numpy as np
import pandas as pd
import torch

from members.jianxuan.stage11.remote_b import StockMixer, SEED_PAIRS, blend_scaled, panelize, surrogate_loss


class MixerTest(unittest.TestCase):
    def test_mask_alignment_and_seed_average(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2020-01-02","2020-01-01","2020-01-02"]),
                              "stock_id":["c","b","a"]})
        x, mask, keys = panelize(frame, np.arange(6).reshape(3,2), ["a","b","c"])
        np.testing.assert_array_equal(x[keys], np.arange(6).reshape(3,2))
        net = StockMixer(2,3).eval()
        with torch.no_grad():
            pred = net(torch.tensor(x),torch.tensor(mask))
            x[~mask] = 99999
            np.testing.assert_array_equal(pred.numpy(), net(torch.tensor(x),torch.tensor(mask)).numpy())
        self.assertTrue(torch.all(pred[~torch.tensor(mask)]==0))
        rng = np.random.default_rng(42)
        values = {s:rng.normal(size=5) for pair in SEED_PAIRS.values() for s in pair}
        self.assertEqual(len(values), 10)
        paired = [(values[a]+values[b])/2 for a,b in SEED_PAIRS.values()]
        np.testing.assert_allclose(np.mean(paired,axis=0),np.mean(list(values.values()),axis=0))

    def test_surrogate_backward_and_normalization(self):
        torch.manual_seed(42)
        x = torch.randn(1, 100, 7)
        present = torch.ones((1, 100), dtype=torch.bool)
        present[:, -2:] = False
        returns = torch.randn((1,100)) * 0.02
        alpha = returns - returns[present].mean()
        model = StockMixer(7,100)
        scores = model(x, present)
        loss = surrogate_loss(scores, present, alpha, model)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(model.head.weight.grad.abs().sum()), 0.)
        norm = pd.DataFrame({"date": ["d"] * 10, "stock_id": ["a","b"] * 5,
                             "seed": np.repeat(list(SEED_PAIRS), 2),
                             "rf": np.arange(1,11, dtype=float), "stockmixer": np.arange(10,dtype=float)-5})
        average = norm.groupby("stock_id")[["rf","stockmixer"]].mean()
        rf_rms, nn_rms = np.sqrt(average.pow(2).mean())
        expected = .5 * (average.rf + average.stockmixer * rf_rms / nn_rms)
        observed = blend_scaled(norm).groupby(norm.stock_id).mean()
        np.testing.assert_allclose(observed, expected)
        np.testing.assert_allclose(blend_scaled(norm.assign(rf=0, stockmixer=0)), 0.)
