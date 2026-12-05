"""Day-panel attention and the daily probability gate used by the RF rank expert."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

GATE = ["gate_volume", "gate_breadth", "vix_normalized", "sp500_return", "nasdaq_return"]
OPEN, CLOSE = "etl:adj_open", "etl:adj_close"


def predict_gate(train, valid):
    # The supplied market features are broadcast by date. Check that aggregation
    # cannot silently conflate different stocks' inputs.
    daily = []
    for frame in (train, valid):
        groups = frame.groupby("date", sort=True)[GATE]
        if (groups.nunique() > 1).any().any():
            raise ValueError("Regime gate inputs must be market-wide on each date")
        daily.append(groups.first().replace([np.inf, -np.inf], np.nan))
    realized = train[CLOSE].div(train[OPEN]).sub(1)
    if not np.isfinite(realized).all():
        raise ValueError("Invalid training return")
    label = realized.groupby(train.date).mean().reindex(daily[0].index).gt(0)
    estimator = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), LogisticRegression(C=1., max_iter=300))
    if label.nunique() == 1:
        return np.full(len(valid), float(label.iloc[0]))
    estimator.fit(daily[0], label)
    probability = pd.Series(estimator.predict_proba(daily[1])[:, 1], index=daily[1].index)
    return valid.date.map(probability).to_numpy()


class DayAttention(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(input_dim, 16), nn.GELU())
        self.attention = nn.MultiheadAttention(16, 1, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.mlp = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16))
        self.output = nn.Linear(16, 1)

    def forward(self, x, present):
        h = self.embedding(x)
        a, _ = self.attention(h, h, h, key_padding_mask=~present, need_weights=False)
        h = self.norm(h + a)
        return self.output(h + self.mlp(h)).squeeze(-1)


def panel(frame, x, stocks):
    if frame.duplicated(["date", "stock_id"]).any():
        raise ValueError("Duplicate stock/date in day panel")
    x = np.asarray(x, dtype=np.float32)
    if len(frame) != len(x) or not np.isfinite(x).all():
        raise ValueError("Preprocessed inputs must be finite and aligned")
    dates, levels = pd.factorize(frame.date, sort=True)
    ids = stocks.get_indexer(frame.stock_id)
    if (ids < 0).any():
        raise ValueError("Stock outside declared panel")
    data = torch.zeros((len(levels), len(stocks), x.shape[1]))
    present = torch.zeros(data.shape[:2], dtype=torch.bool)
    data[dates, ids] = torch.from_numpy(x.clip(-8, 8))
    present[dates, ids] = True
    return data, present, dates, ids


def predict_attention(train, valid, x, xv, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    stocks = pd.Index(sorted(set(train.stock_id) | set(valid.stock_id)))
    data, mask, dates, ids = panel(train, x, stocks)
    test, test_mask, test_dates, test_ids = panel(valid, xv, stocks)
    r = train[CLOSE].div(train[OPEN]).sub(1)
    excess = r - r.groupby(train.date).transform("mean")
    if not np.isfinite(excess).all():
        raise ValueError("Nonfinite B1 excess-return target")
    target = torch.zeros(mask.shape)
    target[dates, ids] = torch.from_numpy(excess.to_numpy(dtype=np.float32))
    model = DayAttention(data.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    for _ in range(2):
        for i in range(len(data)):
            score = model(data[i:i+1], mask[i:i+1])[0]
            loss = -(score.tanh() * target[i]).sum() / mask[i].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        output = torch.cat([model(chunk, present) for chunk, present in
                            zip(test.split(16), test_mask.split(16))])
    return output[test_dates, test_ids].numpy()


def predict_b(train, valid, x, xv, alpha, seed, rf_score):
    """Return B1 scores and daily bull probabilities; caller ranks the RF expert."""
    return predict_attention(train, valid, x, xv, seed), predict_gate(train, valid)
