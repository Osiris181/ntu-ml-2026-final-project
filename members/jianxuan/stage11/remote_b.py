"""Stage 11 B track. Fit individual GPU StockMixers once per split, then combine seeds."""
import hashlib
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn

from members.jianxuan.stage11.common import ROOT, matrices
from shared.data_loader import KEYS, load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.splits import E1_SEEDS

DEST = ROOT / "results/jianxuan_stage11_v1/nn_seeds"
WIDTH, RANK, EPOCHS, BATCH_DAYS = 16, 8, 4, 16
SEED_PAIRS = {seed: (seed, seed+1) for seed in E1_SEEDS}


class StockMixer(nn.Module):
    """Indicator MLP per stock, followed by a low-rank MLP across stock slots."""
    def __init__(self, n_features, n_stocks):
        super().__init__()
        self.indicators = nn.Sequential(nn.Linear(n_features, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.mix = nn.Sequential(nn.Linear(n_stocks, RANK, bias=False), nn.GELU(),
                                 nn.Linear(RANK, n_stocks, bias=False))
        self.head = nn.Linear(WIDTH, 1)

    def forward(self, x, present):
        mask = present.unsqueeze(-1)
        hidden = self.indicators(x.masked_fill(~mask, 0))
        factors = self.norm(hidden).masked_fill(~mask, 0).transpose(1, 2)
        mixed = hidden + self.mix(factors).transpose(1, 2)
        return self.head(mixed).squeeze(-1).masked_fill(~present, 0)


def panelize(frame, values, universe):
    if frame.duplicated(KEYS).any() or len(frame) != len(values):
        raise ValueError("Duplicate keys or feature row count mismatch")
    dates = pd.DatetimeIndex(frame.date.unique()).sort_values()
    day = dates.get_indexer(frame.date)
    stock = pd.Index(universe).get_indexer(frame.stock_id)
    if (stock < 0).any() or not np.isfinite(values).all():
        raise ValueError("Unexpected stock or nonfinite preprocessed feature")
    shape = (len(dates), len(universe))
    x = np.zeros((*shape, values.shape[1]), dtype=np.float32)
    present = np.zeros(shape, dtype=bool)
    x[day, stock] = values
    present[day, stock] = True
    return x, present, (day, stock)


def surrogate_loss(scores, mask, alpha, model):
    """Equal-weight daily surrogate, masking absent stocks, plus squared-weight penalty."""
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Empty daily training panel")
    pnl = (scores.tanh().mul(alpha).masked_fill(~mask, 0)).sum(dim=1) / counts
    return -pnl.mean() + 1e-5 * sum(p.square().sum() for p in model.parameters())


def blend_scaled(panel):
    """Give each expert equal weight after scaling by its day's ensemble RMS."""
    names = ["rf", "stockmixer"]
    ensemble = panel.groupby(KEYS, as_index=False)[names].mean()
    rms = ensemble[names].pow(2).groupby(ensemble.date).mean().pow(0.5)
    rf_rms = panel.date.map(rms.rf)
    nn_rms = panel.date.map(rms.stockmixer)
    # A zero RMS contributes zero to the normalized ensemble. If RF has zero
    # RMS, use the NN RMS as the reporting unit so an active NN retains its sign.
    components = (panel.rf.div(rf_rms.where(rf_rms > 0)).fillna(0)
                  + panel.stockmixer.div(nn_rms.where(nn_rms > 0)).fillna(0))
    unit = rf_rms.where(rf_rms > 0, nn_rms)
    return 0.5 * components * unit


def fit_mixer(x, mask, alpha, xv, mv, seed, device):
    """Return alpha-unit validation scores, calibrated using training outputs only."""
    torch.manual_seed(seed)
    model = StockMixer(x.shape[2], x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    x, mask, alpha, xv, mv = (torch.as_tensor(a, device=device) for a in (x, mask, alpha, xv, mv))
    for _ in range(EPOCHS):
        for offset in range(0, len(x), BATCH_DAYS):
            sl = slice(offset, offset+BATCH_DAYS)
            s = model(x[sl], mask[sl])
            loss = surrogate_loss(s, mask[sl], alpha[sl], model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        fitted = torch.cat([model(x[i:i+BATCH_DAYS], mask[i:i+BATCH_DAYS]) for i in range(0,len(x),BATCH_DAYS)])
        scale = (alpha[mask].square().mean()/fitted[mask].square().mean().clamp_min(1e-12)).sqrt()
        result = torch.cat([model(xv[i:i+BATCH_DAYS], mv[i:i+BATCH_DAYS]) for i in range(0,len(xv),BATCH_DAYS)])
        result = (result*scale).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Mixer scores")
    return result


def gate_alert(dates):
    index = pd.read_csv(ROOT/"results/jianxuan_stage11_ema/index_features.csv",
                        parse_dates=["date", "source_date"]).set_index("date", verify_integrity=True)
    bars = pd.read_csv(ROOT/"results/jianxuan_stage11_ema_inputs/taiex.csv",
                       parse_dates=["date"]).set_index("date", verify_integrity=True).sort_index()
    drift = (bars.close/bars.open-1).rolling(5).mean()
    view = index.loc[pd.DatetimeIndex(dates).unique()].copy()
    view["drift"] = view.source_date.map(drift)
    fields = ["taiex_below_ema21","taiex_ema21_slope","taiex_ema21_rejection","drift"]
    if not view.source_date.lt(view.index.to_series()).all() or not np.isfinite(view[fields]).all().all():
        raise ValueError("Incomplete or noncausal TWII gate input")
    return view.taiex_below_ema21.eq(1) & (
        (view.taiex_ema21_slope.lt(0) & view.taiex_ema21_rejection.eq(1)) | view.drift.lt(0))


def input_fingerprint(arrays, valid_keys, universe, device):
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(str((torch.__version__, str(device), tuple(universe))).encode())
    for arr in arrays:
        h.update(str((arr.shape, arr.dtype)).encode())
        h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    h.update(pd.util.hash_pandas_object(valid_keys, index=False).to_numpy().tobytes())
    return h.hexdigest()


def augment(label, end, test, full, targets, panel):
    """Return a copy of the seeded target panel plus four continuous decision scores."""
    dates = pd.DatetimeIndex(test)
    end = pd.Timestamp(end)
    if dates.empty or dates.min() <= end or len(dates.unique()) != len(dates):
        raise ValueError("Invalid training/test dates")
    ids, universe = load_metadata(ROOT/"data")
    if set(map(str, targets)) != set(ids):
        raise ValueError("Wrong inference universe")
    tr = full[full.date.le(end)].sort_values(["date","stock_id"])
    va = full[full.date.isin(dates)].sort_values(["date","stock_id"])
    if tr.empty or set(va.date) != set(dates):
        raise ValueError("Missing train or evaluation dates")
    x, xv = matrices(tr, va)
    x, mask, loc = panelize(tr, x, universe)
    xv, mv, locv = panelize(va, xv, universe)
    raw = (tr[CLOSE]-tr[OPEN])/tr[OPEN]
    excess = raw - raw.groupby(tr.date).transform("mean")
    if not np.isfinite(excess).all() or not tr[OPEN].gt(0).all():
        raise ValueError("Invalid training return")
    alpha = np.zeros(mask.shape, dtype=np.float32)
    alpha[loc] = excess
    keys = va[KEYS].reset_index(drop=True)
    selected = keys.stock_id.isin(ids).to_numpy()
    keys = keys.loc[selected].reset_index(drop=True)
    expected = pd.MultiIndex.from_frame(keys.merge(pd.DataFrame({"seed":E1_SEEDS}), how="cross"))
    received = pd.MultiIndex.from_frame(panel[KEYS+["seed"]])
    if not received.is_unique or len(expected)!=len(received) or len(expected.difference(received)):
        raise ValueError("Seeded RF panel differs from evaluation manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 11 B experiment requires a CUDA GPU")
    device = torch.device("cuda")
    # Deterministic CUDA kernels for repeatable training. Set before the first cuBLAS call.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    signature = input_fingerprint((x,mask,alpha,xv,mv), keys, universe, device)
    folder = DEST / str(label)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = []
    for rf_seed, nn_seeds in SEED_PAIRS.items():
        pair = keys.copy()
        members = []
        for seed in nn_seeds:
            path = folder / f"seed_{seed}.pkl"
            if path.exists():
                saved = pd.read_pickle(path)
                if saved.attrs.get("signature")!=signature or not keys.equals(saved[KEYS]):
                    raise ValueError(f"Incompatible cached NN scores: {path}")
            else:
                prediction = fit_mixer(x, mask, alpha, xv, mv, seed, device)
                saved = keys.assign(score=prediction[locv][selected].astype(float))
                saved.attrs.update(signature=signature, train_end=end.isoformat(), seed=seed)
                tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
                saved.to_pickle(tmp)
                tmp.replace(path)
            if not np.isfinite(saved.score).all():
                raise ValueError(f"Invalid seed score: {path}")
            members.append(saved.score.to_numpy())
        pair["stockmixer"] = np.mean(members, axis=0)
        pairs.append(pair.assign(seed=rf_seed))
    output = panel.merge(pd.concat(pairs), on=KEYS+["seed"], validate="one_to_one")
    output["rf_mixer"] = blend_scaled(output)
    output["gate_floor"] = output.rf
    output["gate_shrink"] = output.rf - .0005*output.date.map(gate_alert(dates)).astype(float)
    return output
