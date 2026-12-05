"""Stage 4-6 (part 1): zero-shot time-series foundation model scores for the validation years.

    uv run --with chronos-forecasting python -m members.jianxuan.stage4.s4_6_tsfm_scores   # a few min on CPU
    -> results/jianxuan_stage4_6_v1/tsfm_scores.csv.gz

Model: Chronos-Bolt (tiny), the public pretrained checkpoint `amazon/chronos-bolt-tiny`
(Ansari et al., 2024, "Chronos: Learning the Language of Time Series"), used zero-shot: no
training or tuning on this project's data. `chronos-forecasting` and `torch` are NOT project
dependencies; they are layered on with `uv run --with` for this experiment only.
For each target stock and validation date t, the input is that stock's previous CONTEXT intraday
returns (close/open - 1 of sessions t-CONTEXT .. t-1; all known before 09:00 on t). The score is
the model's median forecast of the next value. Deterministic: there is no seed to vary.
Caveat: the checkpoint's pretraining corpus and cutoff are outside our control; it does not
contain this dataset, but overlap with public market data from 2023-2025 cannot be ruled out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from shared.data_loader import KEYS, load_market, load_metadata
from shared.splits import FOLDS

MODEL_ID = "amazon/chronos-bolt-tiny"
CONTEXT = 128
BATCH = 1024


def contexts(market: pd.DataFrame, target_ids: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Validation keys and, for each, the CONTEXT intraday returns of the sessions strictly before it."""
    keys, windows = [], []
    start, end = pd.Timestamp(FOLDS[0].eval_start), pd.Timestamp(FOLDS[-1].eval_end)
    for stock_id, s in market.loc[market["stock_id"].isin(target_ids)].sort_values("date").groupby("stock_id"):
        r = (s["etl:adj_close"] / s["etl:adj_open"] - 1).to_numpy(dtype=float)
        dates = s["date"].to_numpy()
        for i in np.flatnonzero((s["date"] >= start) & (s["date"] <= end)):
            if i < CONTEXT:
                raise ValueError(f"Not enough history for {stock_id} on {dates[i]}")
            keys.append((stock_id, dates[i]))
            windows.append(r[i - CONTEXT:i])                      # sessions t-CONTEXT .. t-1 only
    return pd.DataFrame(keys, columns=KEYS), np.vstack(windows)


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    import torch
    from chronos import BaseChronosPipeline

    target_ids, _ = load_metadata(data_dir)
    keys, x = contexts(load_market(data_dir), target_ids)
    pipeline = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu")
    start, medians, means = time.perf_counter(), [], []
    for i in range(0, len(x), BATCH):
        q, mean = pipeline.predict_quantiles(torch.tensor(x[i:i + BATCH] * 100, dtype=torch.float32),
                                             prediction_length=1, quantile_levels=[0.5])
        medians.append(q[:, 0, 0].numpy() / 100)
        means.append(mean[:, 0].numpy() / 100)
    keys["tsfm"] = np.concatenate(medians)
    keys["tsfm_mean"] = np.concatenate(means)
    keys["fold"] = pd.to_datetime(keys["date"]).dt.year
    output.mkdir(parents=True)
    keys.sort_values(["date", "stock_id"]).to_csv(output / "tsfm_scores.csv.gz", index=False)
    import importlib.metadata as md
    (output / "tsfm_summary.json").write_text(json.dumps(
        {"model_id": MODEL_ID, "context": CONTEXT, "rows": len(keys), "seconds": time.perf_counter() - start,
         "versions": {p: md.version(p) for p in ("chronos-forecasting", "torch", "transformers")}}, indent=2) + "\n")
    print(f"{len(keys)} rows in {time.perf_counter() - start:.0f}s; score mean {keys['tsfm'].mean():+.6f}, "
          f"std {keys['tsfm'].std():.6f}, share > 0: {(keys['tsfm'] > 0).mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_6_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
