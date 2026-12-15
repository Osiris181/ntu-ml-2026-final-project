"""Paths and alignment for the isolated market-news and regime experiment."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from shared.data_loader import KEYS, validate_keys
from shared.evaluation import CLOSE, OPEN, evaluate_predictions

LOCAL = HERE / "local"
OUTPUTS = HERE / "outputs"
BASE = ROOT / "data"
LATEST = ROOT / "updated_data_29_nov/data"
EN1 = ROOT / "members/zhenci/ensemble/en1/local"
MIDNIGHT = HERE.parent / "midnight"
COMBINED = MIDNIGHT / "combined/local"
REPLAY = MIDNIGHT / "n1_mops/local/phase2_replay/inputs"
L3 = ROOT / "members/zhenci/ridge_regression/l3"
TEMPLATE = ROOT / "sample_submission.csv"
F0 = BASE / "processed/f0.csv"
UPDATED_F0 = BASE / "processed/f0_with_updates.csv"
CONFIG = HERE / "n4_config.json"
TX_CALENDAR = HERE.parent / "m1/pilot/outputs/M1_HISTORICAL_COVERAGE.csv"
GLOBAL_FILE = "global/global_data.csv"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frame(path):
    return pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def align(keys, data):
    validate_keys(keys)
    validate_keys(data)
    result = keys[KEYS].merge(data, on=KEYS, how="left", indicator=True, validate="one_to_one")
    if len(keys) != len(data) or not result.pop("_merge").eq("both").all():
        raise ValueError("Prediction and evaluation stock/date keys differ")
    return result


def read_frozen(directory):
    manifest = read_json(directory / "manifest.json")
    path = directory / "predictions.csv"
    if digest(path) != manifest["prediction_sha256"]:
        raise ValueError(f"Frozen predictions changed in {directory}")
    rows = frame(path)
    if not rows["predicted_y"].isin([0, 1]).all():
        raise ValueError("Expected binary predictions")
    for _, group in rows.groupby("arm"):
        validate_keys(group)
    return rows, manifest


def replay_frames():
    _, manifest = read_frozen(EN1 / "phase2")
    for name, sha in manifest["input_provenance"].items():
        if digest(REPLAY / name) != sha:
            raise ValueError(f"Archived replay input changed: {name}")
    keys = frame(REPLAY / "keys.csv")
    return keys, align(keys, frame(REPLAY / "f0.csv")), manifest["input_provenance"]


def replay_scopes():
    scopes = read_json(EN1 / "scores/phase2_evaluation_manifest.json")["comparison_dates"]
    return {name: scopes[name] for name in ("official_template_keys", "roster_diagnostic")}


def return_values(rows):
    prices = rows[[OPEN, CLOSE]].to_numpy(dtype=float)
    if not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("Invalid adjusted evaluation prices")
    return (prices[:, 1] - prices[:, 0]) / prices[:, 0]


def daily_score(prices, calls):
    aligned = align(prices, calls[KEYS + ["predicted_y"]])
    if not aligned.predicted_y.isin([0, 1]).all():
        raise ValueError("Expected binary calls")
    aligned["predicted_y"] = aligned["predicted_y"].astype(np.int64)
    r = return_values(prices)
    sign = 2 * aligned.predicted_y.to_numpy() - 1
    trend = sign.mean() * r.mean()
    selection = ((sign - sign.mean()) * (r - r.mean())).mean()
    metrics = evaluate_predictions(prices, aligned)
    np.testing.assert_allclose(trend + selection, metrics["official_score"], atol=1e-14, rtol=0)
    return {**metrics, "predicted_up_rate": aligned.predicted_y.mean(),
            "market_direction": trend, "stock_selection": selection}
