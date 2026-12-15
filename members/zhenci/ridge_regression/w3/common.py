"""Fixed W3 inputs and exact-key utilities."""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COMPAT = HERE.parent / "data_compatibility"
sys.path[:0] = [str(ROOT), str(COMPAT)]

from w3 import EN1, REPLAY
from members.zhenci.logistic_regression.l1.model import digest
from shared.data_loader import KEYS, validate_keys

BASE = ROOT / "data"
LOCAL = HERE / "local"
DATASETS = COMPAT / "local/w3_training"
AUDIT = COMPAT / "local/w3_audit/manifest.json"
MODELS = LOCAL / "frozen"
PREDICTIONS = LOCAL / "predictions"
SCORES = LOCAL / "scores"
UNIVERSE = {"W3-1": ("may", "2026-05-31", "2026-05-29", 155347),
            "W3-2": ("october", "2026-10-31", "2026-10-30", 165646)}
ORIG, FIXED = "L3-B-original", "L3-B-corrected"
P1_UPDATE = ROOT / "updated_data_7_Nov/data"
P2_UPDATE = ROOT / "updated_data_2_Dec/data"
P1_TEMPLATE = ROOT / "sample_submission.csv"
PH2_LATE = {"2026-12-01": (ROOT / "updated_data_1_Dec", "2026-11-30"),
            "2026-12-02": (ROOT / "updated_data_2_Dec", "2026-12-01")}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path):
    return pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def align(keys, rows, *, exact=False):
    validate_keys(keys)
    validate_keys(rows)
    out = keys[KEYS].merge(rows, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True)
    if not out.pop("_merge").eq("both").all() or (exact and len(rows) != len(keys)):
        raise ValueError("Stock/date coverage differs from the required keys")
    return out
