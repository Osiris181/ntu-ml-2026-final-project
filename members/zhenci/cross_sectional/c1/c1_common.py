"""C1 paths and reuse of the frozen W3/W4 infrastructure."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RIDGE = HERE.parents[1] / "ridge_regression"
W4 = RIDGE / "w4"
sys.path[:0] = [str(ROOT), str(RIDGE / "w3"), str(W4)]

from common import (BASE, DATASETS, EN1, KEYS, P1_TEMPLATE, P2_UPDATE, align, digest, read_json, table, write_json)

CONFIG = HERE / "config.json"
DESIGN = read_json(CONFIG)
ARMS = DESIGN["arms"]
LOCAL = HERE / "local"
MODELS = LOCAL / "frozen"
PREDICTIONS = LOCAL / "predictions"
SCORES = LOCAL / "scores"
SHADOW = LOCAL / "shadow"
W4_BASE = W4 / "local"
W4_EXTENSION = W4_BASE / "extension"
HISTORY = W4_EXTENSION / "historical"


def roster():
    from shared.data_loader import load_metadata
    from shared.submission import load_submission_template

    ids, stocks = load_metadata(BASE)
    ordered, _ = load_submission_template(P1_TEMPLATE, ids)
    if len(stocks) != DESIGN["training_universe"] or len(ordered) != DESIGN["target_universe"]:
        raise ValueError("Unexpected training or official target roster")
    return ordered, stocks
