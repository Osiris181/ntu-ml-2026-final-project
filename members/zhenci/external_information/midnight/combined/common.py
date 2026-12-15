"""Common feature contracts and frozen-artifact loading for NM1/NM2."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
for folder in (TRACK / "n1_mops", TRACK / "m1_lag", TRACK / "phase2_replay"):
    sys.path.insert(0, str(folder))

import joblib
import numpy as np
import pandas as pd
import sklearn
from build_mops import FREQUENCY, SENTIMENT
from experiment import L2, L2_PHASE1, MATRIX, N1, N2, RESULTS, digest, predict, recipe, decide
from experiment import read_json, write_json
from retrospective_features import EXTRA, ROOT, join_extra
from shared.data_loader import KEYS, validate_keys
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor

M1 = "M1-Lag"
NM1, NM2 = "NM1", "NM2-retrospective"
ARMS = {"L2": (), M1: EXTRA, N1: FREQUENCY, N2: (*FREQUENCY, *SENTIMENT),
        NM1: (*EXTRA, *FREQUENCY), NM2: (*EXTRA, *FREQUENCY, *SENTIMENT)}
NEW = (NM1, NM2)
MATCHES = {NM1: ("L2", M1, N1), NM2: (NM1, N2, "L2", M1)}
DEFAULT_TRAIN = HERE / "local" / "training"
M1_LOCAL = TRACK / "m1_lag" / "local"


def mops_matrices():
    paths = {N1: MATRIX / "n1_features.csv", N2: MATRIX / "n2_retrospective_features.csv"}
    manifest = read_json(RESULTS / "history" / "summary.json")
    frames = {}
    for name, path in paths.items():
        if digest(path) != manifest["feature_hashes"][name]:
            raise ValueError(f"{name} feature file differs from the trained control")
        frames[name] = pd.read_csv(path, dtype={"stock_id": str}, parse_dates=["date"])
        validate_keys(frames[name])
    pd.testing.assert_frame_equal(frames[N1], frames[N2][frames[N1].columns])
    return frames[N2], {name: digest(path) for name, path in paths.items()}


def join_blocks(f0, arm, tx=None, mops=None):
    current = f0
    fields = ARMS[arm]
    if fields[:len(EXTRA)] == EXTRA:
        current = join_extra(current, tx)
    mops_columns = [c for c in fields if c not in EXTRA]
    if mops_columns:
        validate_keys(current)
        validate_keys(mops)
        current = current.merge(mops[[*KEYS, *mops_columns]], on=KEYS, sort=False,
                                validate="one_to_one", indicator=True)
        if not current["_merge"].eq("both").all():
            raise ValueError(f"{arm} lacks dates in the frozen MOPS matrix")
        current = current.drop(columns="_merge")
    if not current[KEYS].reset_index(drop=True).equals(f0[KEYS].reset_index(drop=True)):
        raise ValueError("Feature join changed stock/date keys or ordering")
    return current.loc[:, ["date", *F0_FEATURES, *fields]]


def artifact_path(arm, training):
    if arm == "L2":
        return L2_PHASE1 / "artifact"
    if arm == M1:
        fallback = training / "models" / M1
        return fallback if fallback.is_dir() else M1_LOCAL / "experiment_phase1" / "artifact"
    if arm in (N1, N2):
        return RESULTS / "phase1" / "models" / arm
    return training / "models" / arm


def frozen_score(arm, raw, training, rules):
    folder = artifact_path(arm, training)
    meta = read_json(folder / "manifest.json")
    stop = meta.get("training_end", meta.get("training_through", meta.get("last_training_date")))
    fields = meta.get("feature_columns", meta.get("logical_features", meta.get("features")))
    b = meta.get("rules", {}).get("L2-B", meta.get("frozen_rule", meta.get("threshold")))
    version = meta.get("scikit_learn", meta.get("versions", {}).get("scikit_learn"))
    if stop != "2025-12-31" or fields != [*F0_FEATURES, *ARMS[arm]] or b != rules["L2-B"] or version != sklearn.__version__:
        raise ValueError(f"Unexpected frozen configuration for {arm}")
    hashes = meta.get("sha256", meta.get("artifact_sha256", meta.get("file_sha256", {})))
    for name in ("model.joblib", "preprocessor.json"):
        if digest(folder / name) != hashes.get(name):
            raise ValueError(f"Frozen {arm} artifact has changed: {name}")
    model = joblib.load(folder / "model.joblib")
    state = read_json(folder / "preprocessor.json")
    if arm == "L2":
        encoded = BaselinePreprocessor.from_state(state).transform(raw)
        if list(model.feature_names_in_) != encoded.columns.tolist():
            raise ValueError("Frozen L2 order differs")
        values = model.predict_proba(encoded)[:, 1]
    else:
        if "external" not in state and "extra_columns" in state:
            state["external"] = state["extra_columns"]
        if state["external"] != list(ARMS[arm]):
            raise ValueError(f"Frozen {arm} external order differs")
        values, _, _ = predict(raw, model, state)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Invalid frozen scores for {arm}")
    return raw[KEYS].assign(weighted_score=values, predicted_y=decide(values, raw, rules["L2-B"])), digest(folder / "manifest.json")
