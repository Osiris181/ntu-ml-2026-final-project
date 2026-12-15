"""Frozen F0 constituents, signed B margins and predefined equal-weight arms."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from members.zhenci.logistic_regression.l1.model import PARAMS as L2_PARAMS, digest, read_json, write_json
from members.zhenci.ridge_regression.l3.train_l3 import PARAMS as L3_PARAMS, taiex_thresholds
from members.zhenci.xgboost.e1.train_e1 import join_f0
from members.zhenci.xgboost.e3.evaluate_e3_market_regime import regime_predictions
from members.zhenci.xgboost.e3.predict_e3_market_regime import selected_rule
from shared.data_loader import KEYS, validate_keys
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor

L2 = ROOT / "members/zhenci/logistic_regression/l2"
L3 = ROOT / "members/zhenci/ridge_regression/l3"
E18 = ROOT / "members/zhenci/xgboost/e18/outputs"
E19 = ROOT / "members/zhenci/xgboost/e19/outputs/summary.json"
E3_FINAL = ROOT / "results/zhenci_e1_full_pre_holdout_artifact"
E3_SUMMARY = ROOT / "results/zhenci_xgboost_e3_market_regime_v2/summary.json"
E1_ARCHIVE = ROOT / "results/zheng_xgboost_e1_five_seeds_v1"
F0 = ROOT / "data/processed/f0.csv"
MODELS = ("L2-B", "L3-B", "E3")
ENSEMBLES = {
    "EN1-L2L3": MODELS[:2], "EN1-L2E3": (MODELS[0], MODELS[2]),
    "EN1-L3E3": MODELS[1:], "EN1-L2L3E3": MODELS,
}
PRIMARY = "EN1-L2L3"
LOCAL = HERE / "local"
TRAIN = LOCAL / "study"
REPLAY = ROOT / "members/zhenci/external_information/midnight"
REPLAY_INPUTS = REPLAY / "n1_mops/local/phase2_replay/inputs"
BASE_REPLAY = REPLAY / "combined/local"
SAVED_WIDE = {"L2-B": ROOT / "submissions/zhenci_l2_b_exploratory_phase1.csv",
              "L3-B": ROOT / "submissions/zhenci_l3_b_exploratory_phase1.csv",
              "E3": ROOT / "submissions/zhenci_e3_taiex_phase1.csv"}


def frame(path):
    return pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def aligned(keys, table):
    validate_keys(keys)
    validate_keys(table)
    if len(keys) != len(table) or set(map(tuple, keys[KEYS].to_numpy())) != set(map(tuple, table[KEYS].to_numpy())):
        raise ValueError("Constituent keys do not match the complete expected key set")
    return keys[KEYS].merge(table, on=KEYS, how="left", sort=False, validate="one_to_one")


def margins(name, score, taiex, rule, delta=None):
    scores, values = np.asarray(score, dtype=np.float64), np.asarray(taiex, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != values.shape or not np.isfinite(scores).all() or np.isinf(values).any():
        raise ValueError("Invalid constituent score or TAIEX key alignment")
    if name == "L3-B":
        threshold = taiex_thresholds(values, delta)
        original = scores > threshold
    else:
        threshold = np.where(np.isnan(values), rule["missing"],
                             np.where(values < 0, rule["negative"], rule["nonnegative"]))
        original = regime_predictions(scores, values, rule)
    margin = scores - threshold
    np.testing.assert_array_equal(margin > 0, original)
    return margin, threshold


def training_scale(train_margin):
    values = np.asarray(train_margin, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite fitting-window margins")
    scale = float(np.abs(values).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training-only margin scale")
    return scale


def blend(members, margin, scales):
    values = []
    for name in members:
        value = np.asarray(margin[name], dtype=np.float64)
        scale = scales[name]
        if not np.isfinite(scale) or scale <= 0 or value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError(f"Invalid frozen scale or margin for {name}")
        values.append(value / scale)
    result = np.mean(np.stack(values), axis=0, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ensemble margin")
    return result


def freeze_paths(member, fold):
    if member == "E3":
        if fold == "final":
            return E3_FINAL / "model.json", E3_FINAL / "preprocessor.json"
        directory = E18 / "models" / fold / "E3"
        return directory / "model.json", directory / "preprocessing.json"
    directory = L2 if member == "L2-B" else L3
    folder = directory / ("phase1/artifact" if fold == "final" else f"outputs/models/{fold}")
    return folder / "model.joblib", folder / "preprocessor.json"


def original_recipe(member, fold):
    if member == "E3":
        final = read_json(E3_FINAL / "manifest.json")
        audit = read_json(E19)
        rule = selected_rule(read_json(E3_SUMMARY), final["config_id"])
        if (final["seed"] != 42 or final["train_end"] != "2025-12-31" or final["training_stocks"] != 100
                or final["versions"]["xgboost"] != xgb.__version__ or audit["xgboost_version"] != xgb.__version__
                or final["feature_order"] != list(F0_FEATURES) or digest(F0) != final["f0_csv_sha256"]
                or final["feature_definitions_sha256"] != digest(ROOT / "shared/features.py")
                or final["preprocessing_definitions_sha256"] != digest(ROOT / "shared/preprocessing.py")
                or any(final["params"].get(k) != v for k, v in audit["base_recipe"].items())):
            raise ValueError("E3 original artifact or library lineage differs")
        folded = read_json(E18 / "summary.json")
        if folded["arm_extras"]["E3"] or folded["seed"] != 42 or folded["params"] != audit["base_recipe"]:
            raise ValueError("E18 fold control is not the original F0 booster")
        stamp = final["num_boost_round"]
        model_file, pre_file = freeze_paths(member, fold)
        if fold == "final":
            hashes = final["model_sha256"], final["preprocessor_sha256"]
        else:
            prefix = f"members\\zhenci\\e18\\outputs\\models\\{fold}\\E3"
            hashes = tuple(audit["input_sha256"][prefix + "\\" + path.name] for path in (model_file, pre_file))
        return {"rule": rule, "delta": None, "params": final["params"], "rounds": stamp, "source_hashes": hashes}
    parent = L2 if member == "L2-B" else L3
    summary = read_json(parent / "outputs/summary.json")
    final = read_json(parent / "phase1/artifact/manifest.json")
    params = L2_PARAMS if member == "L2-B" else L3_PARAMS
    if (summary["params"] != params or final["params"] != params or final["candidate"] != member
            or final["train_end"] != "2025-12-31" or final["training_stocks"] != 100
            or summary["features"] != list(F0_FEATURES) or summary["versions"]["scikit_learn"] != sklearn.__version__
            or digest(F0) != summary["input_sha256"][F0.relative_to(ROOT).as_posix()]):
        raise ValueError(f"{member} original recipe or F0 lineage differs")
    if member == "L2-B":
        rule, delta = final["threshold"], None
        if rule != summary["thresholds"]["L2-B"]:
            raise ValueError("L2 rule differs from its archived threshold")
    else:
        rule = None
        delta = (final["delta"] if fold == "final" else
                 pd.read_csv(parent / "outputs/runtime.csv", dtype={"fold": str}).set_index("fold").at[fold, "delta"])
        if final["delta"] != .05 * final["mean_abs_training_return"]:
            raise ValueError("L3 final decision delta differs from its original rule")
    paths = freeze_paths(member, fold)
    hashes = (tuple(final["file_sha256"][p.name] for p in paths) if fold == "final" else
              tuple(summary["fold_artifact_sha256"][f"models/{fold}/{p.name}"] for p in paths))
    return {"rule": rule, "delta": delta, "params": params, "source_hashes": hashes}


def load_predictor(member, record):
    model_path, pre_path = [ROOT / path for path in record["paths"]]
    if [digest(p) for p in (model_path, pre_path)] != list(record["hashes"]):
        raise ValueError(f"{member} frozen member artifact hash mismatch")
    state = read_json(pre_path)
    if "base" in state:
        if state["extras"]:
            raise ValueError("Unexpected non-F0 features")
        state = state["base"]
    pre = BaselinePreprocessor.from_state(state)
    model = xgb.Booster(model_file=str(model_path)) if member == "E3" else joblib.load(model_path)
    if member == "E3":
        model.set_param({"nthread": 4})
        if model.num_boosted_rounds() != record["rounds"]:
            raise ValueError("E3 booster round count differs from frozen recipe")
    elif any(model.get_params().get(k) != v for k, v in record["params"].items()):
        raise ValueError(f"{member} fitted parameters differ from recipe")
    return pre, model


def infer(member, raw, pre, model):
    encoded = pre.transform(raw)
    expected = model.feature_names if member == "E3" else list(model.feature_names_in_)
    if expected != encoded.columns.tolist():
        raise ValueError(f"{member} frozen encoded feature order differs")
    if member == "E3":
        value = model.predict(xgb.DMatrix(encoded, nthread=4))
    elif member == "L2-B":
        if model.classes_.tolist() != [0, 1]:
            raise ValueError("Unexpected L2 class order")
        value = model.predict_proba(encoded)[:, 1]
    else:
        value = model.predict(encoded)
    return np.asarray(value, dtype=np.float64)
