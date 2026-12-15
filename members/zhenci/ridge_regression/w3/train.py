"""Fit W3-1 and W3-2 once and freeze their original L3 preprocessing and thresholds."""

import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from common import (AUDIT, BASE, DATASETS, MODELS, ROOT, UNIVERSE, align, digest, read_json, table, write_json)
from audit import CLOSED
from members.zhenci.ridge_regression.l3.export_phase2 import ARTIFACT, frozen_recipe
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, PARAMS, fit_ridge
from shared.data_loader import KEYS, load_metadata
from shared.features import load_f0_dataset
from shared.preprocessing import BaselinePreprocessor, F0_FEATURES, NUMERIC_FEATURES


def validate_training(raw, target, cutoff, universe):
    target = align(raw, target, exact=True)
    if (set(raw.stock_id) != set(universe) or raw.date.gt(cutoff).any() or raw.date.isin(CLOSED).any()
            or ("3665", pd.Timestamp("2026-06-10")) in pd.MultiIndex.from_frame(raw[KEYS])
            or not np.isfinite(target.realized_return).all() or not target.y.eq(target.realized_return.gt(0).astype(int)).all()):
        raise ValueError("Training date, coverage or outcomes violate the frozen W3 rules")
    return target.realized_return.to_numpy()


def load_training(datasets, arm):
    directory, cutoff, last, count = UNIVERSE[arm]
    folder = datasets / directory
    manifest = read_json(folder / "manifest.json")
    if (manifest["compatibility_audit_sha256"] != digest(AUDIT) or manifest["cutoff"] != cutoff
            or manifest["rows"] != count or manifest["last_session"] != last or manifest["preprocessing_fitted"]):
        raise ValueError(f"Unexpected prepared W3 dataset for {arm}")
    for f, expected in manifest["sha256"].items():
        if digest(folder / f) != expected:
            raise ValueError(f"Prepared W3 dataset changed: {folder / f}")
    raw = load_f0_dataset(folder / "f0.csv")
    target = table(folder / "targets.csv")
    if len(raw) != count or raw.date.max() != pd.Timestamp(last):
        raise ValueError(f"Unexpected observed W3 training cutoff or rows for {arm}")
    return raw, target, manifest, digest(folder / "manifest.json")


def fit(raw, returns):
    with threadpool_limits(limits=2):
        return fit_ridge(raw, returns)


def coefficients(model, pre, baseline, old_pre, arm):
    if list(model.feature_names_in_) != list(baseline.feature_names_in_):
        raise ValueError("Ridge encoded features differ from the original L3 layout")
    names = list(model.feature_names_in_)
    values = pd.DataFrame({"arm": arm, "feature": names, "original_standardized_coef": baseline.coef_,
                           "w3_standardized_coef": model.coef_})
    values["standardized_change"] = model.coef_ - baseline.coef_
    for field, state, estimator in (("original_raw_unit_coef", old_pre, baseline), ("w3_raw_unit_coef", pre, model)):
        value = pd.Series(estimator.coef_, index=names)
        value.loc[list(NUMERIC_FEATURES)] /= state.scales_
        values[field] = value.to_numpy()
    values["raw_unit_change"] = values.w3_raw_unit_coef - values.original_raw_unit_coef
    return values


def run(datasets, output):
    if output.exists():
        raise FileExistsError(output)
    frozen_recipe()
    original_meta = read_json(ARTIFACT / "manifest.json")
    for file, expected in original_meta["file_sha256"].items():
        if digest(ARTIFACT / file) != expected:
            raise ValueError("Original L3-B artifact changed")
    old_state = BaselinePreprocessor.from_state(read_json(ARTIFACT / "preprocessor.json"))
    old_model = joblib.load(ARTIFACT / "model.joblib")
    _, universe = load_metadata(BASE)
    output.mkdir(parents=True)
    coefficient_frames, manifests = [], {}
    for arm, (_, cutoff, end, count) in UNIVERSE.items():
        raw, target, data, data_hash = load_training(datasets, arm)
        r = validate_training(raw, target, cutoff, universe)
        model, pre, seconds = fit(raw, r)
        folder = output / arm
        folder.mkdir()
        joblib.dump(model, folder / "model.joblib")
        write_json(folder / "preprocessor.json", pre.to_state())
        mean_abs = float(np.abs(r).mean())
        state = {"candidate": arm, "primary_rule": "B", "decision": "negative +delta, nonnegative -delta, missing 0",
                 "train_start": raw.date.min().date().isoformat(), "train_end": cutoff, "last_training_date": end,
                 "training_rows": count, "training_stocks": len(universe), "training_days": raw.date.nunique(),
                 "params": PARAMS, "sample_weighting": "uniform", "target": "decimal adjusted intraday return",
                 "features": list(F0_FEATURES), "encoded_feature_order": list(model.feature_names_in_),
                 "delta_multiplier": DELTA_MULTIPLIER, "delta": float(mean_abs * DELTA_MULTIPLIER),
                 "mean_abs_training_return": mean_abs, "intercept": float(model.intercept_),
                 "scikit_learn": sklearn.__version__, "dataset_manifest_sha256": data_hash,
                 "dataset_inputs_sha256": data["sha256"], "fit_seconds": seconds,
                 "training_key_sha256": sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest(),
                 "feature_source_sha256": {str(p.relative_to(ROOT).as_posix()): digest(p) for p in
                     (ROOT / "shared/features.py", ROOT / "shared/preprocessing.py", AUDIT.parents[2] / "w3_import.py")},
                 "file_sha256": {f: digest(folder / f) for f in ("model.joblib", "preprocessor.json")}}
        write_json(folder / "manifest.json", state)
        manifests[arm] = digest(folder / "manifest.json")
        coefficient_frames.append(coefficients(model, pre, old_model, old_state, arm))
        print(f"{arm} fitted and frozen on {count:,} rows through {end}", flush=True)
    pd.concat(coefficient_frames, ignore_index=True).to_csv(output / "coefficient_changes.csv", index=False)
    write_json(output / "manifest.json", {"model_manifests": manifests,
               "original_l3_manifest_sha256": digest(ARTIFACT / "manifest.json"), "primary_rule": "B"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=DATASETS)
    parser.add_argument("--output", type=Path, default=MODELS)
    args = parser.parse_args()
    run(args.datasets, args.output)
