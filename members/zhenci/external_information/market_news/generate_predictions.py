"""Generate frozen exploratory N4-B predictions for Phase 1 or Phase 2."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

from common import (BASE, CONFIG, EN1, GLOBAL_FILE, HERE, LATEST, LOCAL, REPLAY, ROOT, TEMPLATE, TX_CALENDAR,
                    UPDATED_F0, align, digest, read_frozen, read_json, replay_frames, save_json)
from regime import append_block, build_regime, levels, taiwan_calendar
from train import OUTPUT as TRAINING, decisions, frozen_l3_final, predict_n4
from members.zhenci.ridge_regression.l3.export_phase2 import phase2_features
from members.zhenci.ridge_regression.l3.train_l3 import taiex_thresholds
from members.zhenci.xgboost.e1.predict_e1 import require_template_features
from shared.data_loader import KEYS, load_metadata, validate_keys
from shared.features import load_f0_dataset
from shared.submission import build_submission, load_submission_template, write_submission

PHASE1_UPDATE = ROOT / "updated_data_7_Nov/data"
PHASE1_OUT = LOCAL / "phase1"
PHASE2_OUT = LOCAL / "phase2"


def load_model(folder):
    run = read_json(folder / "manifest.json")
    model_dir = folder / "models/final"
    manifest_file = model_dir / "manifest.json"
    expected = {"regime_code": HERE / "regime.py", "shared_f0_code": ROOT / "shared/features.py",
                "shared_preprocessing": ROOT / "shared/preprocessing.py", "calendar_audit": TX_CALENDAR,
                "historical_global": BASE / GLOBAL_FILE}
    if (run["config_sha256"] != digest(CONFIG) or run["sklearn"] != sklearn.__version__
            or run["training_cutoff"] != "2025-12-31" or digest(manifest_file) != run["model_manifests"]["final"]
            or any(digest(path) != run["historical_input_sha256"][name] for name, path in expected.items())):
        raise ValueError("Frozen N4 configuration, source definitions or runtime changed")
    manifest = read_json(manifest_file)
    if (manifest["actual_last_training_date"] != "2025-12-31" or manifest["training_stock_count"] != 100
            or manifest["config_sha256"] != run["config_sha256"] or manifest["sklearn"] != sklearn.__version__):
        raise ValueError("Frozen N4 training provenance mismatch")
    for name, expected_hash in manifest["file_sha256"].items():
        if digest(model_dir / name) != expected_hash:
            raise ValueError(f"Frozen N4 file changed: {name}")
    model = joblib.load(model_dir / "model.joblib")
    if model.feature_names_in_.tolist() != manifest["encoded_columns"]:
        raise ValueError("Frozen N4 encoded columns changed")
    state = read_json(model_dir / "preprocessing.json")
    return model, state, manifest["delta"], digest(manifest_file)


def run(phase, training, output, template=None, update=None, prior=None):
    if output.exists():
        raise FileExistsError(output)
    ids, universe = load_metadata(BASE)
    start = perf_counter()
    archived = None
    if phase == "phase1":
        if any(val is not None for val in (template, update, prior)):
            raise ValueError("Phase 1 uses the fixed local template and feature sources")
        template, update = TEMPLATE, PHASE1_UPDATE
        stocks, dates = load_submission_template(template, ids)
        if len(dates) != 84:
            raise ValueError("Expected the 84-day official Phase 1 template")
        raw = require_template_features(load_f0_dataset(UPDATED_F0), stocks, dates)
        archived, archive_manifest = read_frozen(EN1 / "phase1")
        if (digest(UPDATED_F0) != archive_manifest["input_provenance"]["f0_file_sha256"]
                or digest(template) != archive_manifest["input_provenance"]["template_sha256"]):
            raise ValueError("Phase 1 F0 or template differs from the verified archive")
        keys = raw[KEYS].assign(key_basis="official_template")
        f0_provenance = archive_manifest["input_provenance"]
    elif template is None:
        if update is not None or prior is not None:
            raise ValueError("A dated template is required for submitting one session")
        keys, raw, f0_provenance = replay_frames()
        update = LATEST
        archived, _ = read_frozen(EN1 / "phase2")
        old = read_json(REPLAY / "manifest.json")["input_hashes"]
        if any(digest(update / "market" / f"{sid}.csv") != old[f"market\\{sid}.csv"] for sid in universe):
            raise ValueError("November replay stock vintages changed")
        if digest(update / GLOBAL_FILE) != old["global\\global_data.csv"]:
            raise ValueError("November replay global vintage changed")
    else:
        if update is None or prior is None:
            raise ValueError("Give --update and --previous-session for one-template inference")
        raw, last, day, _, _ = phase2_features(template, update, prior)
        update = update / "data" if (update / "data").is_dir() else update
        keys = raw[KEYS].assign(key_basis="official_template")
        f0_provenance = {"date": day, "previous_stock_date": last, "strict_template_slice": True,
                         "f0_sha256": sha256(raw.to_csv(index=False).encode()).hexdigest(),
                         "market_file_sha256": {sid: digest(update / "market" / f"{sid}.csv") for sid in universe}}
    provenance = build_regime(raw.date, levels(update), taiwan_calendar(universe, update))
    model, state, delta, manifest_hash = load_model(training)
    l3, pre, l3_meta = frozen_l3_final()
    np.testing.assert_allclose(delta, l3_meta["delta"], atol=1e-15, rtol=0)
    l3_values = l3.predict(pre.transform(raw))
    n4_values = predict_n4(model, state, append_block(raw, provenance))
    calls = []
    for label, values in (("L3-B", l3_values), ("N4-B", n4_values)):
        binary = decisions(values, raw, delta)["B"]
        threshold = taiex_thresholds(raw.taiex_return.to_numpy(), delta)
        if label == "L3-B" and archived is not None:
            verify = align(raw, archived.loc[archived.arm.eq(label)])
            np.testing.assert_allclose(values, verify.raw_score, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(binary, verify.predicted_y)
        calls.append(keys.assign(arm=label, predicted_return=values, threshold=threshold,
                                 margin=values - threshold, predicted_y=binary))
    if archived is not None:
        l2 = align(keys, archived.loc[archived.arm.eq("L2-B"), [*KEYS, "raw_score", "threshold", "margin", "predicted_y"]])
        calls.append(keys.assign(arm="L2-B", threshold=l2.threshold, margin=l2.margin, predicted_y=l2.predicted_y))
    results = pd.concat(calls, ignore_index=True)
    validate_keys(raw)
    if len(raw) != (4200 if phase == "phase1" else 50 * raw.date.nunique()) or not results.predicted_y.isin([0, 1]).all():
        raise ValueError("Unexpected template coverage or binary prediction values")
    output.mkdir(parents=True)
    path = output / "predictions.csv"
    results.to_csv(path, index=False)
    provenance.to_csv(output / "N4_regime_provenance.csv", index=False)
    hashes = {}
    if template is not None:
        options = ("N4-B",) if phase == "phase1" else ("L3-B", "N4-B")
        for arm in options:
            group = results.loc[results.arm.eq(arm)]
            file = output / f"{arm}_exploratory.csv"
            write_submission(group, template, file, ids)
            pd.testing.assert_frame_equal(pd.read_csv(file, dtype={"id": str}), build_submission(group, template, ids))
            hashes[arm] = digest(file)
    save_json(output / "manifest.json", {"phase": phase, "exploratory": True, "prediction_sha256": digest(path),
              "rows_per_arm": len(raw), "training_manifest_sha256": manifest_hash, "input_f0": f0_provenance,
              "input_global_sha256": digest(update / GLOBAL_FILE), "input_update": str(update),
              "regime_provenance_sha256": digest(output / "N4_regime_provenance.csv"),
              "template_sha256": digest(template) if template else None, "submission_hashes": hashes,
              "prediction_runtime_seconds": perf_counter() - start})
    print(f"{phase}: {len(raw):,} frozen keys per arm in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["phase1", "phase2"])
    parser.add_argument("--training", type=Path, default=TRAINING)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--previous-session")
    args = parser.parse_args()
    run(args.phase, args.training, args.output or (PHASE1_OUT if args.phase == "phase1" else PHASE2_OUT),
        args.template, args.update, args.previous_session)
