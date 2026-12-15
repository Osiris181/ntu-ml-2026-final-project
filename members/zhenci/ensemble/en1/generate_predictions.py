"""Generate frozen EN1 predictions for Phase 1, a historical replay, or one dated template."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from common import (ROOT, BASE_REPLAY, REPLAY_INPUTS, LOCAL, TRAIN, ENSEMBLES, PRIMARY, SAVED_WIDE,
                    aligned, blend, digest, frame, infer, load_predictor, margins, read_json, write_json)
from members.zhenci.ridge_regression.l3.export_phase2 import phase2_features
from members.zhenci.xgboost.e1.predict_e1 import require_template_features
from shared.data_loader import KEYS, load_metadata, validate_keys
from shared.features import load_f0_dataset
from shared.submission import build_submission, load_submission_template, write_submission

TEMPLATE = ROOT / "sample_submission.csv"
UPDATED_F0 = ROOT / "data/processed/f0_with_updates.csv"
DEFAULT_PH1 = LOCAL / "phase1"
DEFAULT_PH2 = LOCAL / "phase2"


def run_frozen(raw, freeze, requested):
    validate_keys(raw)
    available = freeze["ensembles"]
    chosen = available if requested is None else {requested: available[requested]}
    members = set(m for group in chosen.values() for m in group)
    scores, output, timings = {}, [], {}
    for name in freeze["active_members"]:
        if name not in members:
            continue
        record = freeze["fit_records"]["final"][name]
        if record["training_through"] != "2025-12-31":
            raise ValueError("Ensemble manifest points outside the frozen training window")
        start = perf_counter()
        pre, model = load_predictor(name, record)
        values = infer(name, raw, pre, model)
        margin, limit = margins(name, values, raw["taiex_return"], record["rule"], record["delta"])
        scores[name] = margin
        z = margin / record["scale"]
        np.testing.assert_array_equal(z > 0, margin > 0)
        output.append(raw[KEYS].assign(arm=name, raw_score=values, threshold=limit, margin=margin,
                                      normalized_margin=z, predicted_y=(margin > 0).astype(int)))
        timings[name] = perf_counter() - start
    scale = {name: freeze["fit_records"]["final"][name]["scale"] for name in members}
    for name, constituent in chosen.items():
        start = perf_counter()
        result = blend(constituent, scores, scale)
        output.append(raw[KEYS].assign(arm=name, margin=result, normalized_margin=result,
                                      predicted_y=(result > 0).astype(int)))
        timings[name] = perf_counter() - start
    return pd.concat(output, ignore_index=True), timings


def replay_f0():
    prior = read_json(BASE_REPLAY / "phase2_predictions/manifest.json")
    for name in ("f0.csv", "keys.csv", "session_coverage.csv", "manifest.json"):
        if digest(REPLAY_INPUTS / name) != prior["input_hashes"][name]:
            raise ValueError(f"Saved replay {name} differs from its input manifest")
    keys = frame(REPLAY_INPUTS / "keys.csv")
    ordered = aligned(keys, frame(REPLAY_INPUTS / "f0.csv"))
    return ordered, keys, {name: digest(REPLAY_INPUTS / name) for name in
                           ("manifest.json", "f0.csv", "keys.csv", "session_coverage.csv")}


def run(mode, training, output, requested=None, template=None, update=None, previous=None):
    if output.exists():
        raise FileExistsError(output)
    frozen_path = training / "frozen_scales.json"
    state = read_json(frozen_path)
    if (state["training_cutoff"] != "2025-12-31"
            or state["versions"] != {"sklearn": sklearn.__version__, "xgboost": xgb.__version__}
            or state["feature_code_sha256"] != digest(ROOT / "shared/features.py")
            or state["preprocessing_code_sha256"] != digest(ROOT / "shared/preprocessing.py")):
        raise ValueError("F0 rules or inference runtime differ from the frozen ensemble")
    ids, _ = load_metadata(ROOT / "data")
    if mode == "phase1":
        if any(x is not None for x in (template, update, previous)):
            raise ValueError("Phase 1 uses the fixed repository template and updated F0")
        template = TEMPLATE
        stocks, dates = load_submission_template(template, ids)
        if len(dates) != 84:
            raise ValueError("Expected 84 official Phase 1 dates")
        raw = require_template_features(load_f0_dataset(UPDATED_F0), stocks, dates)
        provenance = {"template_sha256": digest(template), "f0_file_sha256": digest(UPDATED_F0)}
    elif template is None:
        if update is not None or previous is not None:
            raise ValueError("A one-session update requires its official template")
        raw, keys, provenance = replay_f0()
    else:
        if update is None or previous is None:
            raise ValueError("Supply --update and --previous-session with a one-session template")
        requested = requested or PRIMARY
        raw, prior, day, _, _ = phase2_features(template, update, previous)
        provenance = {"template_sha256": digest(template), "update_dir": str(update),
                      "f0_sha256": sha256(raw.to_csv(index=False).encode()).hexdigest(),
                      "date": day, "previous_stock_date": prior}
    output_rows, runtime = run_frozen(raw, state, requested)
    if not output_rows.groupby("arm").size().eq(len(raw)).all() or not output_rows.predicted_y.isin([0, 1]).all():
        raise ValueError("Expected full binary predictions for every requested arm")
    prior_hashes = {}
    if mode == "phase1":
        for member, group in output_rows.loc[output_rows["arm"].isin(SAVED_WIDE)].groupby("arm"):
            candidate = build_submission(group, template, ids)
            prior = pd.read_csv(SAVED_WIDE[member], dtype={"id": str})
            pd.testing.assert_frame_equal(candidate, prior)
            prior_hashes[member] = digest(SAVED_WIDE[member])
    output.mkdir(parents=True)
    hashes = {}
    if template:
        for name, group in output_rows.loc[output_rows["arm"].isin(ENSEMBLES)].groupby("arm"):
            path = output / f"{name}_exploratory.csv"
            expected = build_submission(group, template, ids)
            write_submission(group, template, path, ids)
            pd.testing.assert_frame_equal(expected, pd.read_csv(path, dtype={"id": str}))
            hashes[name] = digest(path)
    else:
        output_rows = output_rows.merge(keys, on=KEYS, how="left", sort=False, validate="many_to_one")
    output_rows.to_csv(output / "predictions.csv", index=False)
    write_json(output / "manifest.json", {"mode": mode, "status": "exploratory_frozen_predictions",
               "requested_arm": requested, "artifact_scale_manifest_sha256": digest(frozen_path),
               "prediction_sha256": digest(output / "predictions.csv"), "input_provenance": provenance,
               "rows_per_arm": len(raw), "prior_phase1_verified_hashes": prior_hashes,
               "csv_hashes": hashes, "inference_seconds": runtime})
    print(f"{mode}: {len(raw)} validated keys per represented arm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("phase1", "phase2"))
    parser.add_argument("--training", type=Path, default=TRAIN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=ENSEMBLES)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--previous-session")
    args = parser.parse_args()
    run(args.phase, args.training, args.output or (DEFAULT_PH1 if args.phase == "phase1" else DEFAULT_PH2),
        args.arm, args.template, args.update, args.previous_session)
