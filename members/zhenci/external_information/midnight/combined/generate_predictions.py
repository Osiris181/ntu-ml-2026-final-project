"""Apply frozen models and save Phase 1 candidates or Phase 2 replay predictions. No fitting."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from common import (ARMS, DEFAULT_TRAIN, M1, N1, N2, NEW, ROOT, HERE, digest, frozen_score,
                    join_blocks, mops_matrices, read_json, recipe, write_json)
from experiment import RAW_F0, TEMPLATE, phase1_inputs, require_template_features, load_f0_dataset
from retrospective_features import phase1_features
from shared.submission import build_submission, write_submission

PHASE1 = HERE / "local" / "phase1_predictions"
PHASE2 = HERE / "local" / "phase2_predictions"
SUBMISSIONS = ROOT / "submissions"
PRIOR_SUBMISSIONS = {"L2": "l2_b", M1: "m1_lag_b", N1: "n1_mops_b", N2: "n2_mops_retrospective_b"}


def table(path):
    return pd.read_csv(path, dtype={"stock_id": str}, parse_dates=["date"])


def frozen_predictions(training, f0, tx, mops):
    rules = recipe()
    if read_json(training / "manifest.json")["rules"] != rules:
        raise ValueError("Frozen training rule differs from L2")
    results, manifests, runtime = [], {}, {}
    for arm in ARMS:
        start = perf_counter()
        raw = join_blocks(f0, arm, tx, mops)
        calls, sha = frozen_score(arm, raw, training, rules)
        results.append(calls.assign(arm=f"{arm}-B"))
        manifests[arm] = sha
        runtime[arm] = perf_counter() - start
    return pd.concat(results, ignore_index=True), manifests, runtime


def save_predictions(output, frame, metadata):
    output.mkdir(parents=True, exist_ok=False)
    path = output / "predictions.csv"
    frame.to_csv(path, index=False)
    write_json(output / "manifest.json", {**metadata, "prediction_sha256": digest(path),
               "status": "frozen_exploratory_predictions"})


def phase1(training, output, submission_dir):
    new_submissions = {
        arm: submission_dir / f"zhenci_{arm.lower().replace('-', '_')}_b_exploratory_phase1.csv" for arm in NEW}
    if output.exists() or any(p.exists() for p in new_submissions.values()):
        raise FileExistsError("Existing Phase 1 outputs are preserved. Use another replay workspace.")
    ids, _, stocks, dates = phase1_inputs()
    f0 = require_template_features(load_f0_dataset(RAW_F0), stocks, dates)
    tx, tx_sources = phase1_features(dates)
    mops, source_hashes = mops_matrices()
    if read_json(training / "manifest.json")["mops_features"] != source_hashes:
        raise ValueError("MOPS Phase 1 features differ from the frozen matrices")
    results, manifests, runtime = frozen_predictions(training, f0, tx, mops)
    prior_hashes = {}
    exports = {}
    for arm in ARMS:
        selected = results.loc[results["arm"].eq(f"{arm}-B")]
        generated = build_submission(selected, TEMPLATE, ids)
        if arm in PRIOR_SUBMISSIONS:
            path = SUBMISSIONS / f"zhenci_{PRIOR_SUBMISSIONS[arm]}_exploratory_phase1.csv"
            archived = pd.read_csv(path, dtype={"id": str})
            pd.testing.assert_frame_equal(generated, archived)
            prior_hashes[arm] = digest(path)
        else:
            exports[arm] = selected
    for arm, selected in exports.items():
        write_submission(selected, TEMPLATE, new_submissions[arm], ids)
    save_predictions(output, results, {"candidate_rule": "B", "template_sha256": digest(TEMPLATE),
                     "model_manifest_sha256": manifests, "prediction_runtime_seconds": runtime, "rows_per_arm": 4200,
                     "archived_submissions_verified": prior_hashes, "tx_sources": tx_sources, "mops_matrices": source_hashes,
                     "new_csv_sha256": {arm: digest(path) for arm, path in new_submissions.items()}})
    print("Phase 1: 4,200 validated predictions per arm. Four saved control CSVs reproduced.")


def phase2(training, output, inputs):
    if output.exists():
        raise FileExistsError(output)
    f0, tx, mops = (table(inputs / f"{name}.csv") for name in ("f0", "tx", "mops"))
    keys = table(inputs / "keys.csv")
    if not f0[["stock_id", "date"]].reset_index(drop=True).equals(keys[["stock_id", "date"]]):
        raise ValueError("Replay feature keys differ from required key order")
    results, manifests, runtime = frozen_predictions(training, f0, tx, mops)
    results = results.merge(keys, on=["stock_id", "date"], sort=False, validate="many_to_one")
    counts = results.groupby(["arm", "date"]).size()
    if len(counts) != 66 or not counts.eq(50).all() or not results.predicted_y.isin([0, 1]).all():
        raise ValueError("Expected six arms and 50 binary calls for all 11 scheduled dates")
    archive = pd.read_csv(inputs / "session_coverage.csv")
    for col in ("mops_count_1d_observed", "mops_count_3d_observed", "mops_count_5d_observed"):
        if not archive[col].between(0, 50).all():
            raise ValueError("Invalid disclosure coverage")
    save_predictions(output, results, {"candidate_rule": "B", "rows_per_arm": 550, "model_manifest_sha256": manifests,
                     "prediction_runtime_seconds": runtime,
                     "input_hashes": {name: digest(inputs / name) for name in
                                      ("manifest.json", "session_coverage.csv", "keys.csv", "f0.csv", "tx.csv", "mops.csv")}})
    print("Phase 2: 550 frozen local predictions per arm across 11 scheduled dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["phase1", "phase2"])
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--submissions", type=Path, default=SUBMISSIONS, help="New Phase 1 CSV destination")
    args = parser.parse_args()
    if args.phase == "phase1":
        phase1(args.training, args.output or PHASE1, args.submissions)
    else:
        from prepare_inputs import DEFAULT_INPUTS
        phase2(args.training, args.output or PHASE2, args.inputs or DEFAULT_INPUTS)
