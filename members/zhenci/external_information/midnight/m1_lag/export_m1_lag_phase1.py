"""Freeze the predefined M1-Lag-B candidate and evaluate the official template locally."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from retrospective_features import EXTRA, ROOT, join_extra, phase1_features
from train_m1_lag import (FILES, HERE, L2_OUTPUT, OUTPUT, artifact_metadata, calls, check_recipe, digest, fit,
                          load_history, read_json, save_artifact, score_validation, scores, write_json)

from members.zhenci.xgboost.e1.predict_e1 import require_template_features
from members.zhenci.xgboost.e1.train_e1 import join_f0
from shared.data_loader import KEYS, load_market, load_metadata, validate_keys
from shared.evaluation import CLOSE, OPEN
from shared.features import load_f0_dataset
from shared.splits import HOLDOUT
from shared.submission import load_submission_template, write_submission
from shared.updated_features import load_updated_market

TEMPLATE = ROOT / "sample_submission.csv"
UPDATED_F0 = ROOT / "data/processed/f0_with_updates.csv"
PHASE1_OUTPUT = HERE / "local" / "experiment_phase1"
SUBMISSION = ROOT / "submissions" / "zhenci_m1_lag_b_exploratory_phase1.csv"
L2_PHASE1 = L2_OUTPUT.parent / "phase1" / "phase1_predictions.csv"
PRICE_UPDATE = ROOT / "updated_data_7_Nov/data"
STATUS = "exploratory_offline_not_cleared_for_official_upload"


def freeze(folder, historical, history, rules):
    _, universe, market, f0 = load_history()
    train = market.loc[market["date"].between("2020-01-01", HOLDOUT.train_end)].reset_index(drop=True)
    if set(train["stock_id"]) != set(universe) or len(train) != len(market):
        raise ValueError("Final fit requires exactly the original complete through-2025 universe")
    raw = join_extra(join_f0(train, f0, include_label=False), historical)
    model, state, normalizer, seconds = fit(raw, train)
    reference = read_json(L2_OUTPUT.parent / "phase1" / "artifact" / "preprocessor.json")
    if state["f0"] != reference:
        raise ValueError("Final F0 preprocessing differs from the archived final L2 fit")
    metadata = artifact_metadata(train, normalizer, seconds, model, rules)
    save_artifact(folder, model, state, {
        **metadata, "status": STATUS, "candidate": "M1-Lag-B",
        "frozen_rule": rules["L2-B"], "training_cutoff": HOLDOUT.train_end,
        "completed_history_sha256": digest(history / "summary.json"),
        "historical_features_sha256": digest(history / "historical_feature_provenance.csv"),
    })


def predict(folder, raw, rule):
    manifest = read_json(folder / "manifest.json")
    if (manifest["frozen_rule"] != rule or manifest["candidate"] != "M1-Lag-B"
            or manifest["status"] != STATUS or manifest["training_cutoff"] != HOLDOUT.train_end):
        raise ValueError("Frozen artifact has unexpected candidate, threshold, cutoff, or permissions")
    for name in FILES:
        if digest(folder / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Frozen artifact file changed: {name}")
    model = joblib.load(folder / "model.joblib")
    state = read_json(folder / "preprocessor.json")
    p, encoded, seconds = scores(model, raw, state)
    if len(p) != 4200 or list(encoded.columns) != manifest["encoded_features"]:
        raise ValueError("Expected exactly 4,200 weighted scores in frozen feature order")
    return raw[KEYS].assign(weighted_score=p, predicted_y=calls(p, raw, rule)), seconds


def evaluate_locally(predictions, ids, all_ids, dates):
    original = load_market(ROOT / "data")
    if not PRICE_UPDATE.is_dir():
        return {"status": "unavailable", "reason": "Local September market update missing"}, pd.DataFrame()
    later = load_updated_market(PRICE_UPDATE, all_ids)
    if later["date"].min() <= original["date"].max():
        raise ValueError("Local outcome file overlaps original market source")
    price_cols = [*KEYS, OPEN, CLOSE]
    prices = pd.concat([original[price_cols], later[price_cols]], ignore_index=True)
    selected = prices.loc[prices["stock_id"].isin(ids) & prices["date"].isin(pd.to_datetime(dates))]
    validate_keys(selected)
    valid = np.isfinite(selected[[OPEN, CLOSE]]).all(axis=1) & selected[[OPEN, CLOSE]].gt(0).all(axis=1)
    if len(selected) != 4200 or not valid.all():
        return {"status": "unavailable", "reason": "Local adjusted prices incomplete or invalid",
                "valid_rows": int(valid.sum())}, pd.DataFrame()
    selected = selected.assign(y=selected[CLOSE].gt(selected[OPEN]).astype(int)).reset_index(drop=True)
    returns = ((selected[CLOSE] - selected[OPEN]) / selected[OPEN]).to_numpy()
    metrics, daily = [], []
    arms = {"M1-Lag-B": predictions}
    if L2_PHASE1.is_file():
        arms["L2-B"] = pd.read_csv(L2_PHASE1, dtype={"stock_id": str}, parse_dates=["date"])
    for arm, results in arms.items():
        aligned = selected[KEYS].merge(results, on=KEYS, how="left", validate="one_to_one", sort=False)
        if len(results) != len(aligned) or aligned[["weighted_score", "predicted_y"]].isna().any().any():
            raise ValueError(f"Frozen {arm} Phase 1 predictions do not cover exactly the local outcome keys")
        metric, _, days = score_validation("phase1", arm, selected, returns, aligned["weighted_score"].to_numpy(),
                                           aligned["predicted_y"].to_numpy(dtype=int))
        metrics.append(metric)
        daily.append(days)
    return {"status": "local_replay", "sources": ["data/market", "updated_data_7_Nov/data/market"],
            "metrics": metrics}, pd.concat(daily, ignore_index=True)


def export(history, output, submission, f0_path):
    if output.exists() or submission.exists():
        raise FileExistsError(f"Choose fresh Phase 1 paths: {output}, {submission}")
    rules = check_recipe()
    record = read_json(history / "summary.json")
    if record["models_fitted"] != 3 or record["phase1_candidate"] != "M1-Lag-B" or record["decision_rules"] != rules:
        raise ValueError("Complete the historical experiment before the predefined Phase 1 refit")
    for name, recorded in record["input_sha256"].items():
        if digest(ROOT / name) != recorded:
            raise ValueError(f"Historical experiment input changed: {name}")
    historical = pd.read_csv(history / "historical_feature_provenance.csv", parse_dates=["date"])
    if historical["date"].max() > pd.Timestamp(HOLDOUT.train_end):
        raise ValueError("Phase 1 training provenance has a post-2025 row")
    targets, universe = load_metadata(ROOT / "data")
    ids, dates = load_submission_template(TEMPLATE, targets)
    if len(dates) != 84 or min(dates) <= HOLDOUT.eval_end:
        raise ValueError("Expected the 84 official Phase 1 dates after the reserved holdout")
    start = perf_counter()
    futures, sources = phase1_features(dates)
    feature_seconds = perf_counter() - start
    f0 = require_template_features(load_f0_dataset(f0_path), ids, dates)
    raw = join_extra(f0, futures)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="m1-phase1-", dir=output.parent) as tmp:
        staged = Path(tmp) / "phase1"
        staged.mkdir()
        folder = staged / "artifact"
        freeze(folder, historical, history, rules)
        predictions, predict_seconds = predict(folder, raw, rules["L2-B"])
        csv_path = write_submission(predictions, TEMPLATE, staged / submission.name, targets)
        restored = pd.read_csv(csv_path, dtype={"id": str})
        if (restored.columns.tolist() != ["id", *dates] or restored["id"].tolist() != ids
                or not np.array_equal(restored[dates].to_numpy().ravel(), predictions["predicted_y"])):
            raise ValueError("M1-Lag Phase 1 CSV did not round-trip in original template order")
        predictions.to_csv(staged / "phase1_predictions.csv", index=False)
        futures.to_csv(staged / "phase1_feature_provenance.csv", index=False)
        # Realized prices enter only after freezing, inference and validation.
        outcome, daily = evaluate_locally(predictions, ids, universe, dates)
        if not daily.empty:
            daily.to_csv(staged / "phase1_daily_scores.csv", index=False)
            pd.DataFrame(outcome["metrics"]).to_csv(staged / "phase1_metrics.csv", index=False)
        write_json(staged / "export_manifest.json", {
            "status": STATUS, "candidate": "M1-Lag-B", "predictions": len(predictions),
            "dates": len(dates), "stock_ids": len(ids), "predicted_up": int(predictions["predicted_y"].sum()),
            "first_date": min(dates), "last_date": max(dates),
            "valid_futures_date_rows": int(futures[EXTRA[-1]].eq(0).sum()),
            "phase1_futures_sources": sources, "feature_processing_seconds": feature_seconds,
            "inference_seconds": predict_seconds, "template_sha256": digest(TEMPLATE),
            "phase1_f0_sha256": digest(f0_path), "artifact_manifest_sha256": digest(folder / "manifest.json"),
            "submission_sha256": digest(csv_path), "outcome_evaluation": outcome,
        })
        submission.parent.mkdir(parents=True, exist_ok=True)
        stream = submission.open("xb")
        try:
            with stream:
                stream.write(csv_path.read_bytes())
            staged.rename(output)
        except BaseException:
            submission.unlink()
            raise
    return submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=PHASE1_OUTPUT)
    parser.add_argument("--submission", type=Path, default=SUBMISSION)
    parser.add_argument("--f0", type=Path, default=UPDATED_F0)
    args = parser.parse_args()
    print(export(args.history, args.output_dir, args.submission, args.f0))
