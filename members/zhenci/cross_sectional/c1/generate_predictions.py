"""Frozen C1 historical/Phase 2 inference and the combined manual shadow workflow."""

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn

from c1_common import (ARMS, BASE, CONFIG, HISTORY, KEYS, MODELS, PREDICTIONS, ROOT, SHADOW, W4_BASE, W4_EXTENSION,
                       align, digest, read_json, roster, table, write_json)
from c1_model import Preprocessor, complete_roster, compose
from members.zhenci.ridge_regression.w4.generate_predictions import TAIPEI, shadow
from shared.data_loader import load_global, load_market
from shared.features import load_f0_dataset


def load_components(models, scope, ids):
    run = read_json(models / "manifest.json")
    directory = models / scope
    path = directory / "manifest.json"
    if (digest(CONFIG) != run["config_sha256"] or digest(path) != run["cutoff_manifests_sha256"][scope]
            or run["versions"] != {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
            or any(digest(ROOT / file) != sha for file, sha in run["feature_code_sha256"].items())):
        raise ValueError("Frozen C1 definitions, dependency versions or fit manifest changed")
    meta = read_json(path)
    if meta["target_stock_ids"] != ids or any(digest(directory / f) != h for f, h in meta["model_files_sha256"].items()):
        raise ValueError("Model artifacts or fixed target roster changed")
    models = {part: {"pre": Preprocessor(part, read_json(directory / f"{part}_preprocessor.json")),
                     **{weight: joblib.load(directory / f"{part}_{weight}.joblib") for weight in ("uniform", "recent")}}
              for part in ("market", "stock")}
    return models, meta


def infer(raw, models, scope, ids):
    loaded, state = load_components(models, scope, ids)
    if raw.date.le(state["cutoff"]).any():
        raise ValueError("Prediction dates overlap training")
    start = perf_counter()
    rows, coverage = compose(raw, ids, loaded, state["delta"])
    elapsed = perf_counter() - start
    return rows, coverage, elapsed


def replay(models, output):
    ids, _ = roster()
    f0_path = BASE / "processed/f0.csv"
    model_manifest = read_json(models / "manifest.json")
    if digest(f0_path) != model_manifest["historical_f0_sha256"]:
        raise ValueError("Historical F0 archive changed")
    raw = load_f0_dataset(f0_path)
    prices, index = load_market(BASE), load_global(BASE)
    old_hist_path = HISTORY / "predictions.csv"
    old_hist = table(old_hist_path)
    history_meta = read_json(HISTORY / "manifest.json")
    if history_meta["f0_sha256"] != digest(f0_path) or digest(HISTORY / "windows.csv") != model_manifest["historical_windows_sha256"]:
        raise ValueError("Historical replay windows or inputs differ from the fitted C1 record")
    history, complete, gaps, audits, seconds = [], [], [], [], []
    for scope, records in old_hist.groupby("scope", sort=True):
        keys = records.loc[records.arm.eq("update-B"), KEYS]
        snapshots, missing = complete_roster(raw, keys.date, ids, prices, index)
        forecasts, coverage, elapsed = infer(snapshots, models, scope, ids)
        hits = [align(keys, g) for _, g in forecasts.groupby("arm", sort=False)]
        history.append(pd.concat([records, pd.concat(hits).assign(scope=scope)], ignore_index=True))
        complete.append(forecasts.assign(scope=scope))
        gaps.append(missing.assign(scope=scope))
        audits.append(coverage.assign(scope=scope))
        seconds.append({"scope": scope, "feature_keys": len(snapshots), "scoring_keys": len(keys), "seconds": elapsed})

    w4 = W4_EXTENSION / "predictions"
    w4_meta = read_json(w4 / "manifest.json")
    old_p2_path = w4 / "phase2_predictions.csv"
    w4_f0 = W4_BASE / "predictions/corrected_f0.csv"
    p2_manifest = W4_EXTENSION / "scores/manifest.json"
    score_meta = read_json(p2_manifest)
    if (digest(old_p2_path) != w4_meta["predictions_sha256"] or digest(old_p2_path) != score_meta["predictions_sha256"]
            or digest(w4_f0) != w4_meta["features_sha256"]):
        raise ValueError("W4 frozen Phase 2 replay differs from its archived inputs")
    old = table(old_p2_path)
    control = old.loc[old.arm.eq("W3-2-B")]
    raw_replay = align(control[KEYS], table(w4_f0), exact=True)
    new, coverage, elapsed = infer(raw_replay, models, "final", ids)
    provenance = control[["date", "key_basis", "bundle", "prior_session", "template_sha256"]].drop_duplicates()
    second = pd.concat([old, new.merge(provenance, on="date", validate="many_to_one")], ignore_index=True)
    audits.append(coverage.assign(scope="phase2"))
    seconds.append({"scope": "phase2", "feature_keys": len(raw_replay), "scoring_keys": None, "seconds": elapsed})
    output.mkdir(parents=True, exist_ok=False)
    tables = {"historical_matched.csv": pd.concat(history), "historical_full_c1_roster.csv": pd.concat(complete),
              "historical_feature_only_keys.csv": pd.concat(gaps), "phase2_predictions.csv": second,
              "inference_feature_coverage.csv": pd.concat(audits), "inference_times.csv": pd.DataFrame(seconds)}
    for file, data in tables.items():
        data.to_csv(output / file, index=False)
    write_json(output / "manifest.json", {"models_sha256": digest(models / "manifest.json"),
               "historical_reference_sha256": digest(old_hist_path), "phase2_reference_sha256": digest(old_p2_path),
               "phase2_f0_sha256": digest(w4_f0), "phase2_scope_manifest_sha256": digest(p2_manifest),
               "phase2_scopes": score_meta["scopes"], "phase1": "training overlap / not applicable",
               "files_sha256": {file: digest(output / file) for file in tables}})
    print(f"Frozen predictions on {len(raw_replay)} Phase 2 keys and the exact historical scoring keys", flush=True)


def shadow_with_c1(models, ledger, template, update, prior):
    ids, _ = roster()

    def extras(raw):
        component_models, meta = load_components(models, "final", ids)
        if raw.date.le(meta["cutoff"]).any():
            raise ValueError("Shadow date overlaps the final C1 training cutoff")
        rows, _ = compose(raw, ids, component_models, meta["delta"])
        manifest_hash = digest(models / "final/manifest.json")
        ancestors = {}
        for arm, (market, stock) in ARMS.items():
            artifacts = [f"market_{market}.joblib", f"stock_{stock}.joblib", "market_preprocessor.json", "stock_preprocessor.json"]
            ancestors[arm + "-B"] = {"artifact_manifest_sha256": manifest_hash, "cutoff": meta["cutoff"],
                                     "component_sha256": {path: meta["model_files_sha256"][path] for path in artifacts},
                                     "decision": "negative +delta, nonnegative -delta, missing 0", "delta": meta["delta"]}
        return rows.loc[rows.arm.str.endswith("-B")], ancestors

    try:
        shadow(W4_BASE / "frozen", ledger, template, update, prior, W4_EXTENSION / "frozen", extra=extras)
    except Exception as error:
        folder = ledger / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / f"{uuid4().hex}.json", {"date_taipei": datetime.now(TAIPEI).isoformat(),
                   "template": str(template), "update": str(update), "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "shadow"))
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--previous-session")
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.models, args.output or PREDICTIONS)
    elif all((args.template, args.update, args.previous_session)):
        shadow_with_c1(args.models, args.output or SHADOW, args.template, args.update, args.previous_session)
    else:
        parser.error("shadow requires --template, --update and --previous-session")
