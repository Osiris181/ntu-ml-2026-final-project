"""Generate frozen W4 retrospective predictions or a manual dated shadow record."""

import argparse
from datetime import datetime, time
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn

from settings import (ARMS, CONFIG, DESIGN, EXT, EXT_ARMS, EXT_CONFIG, EXT_MODELS, L3_FIXED, L3_ORIGINAL,
                      MODELS, PREDICTIONS, REFERENCE, ROOT, SHADOW, W3_LOCAL)
from common import BASE, KEYS, align, digest, read_json, table, write_json
from members.zhenci.ridge_regression.w3.generate_predictions import as_of, prediction_rows, source_frames
from members.zhenci.ridge_regression.l3.export_phase2 import ARTIFACT, predict
from shared.data_loader import load_global, load_market, load_metadata
from shared.submission import build_submission, load_submission_template, write_submission

TAIPEI = ZoneInfo("Asia/Taipei")
CONTROL_ARMS = (L3_ORIGINAL, L3_FIXED, REFERENCE)


def checked_models(models, arms=ARMS, config=CONFIG):
    study = read_json(models / "manifest.json")
    w3_ref = W3_LOCAL / "frozen/W3-2/manifest.json"
    if (study["config_sha256"] != digest(config) or study["w3_2_sha256"] != digest(w3_ref)
            or study["l3_manifest_sha256"] != digest(ARTIFACT / "manifest.json")
            or study["sklearn"] != sklearn.__version__ or study["numpy"] != np.__version__
            or study["pandas"] != pd.__version__):
        raise ValueError("Frozen W4 configuration, dependency versions or control lineage changed")
    origin = read_json(w3_ref)
    if config == EXT_CONFIG and study["base_config_sha256"] != digest(CONFIG):
        raise ValueError("The extension must use the original W4 configuration")
    for arm, years in arms.items():
        path = models / arm / "manifest.json"
        manifest = read_json(path)
        if (digest(path) != study["model_manifests"][arm] or manifest["half_life_years"] != years
                or manifest["train_end"] != DESIGN["cutoff"] or manifest["delta"] != origin["delta"]
                or manifest["file_sha256"]["preprocessor.json"] != origin["file_sha256"]["preprocessor.json"]):
            raise ValueError(f"Frozen {arm} does not match the documented comparison")
        if any(digest(ROOT / name) != sha for name, sha in manifest["feature_source_sha256"].items()):
            raise ValueError("Frozen feature source has changed")
    return study


def weighted(raw, models, include_a=True, arms=ARMS):
    if raw.date.le(DESIGN["cutoff"]).any():
        raise ValueError("W4 evaluation cannot overlap the October training cutoff")
    groups = []
    for name in arms:
        frozen = predict(raw, models / name, {"candidate": name, "params": DESIGN["ridge"]}, expected_rows=len(raw))
        groups.append(frozen.assign(arm=name + "-B"))
        if include_a:
            groups.append(frozen.assign(arm=name + "-A", decision_threshold=0., predicted_y=frozen.predicted_return.gt(0).astype(int)))
    return pd.concat(groups, ignore_index=True)


def market_hash(folder):
    return {file.relative_to(folder).as_posix(): digest(file)
            for file in [*sorted((folder / "market").glob("*.csv")), folder / "global/global_data.csv"]}


def replay(models, output):
    if output.exists():
        raise FileExistsError(output)
    state = checked_models(models)
    path = W3_LOCAL / "predictions/phase2_predictions.csv"
    w3 = read_json(path.parent / "manifest.json")
    if digest(path) != w3["predictions_sha256"][path.name]:
        raise ValueError("W3 replay predictions changed")
    historical = table(path)
    reference = historical.loc[historical.arm.eq(REFERENCE)]
    provenance = w3["phase2_vintages"]
    _, universe = load_metadata(BASE)
    original, globals_ = load_market(BASE), load_global(BASE)
    caches, feature_sets, source_hashes = {}, [], {}
    for record in provenance:
        day = pd.Timestamp(record["date"])
        keys = reference.loc[reference.date.eq(day), KEYS]
        if len(keys) != 50:
            raise ValueError("Incomplete W3 roster")
        label = record["bundle"]
        if label not in caches:
            directory = ROOT / label / "data"
            caches[label] = source_frames(directory, universe)
            source_hashes[label] = market_hash(directory)
        _, corrected = as_of(original, globals_, *caches[label], keys, record["prior_session"])
        feature_sets.append(corrected)
    corrected = align(reference, pd.concat(feature_sets, ignore_index=True), exact=True)
    uniform = predict(corrected, W3_LOCAL / "frozen/W3-2", {"candidate": "W3-2"}, expected_rows=len(corrected))
    np.testing.assert_allclose(uniform.predicted_return, reference.predicted_return, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(uniform.predicted_y, reference.predicted_y)
    preserved = [*CONTROL_ARMS, "W3-2-A", "W3-1-B"]
    controls = historical.loc[historical.arm.isin(preserved)]
    vintages = reference[["date", "key_basis", "bundle", "prior_session", "template_sha256"]].drop_duplicates()
    added = weighted(corrected, models).merge(vintages, on="date", sort=False, validate="many_to_one")
    output.mkdir(parents=True)
    merged = pd.concat([controls, added], ignore_index=True)
    merged.to_csv(output / "phase2_predictions.csv", index=False)
    corrected.to_csv(output / "corrected_f0.csv", index=False)
    scorings = W3_LOCAL / "scores/manifest.json"
    write_json(output / "manifest.json", {"config": state, "w3_phase2_predictions_sha256": digest(path),
        "w3_scope_manifest_sha256": digest(scorings), "w3_scopes": read_json(scorings)["phase2_scopes"],
        "source_bundles": source_hashes, "predictions_sha256": digest(output / "phase2_predictions.csv"),
        "features_sha256": digest(output / "corrected_f0.csv"), "forecasts_per_arm": len(reference),
        "phase1": "training overlap / not applicable"})
    print(f"Replayed {len(reference)} keys per arm", flush=True)


def replay_extension(models, base, output):
    if output.exists():
        raise FileExistsError(output)
    state = checked_models(models, EXT_ARMS, EXT_CONFIG)
    manifest = read_json(base / "manifest.json")
    f0, predictions = base / "corrected_f0.csv", base / "phase2_predictions.csv"
    if digest(f0) != manifest["features_sha256"] or digest(predictions) != manifest["predictions_sha256"]:
        raise ValueError("The original W4 replay features or predictions changed")
    main = table(predictions)
    reference = main.loc[main.arm.eq(REFERENCE)]
    raw = align(reference, table(f0), exact=True)
    uniform = predict(raw, W3_LOCAL / "frozen/W3-2", {"candidate": "W3-2"}, expected_rows=len(raw))
    np.testing.assert_allclose(uniform.predicted_return, reference.predicted_return, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(uniform.predicted_y, reference.predicted_y)
    vintages = reference[["date", "key_basis", "bundle", "prior_session", "template_sha256"]].drop_duplicates()
    new = weighted(raw, models, arms=EXT_ARMS).merge(vintages, on="date", sort=False, validate="many_to_one")
    output.mkdir(parents=True)
    result = output / "phase2_predictions.csv"
    pd.concat([main, new], ignore_index=True).to_csv(result, index=False)
    write_json(output / "manifest.json", {**manifest, "extension": state, "base_replay_manifest_sha256": digest(base / "manifest.json"),
               "predictions_sha256": digest(result)})
    print(f"Extended the same {len(reference)} F0 keys for each new arm", flush=True)


def is_prospective(stamp, day):
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return False
    local = stamp.astimezone(TAIPEI)
    return local.date().isoformat() == day and local.time() < time(9)


def shadow(models, ledger, template, update, prior, extension_models=None, extra=None):
    requested = datetime.now(TAIPEI)
    checked_models(models)
    if extension_models is not None:
        checked_models(extension_models, EXT_ARMS, EXT_CONFIG)
    ids, universe = load_metadata(BASE)
    stocks, dates = load_submission_template(template, ids)
    if len(dates) != 1:
        raise ValueError("A shadow run requires one official Phase 2 template date")
    day = dates[0]
    if (ledger / "prospective" / day).exists():
        raise FileExistsError(f"Prospective predictions are already frozen for {day}")
    keys = pd.DataFrame({"stock_id": stocks, "date": pd.Timestamp(day)})
    data = update / "data" if (update / "data").is_dir() else update
    original, corrected = as_of(load_market(BASE), load_global(BASE), *source_frames(data, universe), keys, prior)
    ctl = prediction_rows(original, corrected, W3_LOCAL / "frozen", ("W3-2",))
    parts = [ctl.loc[ctl.arm.isin(CONTROL_ARMS)], weighted(corrected, models, include_a=False)]
    if extension_models is not None:
        parts.append(weighted(corrected, extension_models, include_a=False, arms=EXT_ARMS))
    extra_records = {}
    if extra is not None:
        extra_forecasts, extra_records = extra(corrected)
        if set(extra_records) != set(extra_forecasts.arm) or set(extra_records).intersection(pd.concat(parts).arm):
            raise ValueError("Extra shadow artifact lineage differs from its prediction arms")
        parts.append(extra_forecasts)
    forecasts = pd.concat(parts)
    records = {}
    placeholder = ledger / "staging" / uuid4().hex
    placeholder.mkdir(parents=True)
    for side, raw in (("original", original), ("corrected", corrected)):
        raw.to_csv(placeholder / f"{side}_f0.csv", index=False)
    for arm, group in forecasts.groupby("arm"):
        save = placeholder / f"{arm}.csv"
        write_submission(group, template, save, ids)
        pd.testing.assert_frame_equal(build_submission(group, template, ids), pd.read_csv(save, dtype={"id": str}))
        if arm in extra_records:
            records[arm] = {**extra_records[arm], "csv": save.name, "csv_sha256": digest(save),
                            "feature_sha256": digest(placeholder / "corrected_f0.csv")}
            continue
        if arm.startswith("L3"):
            folder = ARTIFACT
        else:
            id_ = arm.rsplit("-", 1)[0]
            if id_ == "W3-2":
                folder = W3_LOCAL / "frozen/W3-2"
            else:
                folder = (extension_models if id_ in EXT_ARMS else models) / id_
        state = read_json(folder / "manifest.json")
        feature_path = placeholder / ("original_f0.csv" if arm == L3_ORIGINAL else "corrected_f0.csv")
        records[arm] = {"csv": save.name, "csv_sha256": digest(save), "feature_sha256": digest(feature_path),
            "model_sha256": digest(folder / "model.joblib"), "preprocessor_sha256": digest(folder / "preprocessor.json"),
            "artifact_manifest_sha256": digest(folder / "manifest.json"), "cutoff": state["train_end"],
            "decision": state["decision"], "delta": state["delta"]}
    snapshot = {"bundle": str(data), "bundle_sha256": market_hash(data),
                "base_global_sha256": digest(BASE / "global/global_data.csv"),
                "base_market_sha256": {file.name: digest(file) for file in sorted((BASE / "market").glob("*.csv"))}}
    diagnostic = {}
    if extra is not None:
        continuous = placeholder / "extra_forecasts.csv"
        extra_forecasts.to_csv(continuous, index=False)
        diagnostic["extra_forecasts"] = {"csv": continuous.name, "sha256": digest(continuous)}
    finished = datetime.now(TAIPEI)
    prospective = is_prospective(requested, day) and is_prospective(finished, day)
    lineage = {"date": day, "requested_taipei": requested.isoformat(),
        "generated_taipei": finished.isoformat(), "status": "prospective" if prospective else "retrospective_or_late",
        "template_sha256": digest(template), "stock_ids_ordered": stocks, "previous_session": prior, "arms": records,
        "input_identity": snapshot, **diagnostic}
    prospective_path = ledger / "prospective"
    prospective_path.mkdir(parents=True, exist_ok=True)
    write_json(placeholder / "manifest.json", lineage)
    if prospective and not is_prospective(datetime.now(TAIPEI), day):
        prospective = False
        lineage["status"] = "retrospective_or_late"
        write_json(placeholder / "manifest.json", lineage)
    tier = "prospective" if prospective else "retrospective"
    destination = ledger / tier / (day if prospective else f"{day}_{finished.strftime('%Y%m%dT%H%M%S%f')}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    placeholder.rename(destination)
    print(f"{tier}: {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "replay-extension", "shadow"))
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--extension-models", type=Path, default=EXT_MODELS)
    parser.add_argument("--base-replay", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--previous-session")
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.models, args.output or PREDICTIONS)
    elif args.action == "replay-extension":
        replay_extension(args.extension_models, args.base_replay, args.output or EXT / "predictions")
    else:
        if not all((args.template, args.update, args.previous_session)):
            parser.error("shadow requires --template, --update and --previous-session")
        ledger = args.output or SHADOW
        try:
            shadow(args.models, ledger, args.template, args.update, args.previous_session, args.extension_models)
        except Exception as error:
            folder = ledger / "failures"
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / f"{uuid4().hex}.json", {"timestamp_taipei": datetime.now(TAIPEI).isoformat(),
                "template": str(args.template), "update": str(args.update), "error": str(error)})
            raise
