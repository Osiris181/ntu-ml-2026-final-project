"""Generate frozen W3 predictions. Use phase2 with a template for one manual run."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from common import (AUDIT, BASE, COMPAT, EN1, FIXED, KEYS, MODELS, ORIG, P1_TEMPLATE, P1_UPDATE, PH2_LATE,
                    PREDICTIONS, REPLAY, ROOT, UNIVERSE, align, digest, read_json, table, write_json)
from w3_import import fix_sessions
from members.zhenci.ridge_regression.l3.export_phase2 import ARTIFACT, frozen_recipe, predict
from members.zhenci.ridge_regression.l3.train_l3 import PARAMS
from shared.data_loader import load_global, load_market, load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.features import build_f0_dataset, load_f0_dataset
from shared.preprocessing import F0_FEATURES, NUMERIC_FEATURES
from shared.submission import build_submission, load_submission_template, write_submission
from shared.updated_features import combine_feature_history, load_updated_market

NOVEMBER = ROOT / "updated_data_29_nov/data"


def frozen_arms(models):
    state = read_json(models / "manifest.json")
    if (state["primary_rule"] != "B" or digest(ARTIFACT / "manifest.json") != state["original_l3_manifest_sha256"]):
        raise ValueError("Frozen original artifact lineage differs")
    for arm, (_, cutoff, last, rows) in UNIVERSE.items():
        p = models / arm / "manifest.json"
        frozen = read_json(p)
        if (digest(p) != state["model_manifests"][arm] or frozen["train_end"] != cutoff
                or frozen["last_training_date"] != last or frozen["training_rows"] != rows
                or frozen["training_stocks"] != 100 or frozen["scikit_learn"] != sklearn.__version__
                or frozen["features"] != list(F0_FEATURES) or frozen["params"] != PARAMS):
            raise ValueError(f"Frozen {arm} model lineage differs")
        if any(digest(ROOT / file) != sha for file, sha in frozen["feature_source_sha256"].items()):
            raise ValueError("Frozen feature or preprocessing definitions changed")
    return state


def prediction_rows(old, corrected, models, arms, controls=True):
    pd.testing.assert_frame_equal(old[KEYS], corrected[KEYS])
    rows = []
    if controls:
        original = frozen_recipe()
        for arm, raw in ((ORIG, old), (FIXED, corrected)):
            rows.append(predict(raw, ARTIFACT, original, expected_rows=len(raw)).assign(arm=arm))
    for arm in arms:
        meta = read_json(models / arm / "manifest.json")
        if corrected.date.min() <= pd.Timestamp(meta["train_end"]):
            raise ValueError(f"{arm} training cutoff overlaps prediction dates")
        base = predict(corrected, models / arm, {"candidate": arm, "params": PARAMS}, expected_rows=len(corrected))
        rows.append(base.assign(arm=arm + "-B"))
        rows.append(base.assign(arm=arm + "-A", decision_threshold=0., predicted_y=base.predicted_return.gt(0).astype(int)))
    return pd.concat(rows, ignore_index=True)


def source_frames(folder, universe):
    return load_updated_market(folder, universe), load_global(folder)


def as_of(original, original_global, update, update_global, keys, previous):
    if keys.date.nunique() != 1:
        raise ValueError("A live feature build needs one prediction date")
    day = keys.date.iloc[0]
    if not pd.Timestamp(previous) < day:
        raise ValueError("Declared completed session must precede the prediction date")
    market, globals_ = combine_feature_history(original.loc[original.date.lt(day)], update.loc[update.date.lt(day)],
        original_global.loc[original_global.date.lt(day)], update_global.loc[update_global.date.lt(day)])
    fixed, fixed_global = fix_sessions(market, globals_)
    prior = fixed.loc[fixed.stock_id.isin(keys.stock_id)].groupby("stock_id").date.max().reindex(keys.stock_id)
    if not prior.eq(pd.Timestamp(previous)).all() or fixed.date.max() != pd.Timestamp(previous):
        raise ValueError("Data do not include the declared completed prior session for all 50 stocks")
    return tuple(aligned_f0(values, index, keys) for values, index in ((market, globals_), (fixed, fixed_global)))


def aligned_f0(market, index, keys):
    feature_rows = pd.concat([market, keys[KEYS]], ignore_index=True)
    return align(keys, build_f0_dataset(feature_rows, index))


def phase1(original, original_global, universe, ids, models, output):
    stocks, dates = load_submission_template(P1_TEMPLATE, ids)
    keys = pd.MultiIndex.from_product([stocks, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    if len(keys) != 4200:
        raise ValueError("Expected the complete 84-date official Phase 1 sample")
    latest = keys.date.max()
    stock, index = source_frames(P1_UPDATE, universe)
    merged, globals_ = combine_feature_history(original, stock, original_global, index)
    merged, globals_ = merged.loc[merged.date.le(latest)], globals_.loc[globals_.date.lt(latest)]
    clean, clean_index = fix_sessions(merged, globals_)
    old, new = (align(keys, build_f0_dataset(market, source)) for market, source in ((merged, globals_), (clean, clean_index)))
    f0 = load_f0_dataset(BASE / "processed/f0_with_updates.csv")
    pd.testing.assert_frame_equal(old, align(keys, f0), atol=1e-12, rtol=1e-12)
    pred = prediction_rows(old, new, models, ("W3-1",))
    known = ROOT / "submissions/zhenci_l3_b_exploratory_phase1.csv"
    pd.testing.assert_frame_equal(build_submission(pred.loc[pred.arm.eq(ORIG)], P1_TEMPLATE, ids),
                                  pd.read_csv(known, dtype={"id": str}))
    out = output / "phase1_W3-1-B_exploratory.csv"
    chosen = pred.loc[pred.arm.eq("W3-1-B")]
    write_submission(chosen, P1_TEMPLATE, out, ids)
    pd.testing.assert_frame_equal(build_submission(chosen, P1_TEMPLATE, ids), pd.read_csv(out, dtype={"id": str}))
    return pred, {"phase1_template_sha256": digest(P1_TEMPLATE), "phase1_csv_sha256": digest(out),
                  "original_phase1_csv_sha256": digest(known), "phase1_rows_per_arm": len(keys),
                  "phase1_changed_feature_cells": int((~np.isclose(old[list(NUMERIC_FEATURES)], new[list(NUMERIC_FEATURES)],
                                                        rtol=1e-10, atol=1e-12, equal_nan=True)).sum())}


def phase2(original, original_global, universe, ids, models):
    keys_path = REPLAY / "keys.csv"
    old_keys = table(keys_path)
    archived = read_json(EN1 / "phase2/manifest.json")
    for name in ("keys.csv", "f0.csv"):
        if digest(REPLAY / name) != archived["input_provenance"][name]:
            raise ValueError(f"Archived Phase 2 source changed: {name}")
    scopes = read_json(EN1 / "scores/phase2_evaluation_manifest.json")["comparison_dates"]
    archived_f0 = table(REPLAY / "f0.csv")
    manifest = read_json(REPLAY / "manifest.json")
    for name, sha in manifest["input_hashes"].items():
        if digest(NOVEMBER / name.replace("\\", "/")) != sha:
            raise ValueError(f"November replay data vintage changed: {name}")
    sessions = table(REPLAY / "session_coverage.csv").set_index("date")
    bank = source_frames(NOVEMBER, universe)
    old_frames, new_frames, provenance = [], [], []
    for date, keys in old_keys.groupby("date", sort=True):
        day = date.date().isoformat()
        prior = sessions.at[date, "previous_stock_date"]
        raw, updated = as_of(original, original_global, *bank, keys, prior)
        pd.testing.assert_frame_equal(raw, align(keys, archived_f0), atol=1e-12, rtol=1e-12)
        old_frames.append(raw)
        new_frames.append(updated)
        provenance.append({"date": day, "key_basis": keys.key_basis.unique().item(), "prior_session": prior,
                           "bundle": NOVEMBER.parent.name, "template_sha256": sessions.at[date, "template_sha256"]
                           if pd.notna(sessions.at[date, "template_sha256"]) else None})
    for day, (bundle, prior) in PH2_LATE.items():
        provided = bundle / "sample_submission (3).csv"
        basis = "official_template" if provided.is_file() else "roster_proxy"
        if provided.is_file():
            roster, dates = load_submission_template(provided, ids)
            if dates != [day]:
                raise ValueError("Replay template date differs")
        else:
            roster = ids
        keys = pd.DataFrame({"stock_id": roster, "date": pd.Timestamp(day)})
        raw, updated = as_of(original, original_global, *source_frames(bundle / "data", universe), keys, prior)
        old_frames.append(raw)
        new_frames.append(updated)
        provenance.append({"date": day, "key_basis": basis, "prior_session": prior, "bundle": bundle.name,
                           "template_sha256": digest(provided) if provided.is_file() else None})
    old, new = (pd.concat(frames, ignore_index=True) for frames in (old_frames, new_frames))
    pred = prediction_rows(old, new, models, UNIVERSE)
    original_calls = pred.loc[pred.arm.eq(ORIG)]
    frozen = table(EN1 / "phase2/predictions.csv").loc[lambda x: x.arm.eq("L3-B")]
    past = align(frozen, original_calls)
    np.testing.assert_array_equal(past.predicted_y, frozen.predicted_y)
    np.testing.assert_allclose(past.predicted_return, frozen.raw_score, rtol=0, atol=1e-12)
    for day in PH2_LATE:
        saved = pd.read_csv(ROOT / f"submissions/zhenci_l3_b_phase2_{day}.csv", dtype={"id": str})
        now = original_calls.loc[original_calls.date.eq(day)]
        np.testing.assert_array_equal(now.stock_id, saved.id)
        np.testing.assert_array_equal(now.predicted_y, saved[day])
    pred = pred.merge(pd.DataFrame(provenance).assign(date=lambda x: pd.to_datetime(x.date)), on="date", validate="many_to_one")
    return pred, {"original_scopes": scopes, "phase2_vintages": provenance, "archived_november_calls_verified": len(frozen)}


def replay(models, output):
    if output.exists():
        raise FileExistsError(output)
    state = frozen_arms(models)
    ids, universe = load_metadata(BASE)
    original, index = load_market(BASE), load_global(BASE)
    output.mkdir(parents=True)
    p1, m1 = phase1(original, index, universe, ids, models, output)
    p2, m2 = phase2(original, index, universe, ids, models)
    for path, rows in ((output / "phase1_predictions.csv", p1), (output / "phase2_predictions.csv", p2)):
        rows.to_csv(path, index=False)
    write_json(output / "manifest.json", {**m1, **m2, "frozen": state,
            "predictions_sha256": {f: digest(output / f) for f in ("phase1_predictions.csv", "phase2_predictions.csv")}})
    print("Frozen predictions generated for Phase 1 and Phase 2", flush=True)


def manual(models, output, template, bundle, prior, arm):
    if output.exists():
        raise FileExistsError(output)
    frozen_arms(models)
    ids, universe = load_metadata(BASE)
    stocks, dates = load_submission_template(template, ids)
    if len(dates) != 1:
        raise ValueError("Manual Phase 2 inference requires an official one-date template")
    date = dates[0]
    keys = pd.DataFrame({"stock_id": stocks, "date": pd.Timestamp(date)})
    data = bundle / "data" if (bundle / "data").is_dir() else bundle
    old, corrected = as_of(load_market(BASE), load_global(BASE), *source_frames(data, universe), keys, prior)
    pred = prediction_rows(old, corrected, models, (arm,), controls=False)
    chosen = pred.loc[pred.arm.eq(arm + "-B")]
    output.mkdir(parents=True)
    path = output / f"{arm}-B_{date}_exploratory.csv"
    write_submission(chosen, template, path, ids)
    pd.testing.assert_frame_equal(build_submission(chosen, template, ids), pd.read_csv(path, dtype={"id": str}))
    write_json(output / "manifest.json", {"template_sha256": digest(template), "submission_sha256": digest(path),
               "model_sha256": digest(models / arm / "manifest.json"), "date": date, "previous_stock_date": prior,
               "input_global_sha256": digest(data / "global/global_data.csv"), "source_bundle": str(data),
               "market_sha256": {file.name: digest(file) for file in sorted((data / "market").glob("*.csv"))}})
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "phase2"))
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--previous-session")
    parser.add_argument("--arm", choices=UNIVERSE, default="W3-1")
    args = parser.parse_args()
    if args.action == "phase2":
        if not all((args.output, args.template, args.update, args.previous_session)):
            parser.error("phase2 requires --output, --template, --update and --previous-session")
        manual(args.models, args.output, args.template, args.update, args.previous_session, args.arm)
    else:
        replay(args.models, args.output or PREDICTIONS)
