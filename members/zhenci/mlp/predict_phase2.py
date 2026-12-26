"""Export the fixed disclosure-count MLP and E3 on a December Phase 2 roster."""

import argparse
from datetime import date, timedelta
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MOPS = ROOT / "members/zhenci/external_information/midnight/n1_mops"
LOCAL = MOPS / "local/phase2_december/mops"
sys.path[:0] = [str(ROOT), str(MOPS)]
from corpus import Acquisition, Query, load_universes, read_json


def date_ranges(target):
    first = date(2026, 12, 21)
    if target <= first or target.month != 12 or target.year != 2026:
        raise ValueError("This replay uses the established December disclosure archive")
    return [(date(2026, 12, 1), date(2026, 12, 20)),
            *((first + timedelta(days=i), first + timedelta(days=i)) for i in range((target - first).days))]


def acquire(target):
    _, ids = load_universes()
    source = Acquisition(LOCAL)
    for index, stock in enumerate(ids, 1):
        for start, end in date_ranges(target):
            query = Query(stock, start, end)
            result = source.request(query, fetch=True)
            if result["status"] not in {"returned", "source_no_match"}:
                raise RuntimeError(f"MOPS acquisition failed: {query.key} {result['status']} {result.get('error', '')}")
        if index % 10 == 0:
            print(f"Verified required disclosure ranges for {index}/50 issuers", flush=True)


def predict(target_date, bundle, previous_session, template=None):
    import joblib
    import numpy as np
    import pandas as pd
    from build_mops import build_windows, days, resolve_events
    from members.zhenci.mlp.experiment import BASE, TARGET_SCALE, digest, write_json
    from members.zhenci.mlp.sentiment_experiment import COUNTS, join_external
    from members.zhenci.xgboost.e3.export_phase2 import EXPECTED_ARTIFACT_SHA256, EXPECTED_RULE_SHA256
    from members.zhenci.xgboost.e3.predict_e3_market_regime import DEFAULT_ARTIFACT, DEFAULT_SUMMARY, export_predictions
    from shared.data_loader import KEYS, load_global, load_market, load_metadata
    from shared.evaluation import OPEN, CLOSE
    from shared.features import DATASET_COLUMNS, build_f0_dataset
    from shared.submission import load_submission_template
    from shared.updated_features import combine_feature_history, load_updated_market

    day = target_date.isoformat()
    target = pd.Timestamp(target_date)
    ids, universe = load_metadata(BASE)
    roster_path = template or ROOT / "sample_submission-2026-12-16.csv"
    ordered, dates = load_submission_template(roster_path, ids)
    if template is not None and dates != [day]:
        raise ValueError("Template must be the actual target-date template")
    suffix = "" if template is not None else "_roster_pending"
    keys = pd.DataFrame({"stock_id": ordered, "date": target})
    source = Acquisition(LOCAL)
    assert read_json(MOPS / "local/features_v1/build_manifest.json")["explicit_empty_query_check"]["calibrated"]
    coverage, events, provenance = {}, [], []
    for stock in ordered:
        for start, end in date_ranges(target_date):
            query = Query(stock, start, end)
            result = source.request(query)
            if not result or result["status"] not in {"returned", "source_no_match"}:
                raise ValueError(f"Missing required issuer-period receipt: {query.key}")
            for source_day in days(start, end):
                coverage[stock, source_day] = True
            events.extend(result["events"])
            provenance.append({"stock_id": stock, "start": start, "end": end, "status": result["status"],
                               "receipt_utc": result.get("receipt_utc"), "response_sha256": result.get("response_sha256")})
    resolved, unresolved, _, _ = resolve_events(events)
    external, _, _ = build_windows(keys, coverage, resolved, unresolved)
    if not external[list(COUNTS)].notna().all().all() or external[[c for c in COUNTS if "missing" in c]].any().any():
        raise ValueError("Incomplete disclosure windows")

    update, globals_ = load_updated_market(bundle, universe), load_global(bundle)
    for frame, key_columns in ((update, KEYS), (globals_, ["date"])):
        later = frame.loc[frame.date.ge(target)].drop(columns=key_columns)
        if not later.empty and not later.eq(-1).all().all():
            raise ValueError("Target-date or later rows must be explicit empty placeholders")
    update = update.loc[update.date.lt(target)]
    globals_ = globals_.loc[globals_.date.lt(target)]
    prior_date = pd.Timestamp(previous_session)
    if prior_date >= target or update.date.max() != prior_date:
        raise ValueError("Unexpected completed stock-session cutoff")
    latest = update.loc[update.stock_id.isin(ids)].groupby("stock_id").date.max()
    assert len(latest) == 50 and latest.eq(prior_date).all()
    assert update.loc[update.date.eq(prior_date) & update.stock_id.isin(ids), [OPEN, CLOSE]].gt(0).all().all()
    market, index = combine_feature_history(load_market(BASE), update, load_global(BASE), globals_)
    asof = build_f0_dataset(pd.concat([market, keys], ignore_index=True), index)
    raw = keys.merge(asof, on=KEYS, validate="one_to_one")
    valid = join_external(raw, external)

    frozen = HERE / "local/sentiment_v1/frozen"
    meta = read_json(frozen / "manifest.json")
    arm = "MLP-counts"
    assert meta["training_cutoff"] == "2025-12-31" and meta["target_scale"] == TARGET_SCALE
    for filename, expected in meta["model_hashes"][arm].items():
        assert digest(frozen / filename) == expected
    model = joblib.load(frozen / f"{arm}.joblib")
    pre = joblib.load(frozen / f"{arm}_preprocessor.joblib")
    assert pre.extra == COUNTS
    returns = model.predict(pre.transform(valid).to_numpy()) / TARGET_SCALE
    assert len(returns) == 50 and np.isfinite(returns).all()
    calls = (returns > 0).astype(int)
    counts = pd.DataFrame({"id": ordered, day: calls})

    # The same genuinely pre-date F0 rows feed the existing verified E3 exporter.
    assert digest(DEFAULT_ARTIFACT / "manifest.json") == EXPECTED_ARTIFACT_SHA256
    assert digest(DEFAULT_SUMMARY) == EXPECTED_RULE_SHA256
    with tempfile.TemporaryDirectory(prefix="daily_phase2_") as temporary:
        temp = Path(temporary)
        proxy = template or temp / "roster_proxy.csv"
        if template is None:
            pd.DataFrame({"id": ordered, day: 0}).to_csv(proxy, index=False)
        raw.loc[:, list(DATASET_COLUMNS)].to_csv(temp / "f0.csv", index=False)
        e3_file = export_predictions(DEFAULT_ARTIFACT, DEFAULT_SUMMARY, temp / "f0.csv", proxy, temp / "e3.csv", BASE)
        e3 = pd.read_csv(e3_file, dtype={"id": str})
    candidates = {f"zhenci_mlp_counts_phase2_{day}{suffix}.csv": counts, f"zhenci_e3_taiex_phase2_{day}{suffix}.csv": e3}
    outputs = {}
    for filename, frame in candidates.items():
        assert frame.columns.tolist() == ["id", day] and frame.id.tolist() == ordered and frame[day].isin([0, 1]).all()
        path = ROOT / "submissions" / filename
        content = frame.to_csv(index=False, lineterminator="\n").encode()
        if path.exists():
            assert path.read_bytes() == content
        else:
            with path.open("xb") as file:
                file.write(content)
        pd.testing.assert_frame_equal(frame, pd.read_csv(path, dtype={"id": str}))
        outputs[filename] = {"sha256": digest(path), "up": int(frame[day].sum()), "down": int((frame[day] == 0).sum())}
        print(filename, outputs[filename], flush=True)

    folder = ROOT / "results" / f"phase2_{day}" / "mlp_counts"
    folder.mkdir(parents=True, exist_ok=True)
    external.to_csv(folder / "counts.csv", index=False)
    pd.DataFrame(provenance).to_csv(folder / "disclosure_provenance.csv", index=False)
    keys.assign(predicted_return=returns, predicted_y=calls).to_csv(folder / "predictions.csv", index=False)
    write_json(folder / "manifest.json", {"date": day,
        "status": "official_template_verified" if template is not None else "roster_predictions_pending_official_template",
        "primary_model": arm, "comparison_model": "E3", "model_manifest_sha256": digest(frozen / "manifest.json"),
        "E3_model_manifest_sha256": EXPECTED_ARTIFACT_SHA256, "E3_rule_sha256": EXPECTED_RULE_SHA256,
        "previous_stock_session": previous_session, "disclosure_cutoff": "exclusive midnight Taipei", "roster_sha256": digest(roster_path),
        "input_bundle": str(bundle.resolve().relative_to(ROOT)), "input_sha256": {p.relative_to(bundle).as_posix(): digest(p)
           for p in [*sorted((bundle / "market").glob("*.csv")), bundle / "global/global_data.csv"]},
        "outputs": outputs, "disagreement_vs_E3": int(counts[day].ne(e3[day]).sum())})
    print(f"Models disagree on {counts[day].ne(e3[day]).sum()} stocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "predict"))
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--update-dir", type=Path)
    parser.add_argument("--previous-session")
    parser.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.action == "acquire":
        acquire(args.date)
    elif args.update_dir and args.previous_session:
        predict(args.date, args.update_dir, args.previous_session, args.template)
    else:
        parser.error("predict requires --update-dir and --previous-session")
