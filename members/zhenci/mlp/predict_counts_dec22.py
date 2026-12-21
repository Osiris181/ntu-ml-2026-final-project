"""Prepare roster-based December 22 predictions from the frozen MLP-counts model."""

import argparse
from datetime import date
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MOPS = ROOT / "members/zhenci/external_information/midnight/n1_mops"
LOCAL = MOPS / "local/phase2_december/mops"
sys.path[:0] = [str(ROOT), str(MOPS)]
from corpus import Acquisition, Query, load_universes, read_json


def acquire():
    _, ids = load_universes()
    source = Acquisition(LOCAL)
    for index, stock in enumerate(ids, 1):
        query = Query(stock, date(2026, 12, 21), date(2026, 12, 21))
        result = source.request(query, fetch=True)
        if result["status"] not in {"returned", "source_no_match"}:
            raise RuntimeError(f"December 21 MOPS query failed: {query.key} {result['status']} {result.get('error', '')}")
        if index % 10 == 0:
            print(f"Verified {index}/50 December 21 issuer queries", flush=True)


def predict():
    import joblib
    import numpy as np
    import pandas as pd
    from build_mops import build_windows, days, resolve_events
    from members.zhenci.mlp.experiment import BASE, TARGET_SCALE, digest, write_json
    from members.zhenci.mlp.sentiment_experiment import COUNTS, join_external
    from shared.data_loader import KEYS, load_global, load_market, load_metadata
    from shared.features import build_f0_dataset
    from shared.submission import load_submission_template
    from shared.updated_features import combine_feature_history, load_updated_market

    day = "2026-12-22"
    target = pd.Timestamp(day)
    ids, universe = load_metadata(BASE)
    roster_path = ROOT / "sample_submission-2026-12-16.csv"
    ordered, _ = load_submission_template(roster_path, ids)
    keys = pd.DataFrame({"stock_id": ordered, "date": target})
    source = Acquisition(LOCAL)
    coverage, events, provenance = {}, [], []
    for stock in ordered:
        for start, end in ((date(2026, 12, 1), date(2026, 12, 20)), (date(2026, 12, 21), date(2026, 12, 21))):
            query = Query(stock, start, end)
            result = source.request(query)
            if not result or result["status"] not in {"returned", "source_no_match"}:
                raise ValueError(f"Missing required issuer-period receipt: {query.key}")
            for source_date in days(start, end):
                coverage[stock, source_date] = True
            events.extend(result["events"])
            provenance.append({"stock_id": stock, "start": start, "end": end, "status": result["status"],
                               "receipt_utc": result.get("receipt_utc"), "response_sha256": result.get("response_sha256")})
    assert read_json(MOPS / "local/features_v1/build_manifest.json")["explicit_empty_query_check"]["calibrated"]
    resolved, unresolved, _, _ = resolve_events(events)
    external, _, _ = build_windows(keys, coverage, resolved, unresolved)
    if not external[list(COUNTS)].notna().all().all() or external[[c for c in COUNTS if "missing" in c]].any().any():
        raise ValueError("Not all December 22 disclosure count windows are complete")

    bundle = ROOT / "updated_data_21_Dec/data"
    update = load_updated_market(bundle, universe)
    globals_ = load_global(bundle)
    if update.date.max() != pd.Timestamp("2026-12-21") or globals_.date.max() >= target:
        raise ValueError("Unexpected source cutoff")
    latest = update.loc[update.stock_id.isin(ids)].groupby("stock_id").date.max()
    assert len(latest) == 50 and latest.eq(pd.Timestamp("2026-12-21")).all()
    market, index = combine_feature_history(load_market(BASE), update, load_global(BASE), globals_)
    asof = build_f0_dataset(pd.concat([market.loc[market.date.lt(target)], keys], ignore_index=True), index.loc[index.date.lt(target)])
    raw = keys.merge(asof, on=KEYS, validate="one_to_one")
    valid = join_external(raw, external)

    frozen = HERE / "local/sentiment_v1/frozen"
    meta = read_json(frozen / "manifest.json")
    arm = "MLP-counts"
    assert meta["training_cutoff"] == "2025-12-31" and meta["target_scale"] == TARGET_SCALE
    for name, expected in meta["model_hashes"][arm].items():
        assert digest(frozen / name) == expected
    model = joblib.load(frozen / f"{arm}.joblib")
    pre = joblib.load(frozen / f"{arm}_preprocessor.joblib")
    assert pre.extra == COUNTS
    predicted = model.predict(pre.transform(valid).to_numpy()) / TARGET_SCALE
    assert len(predicted) == 50 and np.isfinite(predicted).all()
    calls = (predicted > 0).astype(int)
    csv = pd.DataFrame({"id": ordered, day: calls})
    output = ROOT / "submissions" / f"zhenci_mlp_counts_phase2_{day}_roster_pending.csv"
    content = csv.to_csv(index=False, lineterminator="\n").encode()
    if output.exists():
        assert output.read_bytes() == content
    else:
        with output.open("xb") as file:
            file.write(content)
    pd.testing.assert_frame_equal(csv, pd.read_csv(output, dtype={"id": str}))
    folder = ROOT / "results/phase2_2026-12-22/mlp_counts"
    folder.mkdir(parents=True, exist_ok=True)
    external.to_csv(folder / "counts.csv", index=False)
    pd.DataFrame(provenance).to_csv(folder / "disclosure_provenance.csv", index=False)
    keys.assign(predicted_return=predicted, predicted_y=calls).to_csv(folder / "predictions.csv", index=False)
    e3_path = ROOT / "submissions/zhenci_e3_taiex_phase2_2026-12-22_roster_pending.csv"
    e3 = pd.read_csv(e3_path, dtype={"id": str})
    assert e3.id.tolist() == ordered
    write_json(folder / "manifest.json", {"date": day, "status": "roster_predictions_pending_official_template",
        "model": arm, "training_cutoff": meta["training_cutoff"], "model_manifest_sha256": digest(frozen / "manifest.json"),
        "disclosure_cutoff": "exclusive midnight Taipei", "previous_stock_session": "2026-12-21",
        "roster_source": roster_path.relative_to(ROOT).as_posix(), "roster_sha256": digest(roster_path),
        "input_bundle": bundle.relative_to(ROOT).as_posix(),
        "input_sha256": {p.relative_to(bundle).as_posix(): digest(p) for p in [*sorted((bundle / "market").glob("*.csv")), bundle / "global/global_data.csv"]},
        "output_sha256": digest(output), "predictions": len(calls), "up": int(calls.sum()),
        "disagreement_vs_E3": int(np.sum(calls != e3[day].to_numpy()))})
    print(f"{output.name}: 50 rows, {calls.sum()} up, {50-calls.sum()} down; differs from E3 on {np.sum(calls != e3[day].to_numpy())} stocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "predict"))
    args = parser.parse_args()
    acquire() if args.action == "acquire" else predict()
