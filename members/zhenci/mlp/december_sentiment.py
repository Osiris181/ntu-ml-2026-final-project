"""Extend the frozen MLP disclosure replay using dated public MOPS queries."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MIDNIGHT = ROOT / "members/zhenci/external_information/midnight"
MOPS = MIDNIGHT / "n1_mops"
LOCAL = MOPS / "local/phase2_december"
NOVEMBER = MOPS / "local/phase2_replay/mops"
sys.path[:0] = [str(ROOT), str(MOPS)]
from corpus import Acquisition, Query, load_universes, read_json


def queries(ids):
    return [Query(stock, start, end) for stock in ids for start, end in (
        (date(2026, 11, 30), date(2026, 11, 30)),
        (date(2026, 12, 1), date(2026, 12, 20)))]


def acquire(max_new):
    """Fetch only the 50 target issuers and dates needed by December 21."""
    _, ids = load_universes()
    source = Acquisition(LOCAL / "mops")
    planned = queries(ids)
    completed, fetched = 0, 0
    for query in planned:
        result = source.request(query)
        if result is None:
            if max_new is not None and fetched >= max_new:
                break
            result = source.request(query, fetch=True)
            fetched += 1
        if result["status"] not in {"returned", "source_no_match"}:
            raise RuntimeError(f"MOPS acquisition stopped: {query.key} {result['status']} HTTP {result.get('http_status')} {result.get('error', '')}")
        completed += 1
        if completed % 10 == 0 or completed == len(planned):
            print(f"Verified {completed}/{len(planned)} public disclosure queries", flush=True)
    print(f"Completed {completed}/{len(planned)} date ranges; {fetched} new requests", flush=True)


def score(output):
    import joblib
    import numpy as np
    import pandas as pd

    from build_mops import append_sentiment, build_windows, days, resolve_events
    from members.zhenci.mlp.sentiment_experiment import ARMS, REPLAY_INPUTS, join_external
    from members.zhenci.mlp.experiment import BASE, TARGET_SCALE, digest, write_json
    from shared.data_loader import KEYS, load_global, load_market, load_metadata
    from shared.evaluation import CLOSE, OPEN, evaluate_predictions
    from shared.features import build_f0_dataset
    from shared.updated_features import combine_feature_history, load_updated_market

    if output.exists():
        raise FileExistsError(output)
    _, issuer_ids = load_universes()
    source = Acquisition(LOCAL / "mops")
    prior = Acquisition(NOVEMBER)
    calibrated = read_json(MOPS / "local/features_v1/build_manifest.json")["explicit_empty_query_check"]["calibrated"]
    if not calibrated:
        raise ValueError("Existing no-match semantics have not been calibrated")
    coverage, events, provenance = {}, [], []
    # Reuse the final four days of the previously checked November archive.
    old = [Query(stock, date(2026, 11, 11), date(2026, 11, 29)) for stock in issuer_ids]
    for bank, planned in ((prior, old), (source, queries(issuer_ids))):
        for query in planned:
            result = bank.request(query)
            if result is None or result["status"] not in {"returned", "source_no_match"}:
                raise ValueError(f"Incomplete December input coverage: {query.key}")
            for day in days(query.start, query.end):
                coverage[query.stock_id, day] = True
            events.extend(result["events"])
            provenance.append({"stock_id": query.stock_id, "start": query.start, "end": query.end,
                               "status": result["status"], "rows": result.get("rows"),
                               "response_sha256": result.get("response_sha256"), "receipt_utc": result.get("receipt_utc")})

    audit = ROOT / "results/phase2_2026-12-21"
    audit_manifest = read_json(audit / "manifest.json")
    source_predictions = audit / "predictions.csv"
    assert digest(source_predictions) == audit_manifest["output_sha256"]["predictions.csv"]
    base_calls = pd.read_csv(source_predictions, dtype={"stock_id": str}, parse_dates=["date"], usecols=KEYS + ["arm", "predicted_y"])
    keys = base_calls.loc[base_calls.arm.eq("E3") & base_calls.date.ge("2026-12-01"), KEYS].reset_index(drop=True)
    assert len(keys) == 750 and keys.groupby("date").size().eq(50).all()
    assert keys.date.max() == pd.Timestamp("2026-12-21") and set(keys.stock_id) == set(issuer_ids)
    resolved, unresolved, _, _ = resolve_events(events)
    frequency, occupied, titles = build_windows(keys, coverage, resolved, unresolved)

    sys.path.insert(0, str(MIDNIGHT / "n2_mops"))
    from sentiment import Classifier
    classifier = Classifier()
    sentiment_manifest = read_json(MOPS / "local/features_v1/sentiment_manifest.json")
    if classifier.signature != sentiment_manifest["signature"]:
        raise ValueError("Pinned sentiment configuration differs from the historical feature matrix")
    outcomes = classifier.infer(list(titles.values()), MOPS / "local/sentiment_cache")
    features, status = append_sentiment(frequency, occupied, outcomes)
    print(f"Prepared {len(features)} December stock-date keys, {len(titles)} distinct eligible titles", flush=True)

    _, universe = load_metadata(BASE)
    bundle = ROOT / "updated_data_21_Dec/data"
    for file, checksum in audit_manifest["input_sha256"].items():
        assert digest(bundle / file) == checksum
    update = load_updated_market(bundle, universe)
    globals_ = load_global(bundle)
    market, index = combine_feature_history(load_market(BASE), update, load_global(BASE), globals_)
    full = build_f0_dataset(market, index)
    raw = keys.merge(full, on=KEYS, validate="one_to_one")
    assert len(raw) == len(keys)
    # Confirm that the bulk lagged frame agrees with strictly pre-date builds.
    for session in (keys.date.min(), keys.date.max()):
        day_keys = keys.loc[keys.date.eq(session)]
        asof = build_f0_dataset(pd.concat([market.loc[market.date.lt(session)], day_keys], ignore_index=True), index.loc[index.date.lt(session)])
        expected = day_keys.merge(asof, on=KEYS, validate="one_to_one")
        actual = day_keys.merge(raw, on=KEYS, validate="one_to_one")
        pd.testing.assert_frame_equal(actual, expected, atol=1e-12, rtol=1e-12)
    valid = join_external(raw, features)
    quotes = keys.merge(update[KEYS + [OPEN, CLOSE]], on=KEYS, validate="one_to_one")
    assert len(quotes) == len(keys)
    frozen = HERE / "local/sentiment_v1/frozen"
    model_state = read_json(frozen / "manifest.json")
    assert model_state["training_cutoff"] == "2025-12-31" and model_state["seed"] == 42
    new = []
    for arm, extras in ARMS.items():
        for name, expected in model_state["model_hashes"][arm].items():
            assert digest(frozen / name) == expected
        pre = joblib.load(frozen / f"{arm}_preprocessor.joblib")
        estimator = joblib.load(frozen / f"{arm}.joblib")
        assert pre.extra == extras
        predictions = estimator.predict(pre.transform(valid).to_numpy()) / TARGET_SCALE
        new.append(keys.assign(arm=arm, predicted_return=predictions, predicted_y=(predictions > 0).astype(int)))
    predictions = pd.concat(new, ignore_index=True)
    technical = HERE / "local/ga_v1/phase2_predictions.csv"
    technical_meta = read_json(technical.parent / "manifest.json")
    assert digest(technical) == technical_meta["outputs_sha256"][technical.name]
    october = pd.read_csv(technical, dtype={"stock_id": str}, parse_dates=["date"]).loc[lambda x: x.arm.eq("MLP-baseline")].assign(arm="MLP-baseline-October")
    controls = pd.concat([base_calls, october[KEYS + ["arm", "predicted_y"]]], ignore_index=True)
    controls = controls.loc[controls.date.isin(keys.date.unique())]
    panel = pd.concat([predictions, controls], ignore_index=True)
    daily = []
    for (arm, session), rows in panel.groupby(["arm", "date"]):
        assert len(rows) == 50
        metrics = evaluate_predictions(quotes.loc[quotes.date.eq(session)], rows[KEYS + ["predicted_y"]])
        daily.append({"arm": arm, "date": session, **metrics, "predicted_up_rate": rows.predicted_y.mean()})
    daily = pd.DataFrame(daily)
    assert daily.groupby("arm").size().eq(15).all()
    previous = pd.read_csv(audit / "daily_scores.csv", parse_dates=["date"]).query('scope == "all_sessions" and date >= "2026-12-01"')
    check = previous.merge(daily, on=["date", "arm"], validate="one_to_one")
    assert len(check) == len(previous)
    np.testing.assert_allclose(check.official_score_x, check.official_score_y, atol=1e-12, rtol=0)
    summary = daily.groupby("arm").agg(mean_score=("official_score", "mean"), accuracy=("accuracy", "mean"),
        daily_std=("official_score", "std"), predicted_up_rate=("predicted_up_rate", "mean")).sort_values("mean_score", ascending=False)
    # Match November and December results for the three fixed year-end MLPs without refitting.
    old_daily = pd.read_csv(HERE / "local/sentiment_v1/november_daily.csv", parse_dates=["date"])
    extended = pd.concat([old_daily, daily], ignore_index=True)
    full_summary = extended.loc[extended.arm.isin(list(ARMS) + ["E3", "W4-4-B", "MLP-baseline-October", "Always down"])].groupby("arm").agg(
        sessions=("date", "size"), mean_score=("official_score", "mean"), accuracy=("accuracy", "mean"), daily_std=("official_score", "std")).sort_values("mean_score", ascending=False)
    assert full_summary.sessions.eq(26).all()
    table = daily.pivot(index="date", columns="arm", values="official_score")
    rng = np.random.default_rng(42)
    n = len(table)
    starts = rng.integers(n-2, size=(10000, (n+2)//3))
    draws = (starts[..., None] + np.arange(3)).reshape(len(starts), -1)[:, :n]
    paired = []
    for arm, reference in (("MLP-counts", "MLP-baseline"), ("MLP-sentiment", "MLP-baseline"), ("MLP-sentiment", "MLP-counts"), ("MLP-sentiment", "MLP-baseline-October")):
        delta = table[arm].sub(table[reference]).to_numpy()
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        paired.append({"arm": arm, "reference": reference, "mean_delta": delta.mean(),
                       "lower_95": low, "upper_95": high, "winning_days": int((delta > 0).sum())})
    output.mkdir(parents=True, exist_ok=False)
    files = {"mops_features.csv": features, "query_provenance.csv": pd.DataFrame(provenance), "sentiment_window_status.csv": pd.DataFrame(status),
             "predictions.csv": predictions, "daily.csv": daily, "summary.csv": summary.reset_index(),
             "extended_summary.csv": full_summary.reset_index(), "paired.csv": pd.DataFrame(paired),
             "coverage.csv": features.groupby("date").agg(keys=("stock_id", "size"), complete_count_5d=("mops_count_5d", "count"),
                    sentiment_available_5d=("mops_sentiment_available_5d", "sum")).reset_index()}
    for name, frame in files.items():
        frame.to_csv(output / name, index=False)
    write_json(output / "manifest.json", {"dates": [d.strftime("%Y-%m-%d") for d in sorted(pd.DatetimeIndex(keys.date.unique()))],
        "coverage": "historical statement-time and version proxy, midnight Taipei cutoff", "sentiment_signature": classifier.signature,
        "model_manifest_sha256": digest(frozen / "manifest.json"), "replay_source_sha256": digest(audit / "manifest.json"),
        "output_sha256": {name: digest(output / name) for name in files}})
    print("December scores:\n", summary.to_string(), flush=True)
    print("All 26 Phase 2 sessions:\n", full_summary.to_string(), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "score"))
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--output", type=Path, default=HERE / "local/sentiment_v1/december_replay")
    args = parser.parse_args()
    if args.action == "acquire":
        acquire(args.max_new)
    else:
        score(args.output)
