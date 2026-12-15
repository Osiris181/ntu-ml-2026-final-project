"""Score frozen Phase 1 and Phase 2 replays from outcome-only source files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import ARMS, HERE, MATCHES, ROOT, digest, read_json, write_json
from experiment import outcome_prices, phase1_inputs, phase_metrics
from generate_predictions import PHASE1, PHASE2, table
from prepare_inputs import DEFAULT_INPUTS, UPDATE
from shared.data_loader import KEYS, load_metadata, validate_keys
from shared.evaluation import OPEN, CLOSE, evaluate_predictions
from shared.updated_features import load_updated_market

DEFAULT_SCORE = HERE / "local" / "scores"
CANDIDATES = tuple(f"{name}-B" for name in ARMS)
PAIRS = [(name, "L2-B") for name in CANDIDATES if name != "L2-B"] + [
    (f"{arm}-B", f"{control}-B") for arm, comparisons in MATCHES.items() for control in comparisons if control != "L2"]


def verified_predictions(folder):
    manifest = read_json(folder / "manifest.json")
    path = folder / "predictions.csv"
    if digest(path) != manifest["prediction_sha256"] or manifest["status"] != "frozen_exploratory_predictions":
        raise ValueError("Prediction file must match its frozen manifest before scoring")
    frame = table(path)
    if set(frame["arm"]) != set(CANDIDATES) or not frame["predicted_y"].isin([0, 1]).all():
        raise ValueError("Invalid prediction arms or nonbinary calls")
    for _, rows in frame.groupby("arm"):
        validate_keys(rows)
    return frame, manifest


def phase1_scores(folder, output):
    frame, manifest = verified_predictions(folder)
    _, universe, stocks, days = phase1_inputs()
    actual = outcome_prices(stocks, days, universe)
    if actual is None:
        raise ValueError("Complete local Phase 1 price outcomes are unavailable")
    scores = [phase_metrics(actual, group, name)[0] for name, group in frame.groupby("arm")]
    results = pd.DataFrame(scores)
    ref = float(results.set_index("arm").at["L2-B", "official_score"])
    results["delta_vs_l2_b"] = results["official_score"] - ref
    results.to_csv(output / "PHASE1_LOCAL_SCORES.csv", index=False)
    write_json(output / "PHASE1_EVALUATION_MANIFEST.json", {
        "basis": "local_adjusted_prices_only", "prices": ["data/market", "updated_data_7_Nov/data/market"],
        "predictions_sha256": manifest["prediction_sha256"], "rows": len(actual),
        "l2_local_score": ref, "reported_l2_server_score": 0.000659, "server_receipt_verified": False,
        "l2_rounded_agreement": round(ref, 6) == 0.000659})
    return results


def complete_prices(prices, day, keys):
    values = keys[KEYS].merge(prices[[*KEYS, OPEN, CLOSE]], on=KEYS, how="left", validate="one_to_one")
    if len(values) != 50 or not values["date"].eq(day).all():
        raise ValueError("Session needs exactly 50 date/stock keys")
    array = values[[OPEN, CLOSE]].to_numpy()
    return values if np.isfinite(array).all() and (array > 0).all() else None


def daily_score(actual, predictions):
    predictions = predictions.copy()
    predictions["predicted_y"] = predictions["predicted_y"].astype(int)
    score = evaluate_predictions(actual, predictions)
    joined = actual.merge(predictions, on=KEYS, validate="one_to_one")
    r = (joined[CLOSE] - joined[OPEN]) / joined[OPEN]
    signed = 2 * joined["predicted_y"] - 1
    market = signed.mean() * r.mean()
    selection = ((signed - signed.mean()) * (r - r.mean())).mean()
    np.testing.assert_allclose(market + selection, score["official_score"], atol=1e-14, rtol=0)
    return {**score, "market_direction": market, "stock_selection": selection, "predicted_up_rate": joined.predicted_y.mean()}


def eligible_scopes(status):
    if not status["local_outcome_available"] or not status["all_arms_coverage"]:
        return ()
    return ("roster_diagnostic", "official_template_keys") if status["key_basis"] == "official_template" else ("roster_diagnostic",)


def summarize(daily):
    summaries, pairs = [], []
    for scope, group in daily.groupby("scope"):
        pivot = group.pivot(index="date", columns="arm", values="official_score")
        if set(pivot) != set(CANDIDATES) or pivot.isna().any().any():
            raise ValueError("Cumulative comparison needs common complete dates")
        for name, rows in group.groupby("arm"):
            scores = rows.set_index("date")["official_score"]
            reference = scores - pivot["L2-B"]
            summaries.append({"scope": scope, "arm": name, "dates": len(scores), "keys": int(rows["n_eval"].sum()),
                              "cumulative": scores.sum(), "average_daily": scores.mean(), "delta_vs_l2_b": reference.sum(),
                              "winning_days": int(reference.gt(0).sum()), "losing_days": int(reference.lt(0).sum()),
                              "worst_day": scores.idxmin(), "worst_score": scores.min(),
                              "leave_one_out_delta_min": (reference.sum() - reference).min() if len(scores) > 1 else np.nan,
                              "leave_one_out_delta_max": (reference.sum() - reference).max() if len(scores) > 1 else np.nan,
                              **{col: rows[col].mean() for col in
                              ("accuracy", "predicted_up_rate", "market_direction", "stock_selection")}})
        for arm, control in PAIRS:
            values = pivot[arm] - pivot[control]
            pairs.append({"scope": scope, "arm": arm, "control": control, "dates": len(values),
                          "cumulative_delta": values.sum(), "average_daily_delta": values.mean()})
    return pd.DataFrame(summaries), pd.DataFrame(pairs)


def reconcile_local_files(outcomes, available):
    files = [*sorted((ROOT / "submissions").glob("zhenci_l3_b_phase2_*.csv")),
             ROOT / "submissions/zhenci_e3_taiex_2026-11-18.csv"]
    rows = []
    for path in files:
        if not path.is_file():
            continue
        saved = pd.read_csv(path, dtype={"id": str})
        if len(saved.columns) != 2 or saved.columns[0] != "id":
            raise ValueError(f"Unexpected saved candidate format: {path}")
        day = saved.columns[1]
        if day not in available:
            continue
        calls = saved.rename(columns={"id": "stock_id", day: "predicted_y"}).assign(date=pd.Timestamp(day))
        actual = outcomes.loc[outcomes["date"].eq(day)]
        rows.append({"date": day, "saved_file": path.name, "sha256": digest(path),
                     "upload_and_counted_status": "unverified", **daily_score(actual, calls)})
    return pd.DataFrame(rows)


def phase2_scores(folder, inputs, update, output):
    predictions, manifest = verified_predictions(folder)
    for name, sha in manifest["input_hashes"].items():
        if digest(inputs / name) != sha:
            raise ValueError(f"Replay input changed after predictions were frozen: {name}")
    keys = table(inputs / "keys.csv")
    sessions = pd.read_csv(inputs / "session_coverage.csv")
    _, universe = load_metadata(ROOT / "data")
    prices = load_updated_market(update, universe)
    daily, outcome, statuses = [], [], []
    for session in sessions.to_dict("records"):
        day = pd.Timestamp(session["date"])
        expected = keys.loc[keys["date"].eq(day)]
        actual = complete_prices(prices, day, expected)
        if actual is not None:
            outcome.append(actual)
        complete = bool(session["tx_available"] and all(session[f"mops_count_{n}d_observed"] > 0 for n in (1, 3, 5)))
        status = {**session, "local_outcome_available": actual is not None,
                  "locally_completed": actual is not None,
                  "official_score_status": "unverified_no_receipt", "all_arms_coverage": complete,
                  "excluded_reason": "missing_local_adjusted_prices" if actual is None else
                  "material_external_block_missing" if not complete else
                  "official_daily_template_unavailable" if session["key_basis"] != "official_template" else ""}
        statuses.append(status)
        for scope in eligible_scopes(status):
            for name, group in predictions.loc[predictions["date"].eq(day)].groupby("arm"):
                if not group["stock_id"].tolist() == expected["stock_id"].tolist():
                    raise ValueError("Frozen prediction key order changed")
                daily.append(dict(scope=scope, arm=name, date=session["date"], **daily_score(actual, group)))
    pd.DataFrame(statuses).to_csv(output / "PHASE2_REPLAY_COVERAGE.csv", index=False)
    predictions.to_csv(output / "PHASE2_REPLAY_PREDICTIONS.csv", index=False)
    outcomes = pd.concat(outcome, ignore_index=True)
    outcomes.to_csv(output / "PHASE2_SCORING_OUTCOMES.csv", index=False)
    if not daily:
        raise ValueError("No common complete dates available for Phase 2 scoring")
    metrics = pd.DataFrame(daily).sort_values(["scope", "arm", "date"])
    metrics["cumulative"] = metrics.groupby(["scope", "arm"])["official_score"].cumsum()
    metrics.to_csv(output / "PHASE2_REPLAY_DAILY_SCORES.csv", index=False)
    aggregate, differences = summarize(metrics)
    aggregate.to_csv(output / "PHASE2_REPLAY_SUMMARY.csv", index=False)
    differences.to_csv(output / "PHASE2_REPLAY_PAIRED.csv", index=False)
    reconcile_local_files(outcomes, set(metrics.loc[metrics.scope.eq("official_template_keys"), "date"])).to_csv(
        output / "PHASE2_ACTUAL_SUBMISSION_RECONCILIATION.csv", index=False)
    write_json(output / "PHASE2_SCORING_MANIFEST.json", {
        "prediction_sha256": manifest["prediction_sha256"], "replay_inputs_sha256": digest(inputs / "manifest.json"),
        "outcome_source": str(update), "outcome_keys": len(outcomes),
        "outcome_sha256": digest(output / "PHASE2_SCORING_OUTCOMES.csv"), "official_server_verified": False})
    return aggregate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=PHASE1)
    parser.add_argument("--phase2", type=Path, default=PHASE2)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--outcomes", type=Path, default=UPDATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SCORE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    print(phase1_scores(args.phase1, args.output)[["arm", "official_score"]].to_string(index=False))
    print(phase2_scores(args.phase2, args.inputs, args.outcomes, args.output)[
        ["scope", "arm", "dates", "cumulative", "average_daily"]].to_string(index=False))
