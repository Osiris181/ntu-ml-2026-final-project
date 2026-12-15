"""Score already-frozen EN1 predictions on the fixed evaluation keys."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, LOCAL, REPLAY_INPUTS, BASE_REPLAY, aligned, digest, frame, read_json, write_json

os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_predictions import DEFAULT_PH1, DEFAULT_PH2, TEMPLATE
from shared.data_loader import KEYS, load_market, load_metadata, validate_keys
from shared.evaluation import OPEN, CLOSE, evaluate_predictions
from shared.submission import load_submission_template
from shared.updated_features import load_updated_market

OUTPUT = LOCAL / "scores"
LATEST = ROOT / "updated_data_29_nov/data"
DISPLAYED_PHASE1 = {"L2-B": 0.000659, "E3": -0.000062}


def read_frozen(directory):
    meta = read_json(directory / "manifest.json")
    if digest(directory / "predictions.csv") != meta["prediction_sha256"]:
        raise ValueError("Predictions changed after being frozen")
    rows = frame(directory / "predictions.csv")
    if rows.empty or not rows["predicted_y"].isin([0, 1]).all():
        raise ValueError("Expected binary frozen predictions")
    for _, group in rows.groupby("arm"):
        validate_keys(group)
    return rows, meta


def score_day(prices, calls):
    calls = aligned(prices, calls[KEYS + ["predicted_y"]])
    if not calls.predicted_y.isin([0, 1]).all():
        raise ValueError("Expected complete binary calls")
    calls["predicted_y"] = calls["predicted_y"].astype(np.int64)
    r = (prices[CLOSE] - prices[OPEN]).to_numpy() / prices[OPEN].to_numpy()
    signed = 2 * calls.predicted_y.to_numpy(dtype=np.int64) - 1
    market = signed.mean() * r.mean()
    stock = ((signed - signed.mean()) * (r - r.mean())).mean()
    result = evaluate_predictions(prices, calls)
    np.testing.assert_allclose(market + stock, result["official_score"], atol=1e-14, rtol=0)
    return {**result, "market_direction": market, "stock_selection": stock,
            "up_rate": calls["predicted_y"].mean()}


def realized_phase1(ids, universe):
    _, dates = load_submission_template(TEMPLATE, ids)
    price_keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    orig = load_market(ROOT / "data")
    later = load_updated_market(ROOT / "updated_data_7_Nov/data", universe)
    if later.date.min() <= orig.date.max():
        raise ValueError("Phase 1 outcome sources overlap")
    outcomes = pd.concat([orig[KEYS + [OPEN, CLOSE]], later[KEYS + [OPEN, CLOSE]]])
    joined = price_keys.merge(outcomes, on=KEYS, how="left", validate="one_to_one")
    return require_complete_prices(joined, 4200)


def require_complete_prices(rows, n):
    validate_keys(rows)
    array = rows[[OPEN, CLOSE]].to_numpy()
    if len(rows) != n or not (np.isfinite(array) & (array > 0)).all():
        raise ValueError(f"Expected {n} unique rows with complete positive realized prices")
    return rows


def score_phase1(pred, prices, output, manifest):
    summary, daily = [], []
    for name, group in pred.groupby("arm"):
        calls = aligned(prices, group)
        rows = []
        for date, outcomes in prices.groupby("date", sort=True):
            rows.append({"arm": name, "date": date, **score_day(outcomes, calls.loc[calls.date.eq(date)])})
        daily.extend(rows)
        row = evaluate_predictions(prices, calls)
        reported = DISPLAYED_PHASE1.get(name)
        summary.append({"arm": name, **row, "predicted_up_rate": calls.predicted_y.mean(),
                        "market_direction": np.mean([a["market_direction"] for a in rows]),
                        "stock_selection": np.mean([a["stock_selection"] for a in rows]),
                        "recorded_server_rounded": reported,
                        "local_minus_displayed": row["official_score"] - reported if reported is not None else None,
                        "rounded_agreement": round(row["official_score"], 6) == reported if reported is not None else None})
    pd.DataFrame(summary).to_csv(output / "phase1_scores.csv", index=False)
    pd.DataFrame(daily).to_csv(output / "phase1_daily.csv", index=False)
    write_json(output / "phase1_evaluation_manifest.json", {
        "predictions_sha256": manifest["prediction_sha256"], "outcome_keys": len(prices),
        "outcome_sources": ["data/market", "updated_data_7_Nov/data/market"],
        "status": "local_archive_replay_server_receipts_unverified",
        "control_csvs_verified": manifest["prior_phase1_verified_hashes"]})


def original_scopes():
    frozen = pd.read_csv(BASE_REPLAY / "scores/PHASE2_REPLAY_SUMMARY.csv")
    daily = pd.read_csv(BASE_REPLAY / "scores/PHASE2_REPLAY_DAILY_SCORES.csv", dtype={"date": str})
    result = {scope: tuple(sorted(group["date"].unique())) for scope, group in daily.groupby("scope")}
    if set(result) != {"official_template_keys", "roster_diagnostic"}:
        raise ValueError("Missing verified original Phase 2 scopes")
    checks = frozen.groupby("scope")["dates"].unique().map(lambda x: tuple(x)).to_dict()
    if checks != {scope: (len(days),) for scope, days in result.items()}:
        raise ValueError("Inconsistent original coverage tables")
    return result


def summarize(daily):
    result, contrasts = [], []
    for scope, table in daily.groupby("scope"):
        pivot = table.pivot(index="date", columns="arm", values="official_score")
        if pivot.isna().any().any():
            raise ValueError("Phase 2 scores must compare complete matched days")
        for name, group in table.groupby("arm"):
            scores = group.set_index("date")["official_score"]
            result.append({"scope": scope, "arm": name, "days": len(group), "keys": int(group.n_eval.sum()),
                           "cumulative": scores.sum(), "average_daily": scores.mean(), "positive_days": int(scores.gt(0).sum()),
                           "worst_day": scores.idxmin(), "worst_score": scores.min(),
                           **{n: group[n].mean() for n in ("up_rate", "accuracy", "market_direction", "stock_selection")}})
            for ctrl in ("L2-B", "L3-B"):
                if ctrl not in pivot:
                    continue
                delta = scores - pivot[ctrl]
                contrasts.extend({"scope": scope, "arm": name, "reference": ctrl, "date": date,
                                  "paired_daily_delta": value} for date, value in delta.items())
                result[-1][f"delta_vs_{ctrl}"] = delta.sum()
    return pd.DataFrame(result), pd.DataFrame(contrasts)


def archived_l3(actual, predictions, output):
    rows = []
    for csv in sorted((ROOT / "submissions").glob("zhenci_l3_b_phase2_*.csv")):
        wide = pd.read_csv(csv, dtype={"id": str})
        day = wide.columns[1]
        prices = actual.loc[actual.date.eq(day)]
        if len(prices) != 50:
            continue
        saved = wide.rename(columns={"id": "stock_id", day: "predicted_y"}).assign(date=pd.Timestamp(day))
        model = predictions.loc[predictions["date"].eq(day) & predictions.arm.eq("L3-B")]
        if model.empty:
            continue
        model = aligned(saved, model)
        differences = int(saved.predicted_y.ne(model.predicted_y).sum())
        rows.append({"date": day, "file": csv.name, "csv_sha256": digest(csv), "verified_counted_upload": False,
                     "matching_predictions": 50 - differences, "differing_predictions": differences,
                     "saved_local_score": score_day(prices, saved)["official_score"],
                     "replay_l3_score": score_day(prices, model)["official_score"],
                     "replay_l2_score": score_day(prices, predictions.loc[
                         predictions["date"].eq(day) & predictions.arm.eq("L2-B")])["official_score"]
                     if predictions.arm.eq("L2-B").any() else None})
    pd.DataFrame(rows).to_csv(output / "phase2_saved_l3_reconciliation.csv", index=False)


def draw(daily, output):
    for scope, table in daily.groupby("scope"):
        fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
        for name, rows in table.groupby("arm"):
            dates = pd.to_datetime(rows["date"])
            ax.plot(dates, rows["cumulative"], marker="o", linewidth=2.4 if name == "EN1-L2L3" else 1.2, label=name)
        ax.axhline(0, color="#888", linewidth=.7)
        ax.set(title=scope.replace("_", " ").capitalize(), ylabel="Cumulative local official score",
               xticks=pd.to_datetime(sorted(table["date"].unique())))
        ax.tick_params(axis="x", rotation=35)
        ax.legend(ncol=2, loc="best")
        fig.savefig(output / f"phase2_{scope}.png", dpi=160)
        plt.close(fig)


def score_phase2(pred, manifest, update, universe, output):
    paths = REPLAY_INPUTS
    for name, sha in manifest["input_provenance"].items():
        if digest(paths / name) != sha:
            raise ValueError(f"Frozen Phase 2 inputs changed: {name}")
    base = original_scopes()
    keys = frame(paths / "keys.csv")
    f0 = frame(paths / "f0.csv")
    outcomes = load_updated_market(update, universe)[KEYS + [OPEN, CLOSE]]
    evaluation, coverage, actual = {}, [], []
    for day, key in keys.groupby("date"):
        ds = day.date().isoformat()
        options = key["key_basis"].unique()
        basis = options.item()
        available = outcomes.loc[outcomes.date.eq(day) & outcomes.stock_id.isin(key.stock_id)]
        full_f0 = aligned(key, f0.loc[f0.date.eq(day)])
        f0_complete = full_f0.drop(columns=KEYS).notna().all().all()
        try:
            prices = require_complete_prices(available, 50) if f0_complete else None
        except ValueError:
            prices = None
        for _, arm in pred.loc[pred.date.eq(day)].groupby("arm"):
            if arm["stock_id"].tolist() != key.stock_id.tolist():
                raise ValueError("Phase 2 prediction row order differs from its expected keys")
        eligible = prices is not None
        coverage.append({"date": ds, "key_basis": basis, "available_price_keys": len(available),
                         "eligible": eligible, "f0_complete": f0_complete, "scored_server_status": "unverified",
                         "original_exact": ds in base["official_template_keys"],
                         "original_roster": ds in base["roster_diagnostic"],
                         "reason": "" if eligible else "incomplete_realized_prices" if f0_complete else "incomplete_f0"})
        if eligible:
            evaluation[ds] = prices
            actual.append(prices)
    scopes = {scope: [day for day in days if day in evaluation] for scope, days in base.items()}
    if any(len(scopes[scope]) != len(base[scope]) for scope in base):
        raise ValueError("This outcome bundle cannot reproduce the original matched scopes")
    extras = sorted(set(evaluation) - set(scopes["roster_diagnostic"]))
    if extras:
        scopes["extended_roster_replay"] = sorted(set(scopes["roster_diagnostic"]) | set(extras))
    rows = []
    for scope, dates in scopes.items():
        for day in dates:
            for name, calls in pred.loc[pred.date.eq(day)].groupby("arm"):
                rows.append({"scope": scope, "date": day, "arm": name, **score_day(evaluation[day], calls)})
    daily = pd.DataFrame(rows).sort_values(["scope", "arm", "date"])
    daily["cumulative"] = daily.groupby(["scope", "arm"])["official_score"].cumsum()
    summary, deltas = summarize(daily)
    joined = pd.concat(actual)
    daily.to_csv(output / "phase2_daily.csv", index=False)
    summary.to_csv(output / "phase2_summary.csv", index=False)
    deltas.to_csv(output / "phase2_paired_daily_deltas.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "phase2_coverage.csv", index=False)
    joined.to_csv(output / "phase2_outcomes_only.csv", index=False)
    archived_l3(joined, pred, output)
    draw(daily, output)
    write_json(output / "phase2_evaluation_manifest.json", {
        "predictions_sha256": manifest["prediction_sha256"], "outcomes_sha256": digest(output / "phase2_outcomes_only.csv"),
        "outcome_source": str(update), "comparison_dates": scopes, "official_server_verified": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=DEFAULT_PH1)
    parser.add_argument("--phase2", type=Path, default=DEFAULT_PH2)
    parser.add_argument("--outcomes", type=Path, default=LATEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    p1, m1 = read_frozen(args.phase1)
    p2, m2 = read_frozen(args.phase2)
    ids, universe = load_metadata(ROOT / "data")
    args.output.mkdir(parents=True, exist_ok=False)
    score_phase1(p1, realized_phase1(ids, universe), args.output, m1)
    score_phase2(p2, m2, args.outcomes, universe, args.output)
    print(f"Scored frozen predictions in {args.output}")
