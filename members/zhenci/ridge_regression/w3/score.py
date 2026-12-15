"""Score frozen predictions on matched keys and replay historical update policies."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from common import (BASE, EN1, FIXED, KEYS, ORIG, P1_UPDATE, P2_UPDATE, PREDICTIONS, ROOT, SCORES, align,
                    digest, read_json, table, write_json)
from train import fit, validate_training
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, OUTPUT as L3, taiex_thresholds
from shared.data_loader import load_market, load_metadata
from shared.evaluation import CLOSE, OPEN, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import FOLDS
from shared.updated_features import load_updated_market


def returns(prices):
    a = prices[[OPEN, CLOSE]]
    valid = np.isfinite(a).all(axis=1) & a.gt(0).all(axis=1)
    return ((prices[CLOSE] - prices[OPEN]) / prices[OPEN]).where(valid)


def compare(slices, forecasts, market, *, full_day=True):
    daily, pairs = [], []
    for scope, dates in slices.items():
        data = forecasts.loc[forecasts.date.isin(dates)]
        for day, group in data.groupby("date", sort=True):
            labels = group[KEYS].drop_duplicates()
            if full_day and len(labels) != 50:
                raise ValueError(f"An official replay day needs all 50 targets: {day}")
            prices = align(labels, market[KEYS + [OPEN, CLOSE]])
            r = returns(prices).to_numpy()
            if not np.isfinite(r).all():
                raise ValueError(f"Invalid evaluation outcomes for {day}")
            prediction, official = {}, {}
            for arm, calls in group.groupby("arm", sort=False):
                ordered = align(labels, calls[KEYS + ["predicted_y"]], exact=True)
                if not ordered.predicted_y.isin([0, 1]).all():
                    raise ValueError("Nonbinary frozen predictions")
                ordered["predicted_y"] = ordered.predicted_y.astype(np.int64)
                direction = (2 * ordered.predicted_y - 1).to_numpy()
                d = direction.mean() * r.mean()
                stock = ((direction - direction.mean()) * (r - r.mean())).mean()
                metric = evaluate_predictions(prices, ordered)
                np.testing.assert_allclose(metric["official_score"], d + stock, rtol=0, atol=1e-14)
                prediction[arm], official[arm] = direction, metric["official_score"]
                daily.append({"scope": scope, "date": day, "arm": arm, **metric,
                              "predicted_up_rate": ordered.predicted_y.mean(), "actual_up_rate": (r > 0).mean(),
                              "market_direction": d, "stock_selection": stock})
            for reference, candidate in combinations(prediction, 2):
                same = prediction[reference] == prediction[candidate]
                delta = np.mean((prediction[candidate] - prediction[reference]) * r)
                np.testing.assert_allclose(delta, official[candidate] - official[reference], atol=1e-14, rtol=0)
                pairs.append({"scope": scope, "date": day, "reference": reference, "candidate": candidate,
                              "n_eval": len(r), "agreements": int(same.sum()), "disagreements": int((~same).sum()),
                              "daily_score_delta": delta})
    details, paired = pd.DataFrame(daily), pd.DataFrame(pairs)
    details["cumulative_score"] = details.groupby(["scope", "arm"]).official_score.cumsum()
    return details, paired


def write_scores(output, phase, details, pairs):
    details.to_csv(output / f"{phase}_daily.csv", index=False)
    pairs.to_csv(output / f"{phase}_paired_daily.csv", index=False)
    weighted = details.assign(**{field + "_weighted": details[field] * details.n_eval for field in
                                  ("official_score", "accuracy", "predicted_up_rate", "actual_up_rate", "market_direction", "stock_selection")})
    summary = weighted.groupby(["scope", "arm"], sort=False).agg(days=("date", "size"), rows=("n_eval", "sum"),
        cumulative_score=("official_score", "sum"), mean_daily_score=("official_score", "mean"),
        worst_daily_score=("official_score", "min"), market_direction_cumulative=("market_direction", "sum"),
        stock_selection_cumulative=("stock_selection", "sum"),
        **{field: (field + "_weighted", "sum") for field in
           ("official_score", "accuracy", "predicted_up_rate", "actual_up_rate", "market_direction", "stock_selection")}).reset_index()
    for field in ("official_score", "accuracy", "predicted_up_rate", "actual_up_rate", "market_direction", "stock_selection"):
        summary[field] /= summary.rows
    pair_summary = pairs.assign(weighted=lambda x: x.daily_score_delta * x.n_eval).groupby(
        ["scope", "reference", "candidate"], sort=False).agg(rows=("n_eval", "sum"), days=("date", "size"),
        agreements=("agreements", "sum"), disagreements=("disagreements", "sum"),
        cumulative_delta=("daily_score_delta", "sum"), mean_daily_delta=("daily_score_delta", "mean"),
        official_score_delta=("weighted", "sum")).reset_index()
    pair_summary["official_score_delta"] /= pair_summary.rows
    pair_summary["prediction_agreement"] = pair_summary.agreements / pair_summary.rows
    summary.to_csv(output / f"{phase}_summary.csv", index=False)
    pair_summary.to_csv(output / f"{phase}_paired_summary.csv", index=False)
    return summary


def validate_arms(pred, expected):
    if set(pred.arm) != set(expected):
        raise ValueError("Unplanned experiment arm or missing arm")
    keys = pred.loc[pred.arm.eq(expected[0]), KEYS]
    for _, one in pred.groupby("arm"):
        align(keys, one, exact=True)


def phase_two(pred, state, latest, output):
    base_path = EN1 / "scores/phase2_evaluation_manifest.json"
    base = read_json(base_path)
    archive_path = EN1 / "scores/phase2_outcomes_only.csv"
    if digest(archive_path) != base["outcomes_sha256"] or base["comparison_dates"] != state["original_scopes"]:
        raise ValueError("Original replay scopes or outcomes changed")
    immutable = table(archive_path)
    keys = pred.loc[pred.arm.eq(ORIG)]
    fixed = {name: pd.to_datetime(dates) for name, dates in base["comparison_dates"].items()}
    base_dates = fixed["roster_diagnostic"]
    original_prices = align(immutable, latest[KEYS + [OPEN, CLOSE]])
    pd.testing.assert_frame_equal(immutable, original_prices, rtol=1e-9, atol=1e-10)
    coverage, supplements, completed, templates = [], [], [], []
    for day, group in keys.groupby("date"):
        active = day in base_dates
        market = immutable if active else latest
        rows = group[KEYS].merge(market[KEYS + [OPEN, CLOSE]], on=KEYS, how="left", validate="one_to_one")
        count = returns(rows).notna().sum()
        basis = group.key_basis.unique().item()
        if count == len(rows) == 50 and not active:
            supplements.append(rows)
            completed.append(day)
            if basis == "official_template":
                templates.append(day)
        coverage.append({"date": day, "key_basis": basis, "feature_rows": len(group), "price_keys": int(count),
                         "completed": count == 50, "same_as_original_roster_scope": active,
                         "outcomes_vintage": "EN1 immutable archive" if active else P2_UPDATE.parent.name})
    if completed:
        fixed["extended_roster_diagnostic"] = sorted([*base_dates, *completed])
    if templates:
        fixed["extended_official_template_keys"] = sorted([*fixed["official_template_keys"], *templates])
    pd.DataFrame(coverage).to_csv(output / "phase2_coverage.csv", index=False)
    prices = pd.concat([immutable, *supplements], ignore_index=True)
    daily, paired = compare(fixed, pred, prices)
    return write_scores(output, "phase2", daily, paired), {name: [d.date().isoformat() for d in dates] for name, dates in fixed.items()}


def historical(market, universe, ids, output):
    features = load_f0_dataset(BASE / "processed/f0.csv")
    archive = table(L3 / "validation_predictions.csv")
    costs, predictions, details, pairs = [], [], [], []
    for split in FOLDS:
        year = split.name
        for name, month_day in (("may", "05-31"), ("october", "10-31")):
            cutoff = f"{year}-{month_day}"
            train = market.loc[market.date.le(cutoff)]
            valid = market.loc[market.date.gt(cutoff) & market.date.le(split.eval_end) & market.stock_id.isin(ids)]
            raw, validation = (align(rows, features) for rows in (train, valid))
            target = validate_training(raw, train[KEYS].assign(realized_return=returns(train), y=train.y), cutoff, universe)
            if raw.date.max() >= valid.date.min():
                raise ValueError("Historical training overlaps validation")
            ridge, pre, seconds = fit(raw, target)
            p = ridge.predict(pre.transform(validation))
            delta = float(DELTA_MULTIPLIER * np.abs(target).mean())
            costs.append({"year": year, "update": name, "cutoff": cutoff, "training_rows": len(train),
                          "training_start": train.date.min(), "last_training_date": train.date.max(),
                          "first_evaluation_date": valid.date.min(), "last_evaluation_date": valid.date.max(),
                          "delta": delta, "fit_seconds": seconds})
            rows = []
            for rule, limit in (("A", 0.), ("B", taiex_thresholds(validation.taiex_return.to_numpy(), delta))):
                old = archive.loc[archive.arm.eq("L3-" + rule) & archive.fold.eq(year)]
                reference = align(valid, old)
                np.testing.assert_allclose(reference.realized_return, returns(valid), atol=1e-14, rtol=0)
                rows.append(reference[KEYS + ["predicted_y"]].assign(arm="previous_year_end-" + rule,
                            predicted_return=reference.continuous_score))
                rows.append(valid[KEYS].assign(arm="update-" + rule, predicted_return=p,
                            predicted_y=(p > limit).astype(int)))
            replay = pd.concat(rows, ignore_index=True)
            stage = f"{year}_{name}"
            predictions.append(replay.assign(scope=stage))
            day, pair = compare({stage: valid.date.unique()}, replay, valid, full_day=False)
            details.append(day)
            pairs.append(pair)
            print(f"Historical {stage}: {len(train):,} fit rows, {len(valid):,} matched evaluation rows", flush=True)
    pd.DataFrame(costs).to_csv(output / "historical_windows.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "historical_predictions.csv", index=False)
    return write_scores(output, "historical", pd.concat(details, ignore_index=True), pd.concat(pairs, ignore_index=True))


def run(predictions, output, include_historical):
    if output.exists():
        raise FileExistsError(output)
    state = read_json(predictions / "manifest.json")
    for file, sha in state["predictions_sha256"].items():
        if digest(predictions / file) != sha:
            raise ValueError(f"Predictions changed before scoring: {file}")
    p1, p2 = (table(predictions / f"phase{k}_predictions.csv") for k in (1, 2))
    validate_arms(p1, (ORIG, FIXED, "W3-1-A", "W3-1-B"))
    validate_arms(p2, (ORIG, FIXED, "W3-1-A", "W3-1-B", "W3-2-A", "W3-2-B"))
    ids, universe = load_metadata(BASE)
    original = load_market(BASE)
    phase1_prices = pd.concat([original, load_updated_market(P1_UPDATE, universe)], ignore_index=True)
    output.mkdir(parents=True)
    one, paired = compare({"phase1_official_template": p1.date.unique()}, p1, phase1_prices)
    ph1 = write_scores(output, "phase1", one, paired)
    ph2, scopes = phase_two(p2, state, load_updated_market(P2_UPDATE, universe), output)
    if include_historical:
        historical(original, universe, ids, output)
    write_json(output / "manifest.json", {"prediction_sha256": state["predictions_sha256"], "phase2_scopes": scopes,
               "historical_update_replay": include_historical, "official_submitted_scores_verified": False})
    print(ph1[["scope", "arm", "official_score"]].to_string(index=False))
    print(ph2[["scope", "arm", "cumulative_score"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=SCORES)
    parser.add_argument("--skip-historical", action="store_true")
    args = parser.parse_args()
    run(args.predictions, args.output, not args.skip_historical)
