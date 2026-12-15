"""Run fixed October policy comparisons, Phase 2 replay scores, or one shadow score."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from settings import ARMS, DESIGN, EXT, EXT_ARMS, L3_FIXED, L3_ORIGINAL, PREDICTIONS, REFERENCE, SCOPES, SCORES, SHADOW, W3_LOCAL
from common import BASE, EN1, KEYS, P2_UPDATE, align, digest, read_json, table, write_json
from members.zhenci.ridge_regression.w4.train import fit_weighted, weight_stats, weights_for
from members.zhenci.ridge_regression.w4.generate_predictions import is_prospective
from members.zhenci.ridge_regression.w3.score import compare, returns, validate_arms, write_scores
from members.zhenci.ridge_regression.w3.train import validate_training
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, taiex_thresholds
from shared.data_loader import load_market, load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.features import load_f0_dataset
from shared.preprocessing import BaselinePreprocessor
from shared.updated_features import load_updated_market

HISTORY = SCORES.parent / "historical"
PRIMARY = [DESIGN["primary"], DESIGN["secondary"]]
PHASE2_PRIMARY = [L3_ORIGINAL, L3_FIXED, REFERENCE, *PRIMARY]
EXTENDED_PRIMARY = [*PHASE2_PRIMARY, *(arm + "-B" for arm in EXT_ARMS)]


def bootstrap_delta(rows, block, rng, draws):
    values = rows.sort_values("date")
    n = len(values)
    if n < block or not n:
        raise ValueError("Too few matched days for the specified bootstrap")
    starts = rng.integers(n - block + 1, size=(draws, (n + block - 1) // block))
    indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n]
    sizes = values.n_eval.to_numpy()
    numerators = values.daily_score_delta.to_numpy() * sizes
    return numerators.sum() / sizes.sum(), numerators[indices].sum(axis=1) / sizes[indices].sum(axis=1)


def historical_intervals(pairs, arms=ARMS, references=("update", "previous_year_end")):
    config = DESIGN["historical_bootstrap"]
    rows = []
    for rule in ("B", "A"):
        for arm in arms:
            for ref in references:
                candidate = arm + "-" + rule
                reference = ref + "-" + rule
                group = pairs.loc[pairs.candidate.eq(candidate) & pairs.reference.eq(reference)]
                points, samples = [], []
                # Reuse the same paired draws for every arm/reference contrast.
                rng = np.random.default_rng(config["seed"])
                for year, block in group.groupby("scope", sort=True):
                    point, sims = bootstrap_delta(block, config["block_dates"], rng, config["draws"])
                    points.append(point)
                    samples.append(sims)
                    rows.append((year, candidate, reference, point, *np.quantile(sims, [.025, .975]), len(block)))
                rows.append(("equal_year", candidate, reference, np.mean(points),
                             *np.quantile(np.mean(samples, axis=0), [.025, .975]), len(group)))
    return pd.DataFrame(rows, columns=["period", "candidate", "reference", "delta", "low_95", "high_95", "trading_dates"])


def historical_influence(pairs):
    comparisons = pairs.loc[pairs.candidate.isin([f"{arm}-B" for arm in EXT_ARMS]) &
                            pairs.reference.isin(["update-B", "previous_year_end-B", *(f"{arm}-B" for arm in ARMS)])].copy()
    comparisons["contribution_sum"] = comparisons.daily_score_delta * comparisons.n_eval
    by_year = comparisons.groupby(["reference", "candidate", "scope"])
    total_rows = by_year.n_eval.transform("sum")
    total = by_year.contribution_sum.transform("sum")
    comparisons["year_delta"] = total / total_rows
    comparisons["year_delta_without_date"] = (total - comparisons.contribution_sum) / (total_rows - comparisons.n_eval)
    years = comparisons[["reference", "candidate", "scope", "year_delta"]].drop_duplicates()
    mean = years.groupby(["reference", "candidate"]).year_delta.mean().rename("equal_year_delta")
    comparisons = comparisons.join(mean, on=["reference", "candidate"])
    comparisons["equal_year_delta_without_date"] = comparisons.equal_year_delta + (comparisons.year_delta_without_date - comparisons.year_delta) / 3
    return comparisons


def historical(output, *, extension=False):
    output.mkdir(parents=True, exist_ok=False)
    source = W3_LOCAL / "scores"
    path = HISTORY / "predictions.csv" if extension else source / "historical_predictions.csv"
    archive, windows = table(path), pd.read_csv(source / "historical_windows.csv", dtype={"year": str})
    summary_source = HISTORY if extension else source
    old = pd.read_csv(summary_source / "historical_summary.csv").set_index(["scope", "arm"])
    arms = EXT_ARMS if extension else ARMS
    references = ("update", "previous_year_end", *ARMS) if extension else ("update", "previous_year_end")
    history = load_market(BASE).loc[lambda x: x.date.le("2025-12-31")]
    features = load_f0_dataset(BASE / "processed/f0.csv").loc[lambda x: x.date.le("2025-12-31")]
    ids, universe = load_metadata(BASE)
    forecasts, all_pairs, details, configs, stats, ess, coefficients = [], [], [], [], [], [], []
    october = windows.loc[windows["update"].eq("october")]
    if sorted(october.year) != ["2023", "2024", "2025"]:
        raise ValueError("Expected the three locked W3 historical October windows")
    for window in october.to_dict("records"):
        year, cutoff = window["year"], window["cutoff"]
        scope = f"{year}_october"
        controls = archive.loc[archive.scope.eq(scope)]
        names = [f"{name}-{rule}" for name in references for rule in ("A", "B")]
        validate_arms(controls, names)
        keys = controls.loc[controls.arm.eq("update-B"), KEYS]
        valid = history.loc[history.date.gt(cutoff) & history.date.le(f"{year}-12-31") & history.stock_id.isin(ids)]
        if len(keys) != len(valid):
            raise ValueError("W3 historical target universe differs")
        align(keys, valid, exact=True)
        original_train = history.loc[history.date.le(cutoff)]
        if (len(original_train) != window["training_rows"] or keys.date.min() != pd.Timestamp(window["first_evaluation_date"])
                or keys.date.max() != pd.Timestamp(window["last_evaluation_date"])):
            raise ValueError("W3 historical split differs")
        train = align(original_train, features)
        t = original_train[KEYS].assign(realized_return=returns(original_train), y=original_train.y)
        r = validate_training(train, t, cutoff, universe)
        delta = float(DELTA_MULTIPLIER * np.abs(r).mean())
        np.testing.assert_allclose(delta, window["delta"], rtol=0, atol=1e-14)
        pre = BaselinePreprocessor().fit(train)
        fit = pre.transform(train)
        evaluation = align(keys, features)
        test = pre.transform(evaluation)
        rule_b = taiex_thresholds(evaluation.taiex_return.to_numpy(), delta)
        scenario = [controls]
        for arm, years in arms.items():
            raw, normalized = weights_for(train.date, cutoff, years)
            model, elapsed = fit_weighted(fit, r, normalized)
            y = model.predict(test)
            for rule, boundary in (("B", rule_b), ("A", 0.)):
                scenario.append(keys.assign(scope=scope, arm=f"{arm}-{rule}", predicted_return=y, predicted_y=(y > boundary).astype(int)))
            sample, totals = weight_stats(arm, train.date, raw, normalized, scope)
            stats.append(sample)
            ess.append(totals)
            coefficients.append(pd.DataFrame({"scope": scope, "arm": arm, "feature": [*model.feature_names_in_, "intercept"],
                                              "coefficient": [*model.coef_, model.intercept_]}))
            configs.append({"scope": scope, "arm": arm, "cutoff": cutoff, "last_training_date": train.date.max(),
                            "training_rows": len(train), "evaluation_start": keys.date.min(), "evaluation_end": keys.date.max(),
                            "evaluation_rows": len(keys), "delta": delta, "solver": model.solver_, "fit_seconds": elapsed})
        pred = pd.concat(scenario, ignore_index=True)
        forecasts.append(pred)
        day, pair = compare({scope: keys.date.unique()}, pred, valid, full_day=False)
        for arm in controls.arm.unique():
            group = day.loc[day.arm.eq(arm)]
            score = np.average(group.official_score, weights=group.n_eval)
            np.testing.assert_allclose(score, old.at[(scope, arm), "official_score"], atol=1e-12, rtol=0)
        details.append(day)
        all_pairs.append(pair)
        print(f"{scope}: replayed {len(keys):,} evaluation keys", flush=True)
    pairs = pd.concat(all_pairs, ignore_index=True)
    summary = write_scores(output, "historical", pd.concat(details, ignore_index=True), pairs)
    summary.groupby("arm").official_score.agg(equal_year_mean="mean", worst_year="min").to_csv(output / "equal_year.csv")
    historical_intervals(pairs, arms, references).to_csv(output / "paired_intervals.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(configs).to_csv(output / "windows.csv", index=False)
    pd.concat(stats, ignore_index=True).to_csv(output / "yearly_weights.csv", index=False)
    pd.DataFrame(ess).to_csv(output / "effective_sample_size.csv", index=False)
    if extension:
        historical_influence(pairs).to_csv(output / "leave_one_date_out.csv", index=False)
        coefs = pd.concat(coefficients, ignore_index=True)
        coefs.to_csv(output / "coefficients_by_fold.csv", index=False)
        coefs.groupby(["arm", "feature"]).coefficient.agg(mean="mean", sd="std", minimum="min", maximum="max",
            positive_folds=lambda values: int(values.gt(0).sum()), negative_folds=lambda values: int(values.lt(0).sum())).to_csv(
                output / "coefficient_stability.csv")
    write_json(output / "manifest.json", {"reference_predictions_sha256": digest(path),
        "reference_summary_sha256": digest(summary_source / "historical_summary.csv"),
        "w3_historical_windows_sha256": digest(source / "historical_windows.csv"),
        "f0_sha256": digest(BASE / "processed/f0.csv"), "resampling": DESIGN["historical_bootstrap"], "years": [2023, 2024, 2025]})


def phase2(predictions, output, *, extension=False):
    path = predictions / "phase2_predictions.csv"
    meta = read_json(predictions / "manifest.json")
    if digest(path) != meta["predictions_sha256"]:
        raise ValueError("Frozen W4 replay predictions changed")
    if extension and digest(PREDICTIONS / "manifest.json") != meta["base_replay_manifest_sha256"]:
        raise ValueError("The base W4 replay lineage differs")
    w3 = W3_LOCAL / "scores"
    if digest(w3 / "manifest.json") != meta["w3_scope_manifest_sha256"]:
        raise ValueError("W3 replay scope version changed")
    membership = read_json(w3 / "manifest.json")["phase2_scopes"]
    if membership != meta["w3_scopes"] or any(scope not in membership for scope in SCOPES):
        raise ValueError("Missing immutable W3 scopes")
    prices_path = EN1 / "scores/phase2_outcomes_only.csv"
    if digest(prices_path) != read_json(EN1 / "scores/phase2_evaluation_manifest.json")["outcomes_sha256"]:
        raise ValueError("Archived prices changed")
    archive = table(prices_path)
    _, stocks = load_metadata(BASE)
    later = load_updated_market(P2_UPDATE, stocks)
    realized = later[KEYS + [OPEN, CLOSE]]
    pd.testing.assert_frame_equal(archive, align(archive, realized), atol=1e-10, rtol=1e-9)
    forecast = table(path)
    fixed = {name: pd.to_datetime(membership[name]) for name in SCOPES}
    if [len(fixed[scope]) for scope in SCOPES] != [5, 12]:
        raise ValueError("W3 scope membership differs from the expected frozen replay")
    coverage, extra = [], []
    known = set(fixed[SCOPES[1]])
    for day, group in forecast.loc[forecast.arm.eq(L3_ORIGINAL)].groupby("date"):
        if len(group) != 50:
            raise ValueError("All expected Phase 2 dates must have 50 keys")
        m = group[KEYS].merge(realized, on=KEYS, how="left", validate="one_to_one")
        full = returns(m).notna().sum()
        coverage.append({"date": day, "key_basis": group.key_basis.unique().item(), "keys": len(group),
                         "valid_outcomes": int(full), "completed": full == 50, "in_immutable_roster": day in known,
                         "reason": "" if full == 50 else "missing or incomplete adjusted outcomes"})
        if full == 50 and day not in known:
            extra.append(day)
    if not known.issubset({row["date"] for row in coverage if row["completed"]}):
        raise ValueError("One or more immutable roster days lack finalized outcomes")
    if extra:
        fixed["separately_extended_roster"] = sorted(known.union(extra))
        official = forecast.loc[forecast.date.isin(extra) & forecast.key_basis.eq("official_template"), "date"].unique()
        if len(official):
            fixed["separately_extended_templates"] = sorted(set(fixed[SCOPES[0]]).union(official))
    prices = pd.concat([archive, realized.loc[~realized.date.isin(archive.date)]], ignore_index=True)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(coverage).to_csv(output / "phase2_coverage.csv", index=False)
    phase2_arms = EXTENDED_PRIMARY if extension else PHASE2_PRIMARY
    primary = forecast.loc[forecast.arm.isin(phase2_arms)]
    validate_arms(primary, phase2_arms)
    daily, pairs = compare(fixed, primary, prices)
    summary = write_scores(output, "phase2_primary", daily, pairs)
    old = pd.read_csv(w3 / "phase2_daily.csv").set_index(["scope", "date", "arm"])
    for row in daily.loc[daily.arm.isin(PHASE2_PRIMARY[:3]) & daily.scope.isin(SCOPES)].itertuples():
        expected = old.at[(row.scope, row.date.date().isoformat(), row.arm), "official_score"]
        np.testing.assert_allclose(row.official_score, expected, atol=1e-14, rtol=0)
    if extension:
        original_w4 = pd.read_csv(SCORES / "phase2_primary_daily.csv").set_index(["scope", "date", "arm"])
        for row in daily.loc[daily.arm.isin(PHASE2_PRIMARY) & daily.scope.isin(SCOPES)].itertuples():
            archived = original_w4.at[(row.scope, row.date.date().isoformat(), row.arm), "official_score"]
            np.testing.assert_allclose(row.official_score, archived, atol=1e-14, rtol=0)
    secondary = ["W3-2-A", *(arm + "-A" for arm in ARMS), *(arm + "-A" for arm in EXT_ARMS if extension)]
    for name, arms in (("secondary_A", secondary), ("W3_1_reference", [L3_FIXED, "W3-1-B"])):
        subset = forecast.loc[forecast.arm.isin(arms)]
        validate_arms(subset, arms)
        rows, comparison = compare(fixed, subset, prices)
        write_scores(output, f"phase2_{name}", rows, comparison)
    comparisons = pairs.copy()
    pair_key = ["scope", "reference", "candidate"]
    group = comparisons.groupby(pair_key)
    comparisons["full_cumulative_delta"] = group.daily_score_delta.transform("sum")
    comparisons["leave_one_date_out_cumulative_delta"] = comparisons.full_cumulative_delta - comparisons.daily_score_delta
    comparisons["leave_one_date_out_mean_delta"] = comparisons.leave_one_date_out_cumulative_delta / (group.date.transform("size") - 1)
    comparisons.to_csv(output / "leave_one_date_out.csv", index=False)
    def count_outcomes(series):
        return (int(series.gt(0).sum()), int(series.eq(0).sum()), int(series.lt(0).sum()))
    pairs.groupby(pair_key).daily_score_delta.agg(count_outcomes).apply(pd.Series).rename(
        columns={0: "wins", 1: "ties", 2: "losses"}).to_csv(output / "win_tie_loss.csv")
    intervals = []
    for key, rows in group:
        if len(rows) < 10:
            continue
        observed, simulated = bootstrap_delta(rows, 3, np.random.default_rng(42), 10000)
        intervals.append((*key, observed, *np.quantile(simulated, [.025, .975]), len(rows)))
    pd.DataFrame(intervals, columns=[*pair_key, "mean_delta", "low_95", "high_95", "dates"]).to_csv(output / "phase2_descriptive_intervals.csv", index=False)
    distributions = [forecast.loc[forecast.date.isin(dates)].assign(scope=scope) for scope, dates in fixed.items()]
    for grouping, name in ((["scope", "arm"], "scope"), (["scope", "arm", "date"], "daily")):
        pd.concat(distributions).groupby(grouping).predicted_return.agg(mean="mean", sd="std", minimum="min",
                median="median", maximum="max").to_csv(output / f"return_predictions_{name}.csv")
    write_json(output / "manifest.json", {"predictions_sha256": digest(path), "outcome_bundle": P2_UPDATE.parent.name,
        "outcome_hashes": {f.name: digest(f) for f in sorted((P2_UPDATE / "market").glob("*.csv"))},
        "scopes": {name: [d.date().isoformat() for d in dates] for name, dates in fixed.items()},
        "w3_daily_controls_reproduced": True, "roster_bootstrap": {"block_dates": 3, "draws": 10000, "seed": 42},
        "official_counted_upload_verified": False})
    print(summary[["scope", "arm", "cumulative_score"]].to_string(index=False))


def score_shadow(ledger, day, outcomes, expected=PHASE2_PRIMARY):
    if pd.Timestamp(day).date().isoformat() != day:
        raise ValueError("Shadow dates must use YYYY-MM-DD")
    folder = ledger / "prospective" / day
    meta = read_json(folder / "manifest.json")
    if (meta["status"] != "prospective" or meta["date"] != day or
            not all(is_prospective(datetime.fromisoformat(meta[k]), day) for k in ("requested_taipei", "generated_taipei"))):
        raise ValueError("This file is outside the prospective ledger")
    destination = ledger / "scored" / day
    if destination.exists():
        raise FileExistsError(destination)
    ids, stocks = load_metadata(BASE)
    date = pd.Timestamp(day)
    if set(meta["stock_ids_ordered"]) != set(ids) or len(meta["stock_ids_ordered"]) != 50:
        raise ValueError("Unexpected prospective template roster")
    key = pd.DataFrame({"stock_id": meta["stock_ids_ordered"], "date": date})
    prices = align(key, load_updated_market(outcomes, stocks)[KEYS + [OPEN, CLOSE]])
    if not returns(prices).notna().all():
        raise ValueError("Outcome bundle has no complete realized day")
    arms = []
    for arm, lineage in meta["arms"].items():
        path = folder / lineage["csv"]
        if digest(path) != lineage["csv_sha256"]:
            raise ValueError("A prospective forecast was modified")
        c = pd.read_csv(path, dtype={"id": str})
        if c.columns.tolist() != ["id", day] or c.id.tolist() != meta["stock_ids_ordered"]:
            raise ValueError("Malformed prospective template row order")
        arms.append(key.assign(arm=arm, predicted_y=c[day]))
    forecasts = pd.concat(arms, ignore_index=True)
    validate_arms(forecasts, expected)
    daily, paired = compare({"prospective": [date]}, forecasts, prices)
    destination.mkdir(parents=True)
    daily.to_csv(destination / "daily.csv", index=False)
    paired.to_csv(destination / "paired.csv", index=False)
    prices.to_csv(destination / "outcomes.csv", index=False)
    write_json(destination / "manifest.json", {"prediction_manifest_sha256": digest(folder / "manifest.json"),
        "outcome_bundle": str(outcomes), "outcome_sha256": digest(destination / "outcomes.csv"), "keys": len(prices)})
    finished = [date_dir / "daily.csv" for date_dir in sorted(destination.parent.iterdir()) if (date_dir / "manifest.json").is_file()]
    prior = [pd.read_csv(f) for f in finished]
    totals = pd.concat([rows for rows in prior if set(rows.arm) == set(expected)]).groupby("arm").official_score.agg(
        sessions="size", cumulative="sum", worst_day="min")
    totals["delta_vs_original"] = totals.cumulative - totals.at[L3_ORIGINAL, "cumulative"]
    print(totals.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("historical", "replay", "shadow"))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ledger", type=Path, default=SHADOW)
    parser.add_argument("--date")
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    if args.action == "historical":
        historical(args.output or (EXT / "historical" if args.extension else HISTORY), extension=args.extension)
    elif args.action == "replay":
        phase2(args.predictions or (EXT / "predictions" if args.extension else PREDICTIONS),
               args.output or (EXT / "scores" if args.extension else SCORES), extension=args.extension)
    else:
        if not args.date or not args.outcomes:
            parser.error("shadow requires --date and --outcomes")
        score_shadow(args.ledger, args.date, args.outcomes, EXTENDED_PRIMARY)
