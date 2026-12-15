"""Score complete archived C1 scopes and an optional prospective shadow record."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from c1_common import (ARMS, BASE, DESIGN, EN1, HISTORY, KEYS, P2_UPDATE, PREDICTIONS, SCORES, SHADOW, W4_BASE,
                       W4_EXTENSION, align, digest, read_json, roster, table, write_json)
from members.zhenci.ridge_regression.w3.score import compare, returns, validate_arms, write_scores
from members.zhenci.ridge_regression.w4.score import EXTENDED_PRIMARY, bootstrap_delta, score_shadow
from shared.data_loader import load_market
from shared.evaluation import CLOSE, OPEN
from shared.updated_features import load_updated_market

C1_B = [x + "-B" for x in ARMS]
P2_SCOPES = ("extended_official_template_keys", "extended_roster_diagnostic")


def component_errors(slices, forecasts, prices):
    """Finish diagnostics only for days with all 50 independently observed returns."""
    predictions = forecasts.loc[forecasts.arm.isin(C1_B)]
    quotes = prices[KEYS].assign(actual=returns(prices))
    daily = []
    for scope, dates in slices.items():
        scope_pred = predictions.loc[predictions.date.isin(dates)]
        scoped = scope_pred.merge(quotes, on=KEYS, how="left", validate="many_to_one")
        for (arm, day), rows in scoped.groupby(["arm", "date"]):
            if len(rows) != DESIGN["target_universe"] or rows.actual.isna().any():
                continue
            actual_market = rows.actual.mean()
            actual_relative = rows.actual - actual_market
            estimate = rows.predicted_market.unique().item()
            predicted_relative = rows.predicted_relative
            np.testing.assert_allclose(predicted_relative.mean(), 0., atol=1e-14, rtol=0)
            np.testing.assert_allclose(rows.predicted_return.mean(), estimate, atol=1e-14, rtol=0)
            error = predicted_relative - actual_relative
            correlation = predicted_relative.corr(actual_relative) if predicted_relative.nunique() > 1 and actual_relative.nunique() > 1 else np.nan
            daily.append({"scope": scope, "arm": arm, "date": day, "actual_market": actual_market,
                          "predicted_market": estimate, "market_absolute_error": abs(estimate - actual_market),
                          "market_direction_correct": (actual_market > 0) == (estimate > 0),
                          "relative_mse": np.square(error).mean(), "relative_mae": error.abs().mean(),
                          "relative_daily_pearson": correlation})
    detail = pd.DataFrame(daily)
    summary = []
    for (scope, arm), rows in detail.groupby(["scope", "arm"]):
        summary.append({"scope": scope, "arm": arm, "complete_days": len(rows),
            "omitted_days": len(slices[scope]) - len(rows), "mean_market_prediction": rows.predicted_market.mean(),
            "mean_market_realized": rows.actual_market.mean(), "market_mae": rows.market_absolute_error.mean(),
            "market_correlation": rows.predicted_market.corr(rows.actual_market),
            "market_direction_accuracy": rows.market_direction_correct.mean(), "residual_rmse": np.sqrt(rows.relative_mse.mean()),
            "residual_mae": rows.relative_mae.mean(), "mean_daily_residual_correlation": rows.relative_daily_pearson.mean(),
            "defined_residual_correlation_days": rows.relative_daily_pearson.count()})
    return detail, pd.DataFrame(summary)


def contrasts(daily, history):
    uniform = "update-B" if history else "W3-2-B"
    recipes = {"architecture_C1-0_vs_uniform": {"C1-0-B": 1, uniform: -1},
               "market_only_C1-1_vs_C1-0": {"C1-1-B": 1, "C1-0-B": -1},
               "stock_only_C1-2_vs_C1-0": {"C1-2-B": 1, "C1-0-B": -1},
               "joint_vs_market_only": {"C1-3-B": 1, "C1-1-B": -1},
               "joint_vs_stock_only": {"C1-3-B": 1, "C1-2-B": -1},
               "interaction": {"C1-3-B": 1, "C1-1-B": -1, "C1-2-B": -1, "C1-0-B": 1},
               "decomposition_with_recency_C1-3_vs_W4-2": {"C1-3-B": 1, "W4-2-B": -1}}
    references = [uniform, "W4-1-B", "W4-2-B", "W4-3-B", "W4-4-B", "previous_year_end-B" if history else "L3-B-corrected"]
    for control in references:
        recipes[f"C1-1_vs_{control}"] = {"C1-1-B": 1, control: -1}
    matrix = daily.pivot(index=["scope", "date"], columns="arm", values="official_score")
    counts = daily.pivot(index=["scope", "date"], columns="arm", values="n_eval")
    if matrix.isna().any().any() or not counts.eq(counts.iloc[:, 0], axis=0).all().all():
        raise ValueError("C1 contrasts require identical scored row counts across arms")
    outputs = []
    for name, terms in recipes.items():
        value = sum(matrix[arm] * coef for arm, coef in terms.items())
        outputs.append(value.rename("daily_score_delta").to_frame().assign(contrast=name, n_eval=counts.iloc[:, 0]).reset_index())
    return pd.concat(outputs, ignore_index=True)


def contrast_uncertainty(deltas, history):
    config = DESIGN["bootstrap" if history else "roster_bootstrap"]
    results = []
    for contrast, group in deltas.groupby("contrast"):
        rng = np.random.default_rng(config["seed"])
        boot, points = [], []
        for scope, days in group.groupby("scope", sort=True):
            point = np.average(days.daily_score_delta, weights=days.n_eval)
            bounds = [np.nan, np.nan]
            # Preserve W4's short-sample treatment of the five-date template scope.
            if history or len(days) >= 10:
                point, values = bootstrap_delta(days, config["days"], rng, config["draws"])
                bounds = np.quantile(values, [.025, .975])
                boot.append(values)
                points.append(point)
            results.append((scope, contrast, point, *bounds, len(days)))
        if history:
            results.append(("equal_year", contrast, np.mean(points), *np.quantile(np.mean(boot, axis=0), [.025, .975]), len(group)))
    return pd.DataFrame(results, columns=["scope", "contrast", "score_per_row_delta", "low_95", "high_95", "dates"])


def sensitivity(deltas):
    rows, fixed = [], []
    for (scope, contrast), days in deltas.groupby(["scope", "contrast"]):
        total = days.daily_score_delta.sum()
        for item in days.itertuples():
            rows.append((scope, contrast, item.date, item.daily_score_delta, total, total - item.daily_score_delta))
        for excluded in (("2026-11-16",), ("2026-11-19",), ("2026-11-16", "2026-11-19")):
            match = days.date.isin(pd.to_datetime(excluded))
            fixed.append((scope, contrast, "+".join(excluded), int(match.sum()), int((~match).sum()), total,
                          days.loc[~match, "daily_score_delta"].sum()))
    detail = pd.DataFrame(rows, columns=["scope", "contrast", "excluded_date", "excluded_delta", "full_delta", "without_date_delta"])
    summary = detail.groupby(["scope", "contrast"]).without_date_delta.agg(minimum="min", maximum="max")
    dates16_19 = pd.DataFrame(fixed, columns=["scope", "contrast", "requested_exclusion", "removed_dates", "remaining_dates",
                                            "full_delta", "after_exclusion_delta"])
    return detail, summary, dates16_19


def original_metrics_check(summary, path):
    reference = pd.read_csv(path)
    keys = ["scope", "arm"]
    cols = [*keys, "rows", "days", "official_score", "cumulative_score"]
    actual = reference[cols].merge(summary[cols], on=keys, suffixes=("_old", "_c1"), validate="one_to_one")
    if len(actual) != len(reference):
        raise ValueError("One or more archived score rows are missing")
    for name in cols[2:]:
        np.testing.assert_allclose(actual[name + "_old"], actual[name + "_c1"], rtol=0, atol=1e-12)


def write_eval(output, predicted, full_c1, sources, prices, *, historical=False):
    all_daily, all_paired, components, component_summary = [], [], [], []
    for scope, raw_dates in sources.items():
        dates = pd.to_datetime(raw_dates)
        current = predicted.loc[predicted.date.isin(dates)]
        full = full_c1.loc[full_c1.date.isin(dates)]
        if historical:
            current = current.loc[current.scope.eq(scope)]
            full = full.loc[full.scope.eq(scope)]
        control_b = (["previous_year_end-B", "update-B", "W4-1-B", "W4-2-B", "W4-3-B", "W4-4-B"]
                     if historical else EXTENDED_PRIMARY)
        control_a = (["previous_year_end-A", "update-A", "W4-1-A", "W4-2-A", "W4-3-A", "W4-4-A"]
                     if historical else ["W3-2-A", "W4-1-A", "W4-2-A", "W4-3-A", "W4-4-A"])
        selected = current.loc[current.arm.isin([*control_b, *control_a, *C1_B, *(arm + "-A" for arm in ARMS)])]
        validate_arms(selected, [*control_b, *control_a, *C1_B, *(arm + "-A" for arm in ARMS)])
        outcomes = prices.loc[prices.date.isin(dates)]
        days, pairs = compare({scope: dates}, selected, outcomes, full_day=not historical)
        all_daily.append(days)
        all_paired.append(pairs)
        per_day, summary = component_errors({scope: dates}, full, outcomes)
        components.append(per_day)
        component_summary.append(summary)
    phase = "historical" if historical else "phase2"
    combined, paired = pd.concat(all_daily, ignore_index=True), pd.concat(all_paired, ignore_index=True)
    main = combined.loc[combined.arm.str.endswith("-B") | combined.arm.isin(["L3-B-original", "L3-B-corrected"])]
    matching = paired.loc[paired.reference.isin(main.arm) & paired.candidate.isin(main.arm)]
    b = write_scores(output, phase + "_B", main, matching)
    side = combined.loc[combined.arm.str.endswith("-A")]
    a = write_scores(output, phase + "_A", side, paired.loc[paired.reference.isin(side.arm) & paired.candidate.isin(side.arm)])
    pd.concat(components).to_csv(output / f"{phase}_component_daily.csv", index=False)
    pd.concat(component_summary).to_csv(output / f"{phase}_component_summary.csv", index=False)
    deltas = contrasts(main, historical)
    deltas.to_csv(output / f"{phase}_contrasts_daily.csv", index=False)
    contrast_uncertainty(deltas, historical).to_csv(output / f"{phase}_contrast_intervals.csv", index=False)
    if historical:
        summary = pd.concat([a, b]).groupby("arm").official_score.agg(equal_year_mean="mean", worst_year="min")
        summary.to_csv(output / "historical_equal_year.csv")
    else:
        influence, summary, exclusions = sensitivity(deltas)
        influence.to_csv(output / "phase2_leave_one_out.csv", index=False)
        summary.to_csv(output / "phase2_leave_one_out_ranges.csv")
        exclusions.to_csv(output / "phase2_fixed_exclusions.csv", index=False)
    return pd.concat([a, b], ignore_index=True)


def run(predictions, output):
    state = read_json(predictions / "manifest.json")
    for name, sha in state["files_sha256"].items():
        if digest(predictions / name) != sha:
            raise ValueError("Frozen prediction archive changed")
    old_scores = W4_EXTENSION / "scores"
    scope_manifest = old_scores / "manifest.json"
    prior = read_json(scope_manifest)
    if digest(scope_manifest) != state["phase2_scope_manifest_sha256"] or prior["scopes"] != state["phase2_scopes"]:
        raise ValueError("W4 archived Phase 2 scopes changed")
    for name, sha in prior["outcome_hashes"].items():
        if digest(P2_UPDATE / "market" / name) != sha:
            raise ValueError("Frozen Phase 2 outcome bundle changed")
    old_prices_path = EN1 / "scores/phase2_outcomes_only.csv"
    if digest(old_prices_path) != read_json(EN1 / "scores/phase2_evaluation_manifest.json")["outcomes_sha256"]:
        raise ValueError("Archived local outcomes changed")
    original_prices = table(old_prices_path)
    _, stocks = roster()
    local = load_updated_market(P2_UPDATE, stocks)[KEYS + [OPEN, CLOSE]]
    pd.testing.assert_frame_equal(original_prices, align(original_prices, local), rtol=1e-9, atol=1e-10)
    prices = pd.concat([original_prices, local.loc[~local.date.isin(original_prices.date)]], ignore_index=True)
    historical = table(predictions / "historical_matched.csv")
    full = table(predictions / "historical_full_c1_roster.csv")
    p2 = table(predictions / "phase2_predictions.csv")
    dates = {scope: group.date.unique() for scope, group in historical.groupby("scope")}
    phase2 = {scope: prior["scopes"][scope] for scope in P2_SCOPES}
    if [len(v) for v in phase2.values()] != [5, 12]:
        raise ValueError("Unexpected size of the locked Phase 2 scopes")
    extra, coverage = [], []
    for day, rows in p2.loc[p2.arm.eq("W3-2-B")].groupby("date"):
        actual = rows[KEYS].merge(prices, on=KEYS, how="left", validate="one_to_one")
        complete = int(returns(actual).notna().sum())
        date = day.date().isoformat()
        basis = rows.key_basis.unique().item()
        coverage.append({"date": date, "basis": basis, "prediction_keys_per_arm": len(rows), "complete_outcome_keys": complete,
                         "status": "scorable full day" if complete == 50 else "missing complete outcomes"})
        if date not in phase2[P2_SCOPES[1]] and complete == 50:
            extra.append(date)
    if extra:
        phase2["separate_roster_extension"] = sorted(set(phase2[P2_SCOPES[1]] + extra))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(coverage).to_csv(output / "phase2_coverage.csv", index=False)
    h = write_eval(output, historical, full, dates, load_market(BASE), historical=True)
    original_metrics_check(h, HISTORY / "historical_summary.csv")
    p = write_eval(output, p2, p2, phase2, prices)
    for group in ("primary", "secondary_A"):
        original_metrics_check(p, old_scores / f"phase2_{group}_summary.csv")
    write_json(output / "manifest.json", {"prediction_manifest_sha256": digest(predictions / "manifest.json"),
               "phase2_scopes": phase2, "description": "exploratory local scoring only", "phase1": "training overlap / not applicable"})
    print(p.loc[p.arm.isin(C1_B), ["scope", "arm", "cumulative_score"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "shadow"))
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=SCORES)
    parser.add_argument("--ledger", type=Path, default=SHADOW)
    parser.add_argument("--date")
    parser.add_argument("--outcomes", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        run(args.predictions, args.output)
    elif args.date and args.outcomes:
        data = args.outcomes / "data"
        score_shadow(args.ledger, args.date, data if data.is_dir() else args.outcomes, [*EXTENDED_PRIMARY, *C1_B])
    else:
        parser.error("shadow requires --date and --outcomes")
