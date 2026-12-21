"""Controlled C1-2 market-loss comparison, with a fixed Huber cutoff rule."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "c1"))
from c1_common import BASE, DATASETS, HISTORY, KEYS, MODELS, PREDICTIONS, align, digest, read_json, roster, table, write_json
from c1_model import complete_roster, components, representations
from members.zhenci.cross_sectional.c1.generate_predictions import load_components
from members.zhenci.ridge_regression.w3.generate_predictions import as_of, source_frames
from members.zhenci.ridge_regression.w3.score import compare, returns
from members.zhenci.ridge_regression.w3.train import load_training
from members.zhenci.ridge_regression.w4.train import fit_weighted
from members.zhenci.xgboost.e3.evaluate_e3_market_regime import regime_predictions
from members.zhenci.xgboost.e3.predict_e3_market_regime import selected_rule
from shared.data_loader import load_global, load_market
from shared.features import build_f0_dataset, load_f0_dataset
from shared.updated_features import combine_feature_history
from w3_import import fix_sessions

ARM = "C2-Huber-B"
CONTROL = "C1-2-B"
HUBER_MULTIPLIER = 1.345
REPLAY = ROOT / "results/phase2_2026-12-21"
UPDATE = ROOT / "updated_data_21_Dec/data"
HISTORICAL_CONTROLS = ("C1-0-B", "C1-1-B", CONTROL, "C1-3-B", "previous_year_end-B", "update-B",
                       "W4-1-B", "W4-2-B", "W4-3-B", "W4-4-B")


def fit_huber(matrix, truth, baseline):
    """Minimize Huber loss plus the original Ridge L2 penalty using IRLS."""
    residual = truth - baseline.predict(matrix)
    mad = np.median(np.abs(residual - np.median(residual)))
    delta = float(HUBER_MULTIPLIER * 1.4826 * mad)
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Degenerate training residual scale")
    model = baseline
    # The unnormalized IRLS weights preserve the original alpha=1 penalty.
    for iteration in range(1, 501):
        error = truth - model.predict(matrix)
        weights = np.minimum(1., delta / np.maximum(np.abs(error), np.finfo(float).tiny))
        updated, _ = fit_weighted(matrix, truth, weights)
        change = max(np.max(np.abs(updated.coef_ - model.coef_)), abs(updated.intercept_ - model.intercept_))
        model = updated
        if change < 1e-12:
            break
    else:
        raise RuntimeError("Huber IRLS did not converge")
    residual = truth - model.predict(matrix)
    influence = np.clip(residual, -delta, delta)
    gradient = np.r_[matrix.to_numpy().T @ influence - model.coef_, influence.sum()]
    if np.max(np.abs(gradient)) > 1e-7:
        raise RuntimeError("Huber first-order optimality check failed")
    return model, {"huber_delta": delta, "iterations": iteration,
                   "training_mae": float(np.abs(residual).mean()),
                   "fraction_downweighted": float((np.abs(residual) > delta).mean()),
                   "max_abs_gradient": float(np.max(np.abs(gradient)))}


def fit_market(scope, raw, target, stock, globals_, ids, output):
    frozen, meta = load_components(MODELS, scope, ids)
    aligned = align(raw, target, exact=True)
    from hashlib import sha256
    assert sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest() == meta["training_key_sha256"]
    assert sha256(aligned[KEYS + ["realized_return"]].to_csv(index=False).encode()).hexdigest() == meta["target_sha256"]
    snapshots, _ = complete_roster(raw, raw.date, ids, stock.loc[stock.date.le(meta["cutoff"])],
                                  globals_.loc[globals_.date.le(meta["cutoff"])])
    market, _, _ = representations(raw, snapshots, ids)
    _, labels = components(aligned, ids)
    truth = market.date.map(labels.set_index("date").mu).to_numpy()
    assert len(truth) == meta["market_rows"] and np.isfinite(truth).all()
    pre = frozen["market"]["pre"]
    matrix = pre.transform(market)
    baseline = frozen["market"]["uniform"]
    assert matrix.columns.tolist() == list(baseline.feature_names_in_)
    reproduced, _ = fit_weighted(matrix, truth, np.ones(len(truth)))
    np.testing.assert_allclose(reproduced.predict(matrix), baseline.predict(matrix), rtol=0, atol=1e-12)
    model, stats = fit_huber(matrix, truth, baseline)
    directory = output / "models" / scope
    directory.mkdir(parents=True)
    joblib.dump(model, directory / "market_huber.joblib")
    write_json(directory / "market_preprocessor.json", pre.state)
    stats.update(scope=scope, cutoff=meta["cutoff"], market_rows=len(truth),
                 ridge_training_mae=float(np.abs(truth - baseline.predict(matrix)).mean()),
                 parent_manifest_sha256=digest(MODELS / scope / "manifest.json"),
                 model_sha256=digest(directory / "market_huber.joblib"),
                 preprocessor_sha256=digest(directory / "market_preprocessor.json"),
                 stock_component="C1-2 recent Ridge, unchanged", stock_artifact_sha256=meta["model_files_sha256"]["stock_recent.joblib"])
    write_json(directory / "manifest.json", stats)
    print(f"{scope}: {len(truth)} training dates, Huber delta {stats['huber_delta']:.6f}, {stats['iterations']} iterations", flush=True)
    return model, pre, baseline, stats


def forecast(snapshots, archive, fitted, ids):
    model, pre, baseline, _ = fitted
    market, _, _ = representations(snapshots, snapshots, ids)
    matrix = pre.transform(market)
    original = archive[["date", "predicted_market"]].drop_duplicates().set_index("date").predicted_market
    expected = market.date.map(original)
    np.testing.assert_allclose(baseline.predict(matrix), expected, rtol=1e-9, atol=1e-11)
    mu = pd.Series(model.predict(matrix), index=market.date)
    candidate = archive.copy()
    candidate["arm"] = ARM
    candidate["predicted_market"] = candidate.date.map(mu)
    candidate["predicted_return"] = candidate.predicted_market + candidate.predicted_relative
    candidate["predicted_y"] = candidate.predicted_return.gt(candidate.decision_threshold).astype(int)
    return candidate


def market_metrics(predictions, quotes):
    rows = predictions.merge(quotes[KEYS].assign(actual=returns(quotes)), on=KEYS, validate="many_to_one")
    days = rows.groupby(["scope", "arm", "date"]).agg(actual_market=("actual", "mean"),
            predicted_market=("predicted_market", "first"), n_eval=("actual", "size")).reset_index()
    # Complete roster dates permit an exact basket-target comparison.
    days = days.loc[days.n_eval.eq(50)].copy()
    days["error"] = days.predicted_market - days.actual_market
    days["correct"] = days.predicted_market.gt(0).eq(days.actual_market.gt(0))
    summary = days.groupby(["scope", "arm"]).agg(dates=("date", "size"),
        predicted_market=("predicted_market", "mean"), actual_market=("actual_market", "mean"),
        bias=("error", "mean"), mae=("error", lambda x: x.abs().mean()),
        rmse=("error", lambda x: np.sqrt(np.square(x).mean())), direction_accuracy=("correct", "mean")).reset_index()
    return days, summary


def summarize(daily, historical):
    per_scope = daily.groupby(["scope", "arm"]).apply(
        lambda rows: pd.Series({"sessions": len(rows), "rows": rows.n_eval.sum(),
            "mean_score": np.average(rows.official_score, weights=rows.n_eval),
            "accuracy": np.average(rows.accuracy, weights=rows.n_eval),
            "predicted_up_rate": np.average(rows.predicted_up_rate, weights=rows.n_eval),
            "market_direction": np.average(rows.market_direction, weights=rows.n_eval),
            "stock_selection": np.average(rows.stock_selection, weights=rows.n_eval)}), include_groups=False).reset_index()
    if historical:
        return per_scope, per_scope.groupby("arm").agg(mean_score=("mean_score", "mean"), worst_year=("mean_score", "min"),
                accuracy=("accuracy", "mean")).sort_values("mean_score", ascending=False).reset_index()
    week = daily.assign(week_start=daily.date - pd.to_timedelta(daily.date.dt.day_of_week, unit="D"))
    week = week.groupby(["week_start", "arm"]).agg(sessions=("date", "size"), mean_score=("official_score", "mean")).reset_index()
    full = week.loc[week.sessions.eq(5)].groupby("arm").mean_score.agg(worst_full_week="min", positive_full_weeks=lambda x: int(x.gt(0).sum()))
    return per_scope.merge(full, on="arm").sort_values("mean_score", ascending=False), week


def paired(daily, historical, references):
    rng = np.random.default_rng(42)
    results = []
    block = 5 if historical else 3
    for reference in references:
        estimates, distributions = [], []
        for scope, rows in daily.groupby("scope"):
            scores = rows.pivot(index="date", columns="arm", values="official_score")
            counts = rows.loc[rows.arm.eq(ARM)].set_index("date").n_eval.reindex(scores.index).to_numpy()
            delta = scores[ARM].sub(scores[reference]).to_numpy()
            n = len(scores)
            starts = rng.integers(n - block + 1, size=(10000, (n + block - 1) // block))
            indices = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :n]
            estimates.append(np.average(delta, weights=counts))
            distributions.append(np.average(delta[indices], weights=counts[indices], axis=1))
        low, high = np.quantile(np.mean(distributions, axis=0), [0.025, 0.975])
        results.append({"candidate": ARM, "reference": reference, "mean_delta": float(np.mean(estimates)), "lower_95": low, "upper_95": high})
    return pd.DataFrame(results)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    ids, universe = roster()
    archive_meta = read_json(PREDICTIONS / "manifest.json")
    model_meta = read_json(MODELS / "manifest.json")
    for name in ("historical_matched.csv", "historical_full_c1_roster.csv"):
        assert digest(PREDICTIONS / name) == archive_meta["files_sha256"][name]
    f0_path = BASE / "processed/f0.csv"
    assert digest(f0_path) == model_meta["historical_f0_sha256"]
    historical = table(PREDICTIONS / "historical_matched.csv")
    full = table(PREDICTIONS / "historical_full_c1_roster.csv")
    f0 = load_f0_dataset(f0_path)
    stock, globals_ = load_market(BASE), load_global(BASE)
    target = stock[KEYS].assign(realized_return=returns(stock), y=stock.y)
    e1_path = ROOT / "results/zheng_xgboost_e1_five_seeds_v1/validation_predictions.csv"
    e1 = table(e1_path).loc[lambda x: x.seed.eq(42)]
    rule_path = ROOT / "results/zhenci_xgboost_e3_market_regime_v2/summary.json"
    rule = selected_rule(read_json(rule_path), "xgboost_initial_v1")
    output.mkdir(parents=True)
    historical_rows, fit_records = [], []
    for scope, reference in historical.groupby("scope", sort=True):
        cutoff = read_json(MODELS / scope / "manifest.json")["cutoff"]
        fitted = fit_market(scope, f0.loc[f0.date.le(cutoff)].reset_index(drop=True),
                            target.loc[target.date.le(cutoff)], stock, globals_, ids, output)
        fit_records.append(fitted[-1])
        old = reference.loc[reference.arm.eq(CONTROL)]
        snapshots, _ = complete_roster(f0, old.date, ids, stock, globals_)
        candidate = forecast(snapshots, full.loc[full.scope.eq(scope) & full.arm.eq(CONTROL)], fitted, ids)
        candidate = align(old, candidate)
        e3 = align(old, e1[KEYS + ["p_up"]])
        taiex = align(old, f0[KEYS + ["taiex_return"]]).taiex_return.to_numpy()
        e3 = e3[KEYS].assign(arm="E3", predicted_y=regime_predictions(e3.p_up.to_numpy(), taiex, rule), scope=scope)
        controls = reference.loc[reference.arm.isin(HISTORICAL_CONTROLS)].copy()
        controls["arm"] = controls.arm.replace({"previous_year_end-B": "L3-B-original", "update-B": "W3-2-B"})
        historical_rows.append(pd.concat([controls, candidate, e3, old[KEYS].assign(arm="Always down", predicted_y=0, scope=scope)], ignore_index=True))
    hist = pd.concat(historical_rows, ignore_index=True)
    historical_daily = []
    for scope, rows in hist.groupby("scope"):
        daily, _ = compare({scope: rows.date.unique()}, rows, stock, full_day=False)
        historical_daily.append(daily)
    h_daily = pd.concat(historical_daily, ignore_index=True)
    h_by_year, h_summary = summarize(h_daily, True)
    reference_scores = pd.read_csv(PREDICTIONS.parent / "scores/historical_equal_year.csv").set_index("arm")
    for arm in (CONTROL, "W4-2-B", "W4-4-B"):
        np.testing.assert_allclose(h_summary.set_index("arm").at[arm, "mean_score"], reference_scores.at[arm, "equal_year_mean"], atol=1e-12)

    raw, prepared_target, _, data_hash = load_training(DATASETS, "W3-2")
    assert data_hash == model_meta["prepared_october_dataset_sha256"]
    fitted = fit_market("final", raw, prepared_target, stock, globals_, ids, output)
    fit_records.append(fitted[-1])
    replay_meta = read_json(REPLAY / "manifest.json")
    assert digest(REPLAY / "predictions.csv") == replay_meta["output_sha256"]["predictions.csv"]
    archive = table(REPLAY / "predictions.csv")
    coverage = table(REPLAY / "coverage.csv")
    assert digest(REPLAY / "coverage.csv") == replay_meta["output_sha256"]["coverage.csv"]
    latest = source_frames(UPDATE, universe)
    combined, index = combine_feature_history(stock, latest[0], globals_, latest[1])
    corrected, corrected_index = fix_sessions(combined, index)
    control = archive.loc[archive.arm.eq(CONTROL)].copy()
    newest = align(control, build_f0_dataset(corrected, corrected_index))
    try:
        candidate = forecast(newest, control, fitted, ids)
    except AssertionError:
        # Reuse each original feature vintage if revised inputs change the original forecast.
        frames, sources = [], {UPDATE.parent.name: latest}
        for row in coverage.itertuples():
            bundle = row.feature_bundle
            if bundle not in sources:
                sources[bundle] = source_frames(ROOT / bundle / "data", universe)
            keys = control.loc[control.date.eq(row.date), KEYS]
            _, fixed = as_of(stock, globals_, *sources[bundle], keys, row.prior_session)
            frames.append(fixed)
        candidate = forecast(pd.concat(frames, ignore_index=True), control, fitted, ids)
    p2 = pd.concat([archive, candidate], ignore_index=True).assign(scope="phase2")
    p_daily, _ = compare({"phase2": control.date.unique()}, p2, latest[0])
    p_summary, p_weeks = summarize(p_daily, False)
    old_rank = table(REPLAY / "daily_scores.csv").loc[lambda x: x.scope.eq("all_sessions")]
    matched = old_rank.merge(p_daily, on=["date", "arm"], validate="one_to_one")
    assert len(matched) == len(old_rank)
    np.testing.assert_allclose(matched.official_score_x, matched.official_score_y, atol=1e-12, rtol=0)
    h_comp, h_market = market_metrics(hist.loc[hist.arm.isin([CONTROL, ARM])], stock)
    p_comp, p_market = market_metrics(p2.loc[p2.arm.isin([CONTROL, ARM])], latest[0])
    files = {"historical_predictions.csv": hist, "phase2_predictions.csv": p2,
             "historical_daily.csv": h_daily, "historical_by_year.csv": h_by_year, "historical_summary.csv": h_summary,
             "phase2_daily.csv": p_daily, "phase2_summary.csv": p_summary, "phase2_weekly.csv": p_weeks,
             "market_daily.csv": pd.concat([h_comp, p_comp]), "market_metrics.csv": pd.concat([h_market, p_market]),
             "historical_paired.csv": paired(h_daily, True, [CONTROL, "E3", "W4-2-B", "W4-4-B"]),
             "phase2_paired.csv": paired(p_daily, False, [CONTROL, "E3", "W4-2-B", "W4-4-B", "Always down"]),
             "fit_metrics.csv": pd.DataFrame(fit_records)}
    for name, frame in files.items():
        frame.to_csv(output / name, index=False)
    write_json(output / "manifest.json", {"candidate": ARM, "reference": CONTROL,
        "loss": "Huber loss with original Ridge alpha=1, unpenalized intercept, delta=1.345 * 1.4826 * MAD of training-only Ridge residuals",
        "stock_relative_and_decision": "Reused archived C1-2-B predictions and original decision threshold",
        "historical_scope": "Matched October-refit November-December windows 2023-2025; E3 and L3 prior-year-end fits",
        "phase2_scope": "Retrospective November 16-December 21, 2026, 26 sessions",
        "source_c1_models": digest(MODELS / "manifest.json"), "source_c1_predictions": digest(PREDICTIONS / "manifest.json"),
        "e3_source_predictions_sha256": digest(e1_path), "e3_rule_sha256": digest(rule_path),
        "phase2_source_manifest_sha256": digest(REPLAY / "manifest.json"),
        "fitted_scopes": {record["scope"]: digest(output / "models" / record["scope"] / "manifest.json") for record in fit_records},
        "files_sha256": {name: digest(output / name) for name in files}})
    for frame in (h_summary, p_summary, files["market_metrics.csv"], files["historical_paired.csv"], files["phase2_paired.csv"]):
        print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "local/huber_v1")
    run(parser.parse_args().output)
