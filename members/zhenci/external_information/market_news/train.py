"""Verify L3 controls, train N4 on chronological folds, and freeze the final Ridge model."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import (BASE, CONFIG, F0, GLOBAL_FILE, HERE, L3, LOCAL, ROOT, TX_CALENDAR,
                    digest, read_json, return_values, save_json)
from regime import FIELDS, append_block, build_regime, fit_state, levels, taiwan_calendar, transform
from members.zhenci.logistic_regression.l1.analysis import BLOCK_DAYS, DRAWS, periods, score_arm
from members.zhenci.logistic_regression.l1.train_l1 import load_history
from members.zhenci.logistic_regression.l2.train_l2 import OUTPUT as L2
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, PARAMS, control_rows, frozen_reference, taiex_thresholds
from members.zhenci.xgboost.e1.train_e1 import join_f0
from shared.data_loader import KEYS
from shared.evaluation import cv_score, evaluate_predictions
from shared.preprocessing import BaselinePreprocessor, F0_FEATURES
from shared.splits import FOLDS, SEED, split_market

OUTPUT = LOCAL / "training"


def decisions(predicted, raw, delta):
    threshold = taiex_thresholds(raw.taiex_return.to_numpy(), delta)
    return {"A": (predicted > 0.).astype(int), "B": (predicted > threshold).astype(int)}


def fit_n4(raw, returns, baseline):
    start = perf_counter()
    state = fit_state(raw, baseline)
    x = transform(raw, state)
    with threadpool_limits(limits=2):
        model = Ridge(**PARAMS).fit(x, returns)
    return model, state, perf_counter() - start


def predict_n4(model, state, raw):
    x = transform(raw, state)
    if x.columns.tolist() != model.feature_names_in_.tolist() or any(model.get_params()[k] != v for k, v in PARAMS.items()):
        raise ValueError("Frozen N4 estimator or encoded columns changed")
    with threadpool_limits(limits=2):
        result = model.predict(x)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Ridge prediction")
    return result


def frozen_l3_final():
    folder = L3 / "phase1/artifact"
    meta = read_json(folder / "manifest.json")
    if (meta["train_end"] != "2025-12-31" or meta["training_stocks"] != 100 or meta["candidate"] != "L3-B"
            or meta["params"] != PARAMS or meta["features"] != list(F0_FEATURES)
            or meta["delta"] != DELTA_MULTIPLIER * meta["mean_abs_training_return"]):
        raise ValueError("L3 frozen final recipe differs")
    for name, sha in meta["file_sha256"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Archived L3 final artifact has changed: {name}")
    return joblib.load(folder / "model.joblib"), BaselinePreprocessor.from_state(read_json(folder / "preprocessor.json")), meta


def bootstrap(daily):
    columns = ["score_sum", "market_sum", "selection_sum"]
    pivot = daily.pivot(index=["fold", "date"], columns="arm", values=["n", *columns])
    counts = pivot["n"]
    if pivot.isna().any().any() or not counts.eq(counts["L3-B"], axis=0).all().all():
        raise ValueError("Paired intervals require identical daily evaluation keys")
    rng = np.random.default_rng(SEED)
    samples = {}
    for split in FOLDS:
        n = counts.loc[split.name, "L3-B"].to_numpy()
        days = len(n)
        start = rng.integers(days, size=(DRAWS, (days + BLOCK_DAYS - 1) // BLOCK_DAYS))
        samples[split.name] = (n, ((start[..., None] + np.arange(BLOCK_DAYS)) % days).reshape(DRAWS, -1)[:, :days])
    rows = []
    for arm, control in (("N4-A", "L3-A"), ("N4-B", "L3-B"), ("N4-B", "L2-B")):
        for field in columns:
            delta = pivot[field][arm] - pivot[field][control]
            estimates, draws = [], []
            for year, (n, index) in samples.items():
                change = delta.loc[year].to_numpy()
                estimates.append(change.sum() / n.sum())
                draws.append(change[index].sum(axis=1) / n[index].sum(axis=1))
                rows.append((arm, control, field, year, estimates[-1], *np.quantile(draws[-1], [.025, .975])))
            rows.append((arm, control, field, "equal_year", np.mean(estimates),
                         *np.quantile(np.mean(draws, axis=0), [.025, .975])))
    return pd.DataFrame(rows, columns=["arm", "control", "component", "period", "delta", "low_95", "high_95"])


def save_artifact(output, name, model, state, raw, delta, config_sha):
    folder = output / "models" / name
    folder.mkdir(parents=True)
    joblib.dump(model, folder / "model.joblib")
    save_json(folder / "preprocessing.json", state)
    save_json(folder / "manifest.json", {"training_keys_sha256": sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest(),
              "training_rows": len(raw), "training_stock_count": raw.stock_id.nunique(),
              "actual_last_training_date": raw.date.max().date().isoformat(), "delta": delta, "params": PARAMS,
              "features": [*F0_FEATURES, *FIELDS], "encoded_columns": model.feature_names_in_.tolist(),
              "config_sha256": config_sha, "sklearn": sklearn.__version__,
              "file_sha256": {file: digest(folder / file) for file in ("model.joblib", "preprocessing.json")}})
    return digest(folder / "manifest.json")


def run(output, d0):
    if output.exists():
        raise FileExistsError(output)
    d0_hash = digest(d0 / "D0_daily.csv")
    design = read_json(CONFIG)
    config_hash = digest(CONFIG)
    if (design["learner"] != PARAMS or tuple(design["features"]) != FIELDS or design["training_cutoff"] != "2025-12-31"
            or design["maximum_observation_age_calendar_days"] != 5):
        raise ValueError("Prespecified N4 configuration differs from the implementation")
    targets, universe, market, f0 = load_history()
    paths = {"l3": L3 / "outputs/validation_predictions.csv", "l2": L2 / "validation_predictions.csv",
             "l3_metrics": L3 / "outputs/fold_metrics.csv", "l3_summary": L3 / "outputs/summary.json",
             "historical_global": BASE / GLOBAL_FILE, "f0": F0, "calendar_audit": TX_CALENDAR,
             "shared_f0_code": ROOT / "shared/features.py", "shared_preprocessing": ROOT / "shared/preprocessing.py",
             "regime_code": HERE / "regime.py", "l3_final_manifest": L3 / "phase1/artifact/manifest.json"}
    archive = read_json(paths["l3_summary"])
    hashes = {name: digest(path) for name, path in paths.items()}
    if (archive["versions"]["scikit_learn"] != sklearn.__version__ or archive["params"] != PARAMS
            or archive["features"] != list(F0_FEATURES)
            or archive["input_sha256"][F0.relative_to(ROOT).as_posix()] != hashes["f0"]):
        raise ValueError("L3 archived control recipe, F0, or runtime differs")
    references = {name: pd.read_csv(paths[name], dtype={"fold": str, "stock_id": str}, parse_dates=["date"])
                  for name in ("l3", "l2")}
    old_scores = pd.read_csv(paths["l3_metrics"], dtype={"fold": str}).set_index(["fold", "arm"])
    l2_rule = read_json(L2 / "summary.json")["thresholds"]["L2-B"]
    runtime = pd.read_csv(L3 / "outputs/runtime.csv", dtype={"fold": str}).set_index("fold")
    coverage = build_regime(market.date, levels(), taiwan_calendar(universe))
    verified = []
    # Reproduce every historical L3 call and score before fitting any N4 model.
    for split in FOLDS:
        t, v = split_market(market, targets, split)
        if set(t.stock_id) != set(universe):
            raise ValueError("Original target and training universes differ")
        raw_t, raw_v = (join_f0(part, f0, include_label=False) for part in (t, v))
        r_t, r_v = return_values(t), return_values(v)
        delta = float(np.abs(r_t).mean() * DELTA_MULTIPLIER)
        np.testing.assert_allclose(delta, runtime.at[split.name, "delta"], atol=1e-15, rtol=0)
        pre = BaselinePreprocessor().fit(raw_t)
        l3 = frozen_reference(L3 / "outputs", split.name, archive, pre)
        l3_scores = l3.predict(pre.transform(raw_v))
        controls = {}
        for rule, pred in decisions(l3_scores, raw_v, delta).items():
            name = f"L3-{rule}"
            previous_scores, previous_calls = control_rows(references["l3"], name, split.name, v, r_v, "continuous_score")
            np.testing.assert_allclose(l3_scores, previous_scores, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(pred, previous_calls)
            current = evaluate_predictions(v, v[KEYS].assign(predicted_y=pred))["official_score"]
            np.testing.assert_allclose(current, old_scores.at[(split.name, name), "official_score"], atol=1e-15, rtol=0)
            controls[name] = (l3_scores, pred)
        controls["L2-B"] = control_rows(references["l2"], "L2-B", split.name, v, r_v, "score")
        verified.append((split.name, raw_t, raw_v, v, r_t, r_v, delta, pre.to_state(), controls))
    f3, pre, reference = frozen_l3_final()
    full = join_f0(market, f0, include_label=False)
    realized = return_values(market)
    full_delta = float(DELTA_MULTIPLIER * np.abs(realized).mean())
    if reference["training_rows"] != len(full) or full_delta != reference["delta"] or f3.n_features_in_ != len(pre.feature_names_):
        raise ValueError("Frozen L3 final uses different training data or return delta")
    if full.date.max() != pd.Timestamp(design["training_cutoff"]) or set(full.stock_id) != set(universe):
        raise ValueError("N4 final is restricted to original 100-stock history through 2025")

    output.mkdir(parents=True)
    metrics, predictions, daily, missing, costs, coefs, artifacts = [], [], [], [], [], [], {}
    for year, t, v, evaluation, r_t, r_v, delta, old, controls in verified:
        rt, rv = (append_block(raw, coverage) for raw in (t, v))
        model, state, elapsed = fit_n4(rt, r_t, old)
        start = perf_counter()
        score = predict_n4(model, state, rv)
        inference = perf_counter() - start
        artifacts[year] = save_artifact(output, year, model, state, rt, delta, config_hash)
        costs.append((year, len(rt), len(rv), elapsed, inference, model.n_features_in_, delta))
        for match, raw in (("training", rt), ("validation", rv)):
            for field in FIELDS:
                vals = raw[field]
                missing.append((year, match, field, len(vals), vals.isna().sum(), vals.isna().mean(),
                                vals.dropna().nunique(), state["medians"].get(field)))
        for name, coef in zip(model.feature_names_in_, model.coef_):
            coefs.append((year, name, coef))
        arms = {**controls, **{f"N4-{rule}": (score, calls) for rule, calls in decisions(score, rv, delta).items()}}
        taiex = rv.taiex_return.to_numpy()
        ridge_threshold = taiex_thresholds(taiex, delta)
        l2_threshold = np.where(np.isnan(taiex), l2_rule["missing"],
                                np.where(taiex < 0, l2_rule["negative"], l2_rule["nonnegative"]))
        for name, (estimates, calls) in arms.items():
            threshold = l2_threshold if name == "L2-B" else ridge_threshold if name.endswith("-B") else 0.
            margin = estimates - threshold
            np.testing.assert_array_equal(margin > 0, calls)
            metric, forecast, scores = score_arm(year, name, evaluation, r_v, estimates, calls)
            metrics.append({**metric, "direction_auc": roc_auc_score(evaluation.y, estimates),
                            "margin_auc": roc_auc_score(evaluation.y, margin)})
            predictions.append(forecast.rename(columns={"p_up": "continuous_score"}).assign(margin=margin))
            daily.append(scores)
        print(f"{year}: L3 A/B reproduced, {len(rv):,} matched keys", flush=True)
    full = append_block(full, coverage)
    model, state, elapsed = fit_n4(full, realized, pre.to_state())
    artifacts["final"] = save_artifact(output, "final", model, state, full, full_delta, config_hash)
    costs.append(("final", len(full), 0, elapsed, None, model.n_features_in_, full_delta))
    for name, coef in zip(model.feature_names_in_, model.coef_):
        coefs.append(("final", name, coef))
    daily, metrics = pd.concat(daily, ignore_index=True), pd.DataFrame(metrics)
    daily["month"] = daily.date.dt.strftime("%Y-%m")
    daily["block"] = daily.fold + "-B" + ((daily.date.dt.month - 1) // 4 + 1).astype(str)
    blocks = periods(daily, "block")
    paired = bootstrap(daily)
    yearly = metrics.pivot(index="fold", columns="arm", values="official_score")
    equal = metrics.groupby("arm")[["accuracy", "predicted_up_rate", "direction_auc", "margin_auc",
                                    "market_direction", "stock_selection"]].mean()
    equal["official_score"] = {arm: cv_score(yearly[arm].to_dict()) for arm in yearly}
    equal["worst_four_month"] = blocks.groupby("arm").official_score.min()
    equal["delta_vs_l3_b"] = equal.official_score - equal.at["L3-B", "official_score"]
    equal["years_above_l3_b"] = yearly.gt(yearly["L3-B"], axis=0).sum()
    shadow = bool(equal.at["N4-B", "delta_vs_l3_b"] > 0 and equal.at["N4-B", "years_above_l3_b"] >= 2
                  and equal.at["N4-B", "worst_four_month"] >= equal.at["L3-B", "worst_four_month"])
    for name, data in {"yearly": metrics, "equal_year": equal.reset_index(), "daily": daily, "four_month": blocks,
                       "monthly": periods(daily, "month"), "paired_ci": paired, "historical_regime": coverage,
                       "validation_predictions": pd.concat(predictions, ignore_index=True),
                       "coefficients": pd.DataFrame(coefs, columns=["fit", "feature", "coefficient"]),
                       "missingness": pd.DataFrame(missing, columns=["fold", "split", "feature", "rows", "missing_rows", "missing_rate", "unique", "training_median"]),
                       "runtime": pd.DataFrame(costs, columns=["fold", "training_rows", "inference_rows", "fit_seconds", "inference_seconds", "encoded_fields", "delta"])}.items():
        data.to_csv(output / f"{name}.csv", index=False)
    save_json(output / "manifest.json", {"config_sha256": config_hash, "historical_input_sha256": hashes,
              "d0_daily_sha256": d0_hash, "model_manifests": artifacts, "sklearn": sklearn.__version__,
              "definition_sha256": digest(HERE / "regime.py"), "training_cutoff": design["training_cutoff"],
              "bootstrap": {"block_sessions": BLOCK_DAYS, "draws": DRAWS, "seed": SEED},
              "n4_b_historical_shadow_screen": shadow})
    print(equal.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--d0", type=Path, default=LOCAL / "diagnostics")
    args = parser.parse_args()
    run(args.output, args.d0)
