"""Three controlled M1-Lag folds with one fitted model and two fixed rules per fold."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from warnings import catch_warnings, simplefilter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from retrospective_features import ASSUMPTION, EXTRA, ROOT, historical_features, join_extra

sys.path.insert(0, str(ROOT))

from members.zhenci.logistic_regression.l1.analysis import BLOCK_DAYS, DRAWS, periods, score_arm
from members.zhenci.logistic_regression.l1.model import PARAMS, digest, read_json, write_json
from members.zhenci.logistic_regression.l2.diagnostics import realized_returns, return_weights
from members.zhenci.logistic_regression.l2.train_l2 import F0, OUTPUT as L2_OUTPUT, archived_arm, load_history
from members.zhenci.xgboost.e1.train_e1 import join_f0
from members.zhenci.xgboost.e3.evaluate_e3_market_regime import regime_predictions
from shared.data_loader import KEYS
from shared.evaluation import cv_score
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor
from shared.splits import FOLDS, SEED, split_market

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "local" / "experiment_history"
MATCHED = {"M1-Lag-A": "L2-A", "M1-Lag-B": "L2-B"}
MODEL_THREADS = 2
FILES = ("model.joblib", "preprocessor.json")
METRICS = ("accuracy", "direction_auc", "predicted_up_rate", "market_direction", "stock_selection",
           "market_sign_accuracy", "mean_sign_return_correlation")


def extra_numeric(raw):
    return raw.loc[:, list(EXTRA)].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)


def fit_preprocessing(raw):
    f0 = BaselinePreprocessor().fit(raw).to_state()
    extra = extra_numeric(raw)
    medians = extra.median()
    if medians.isna().any():
        raise ValueError(f"All-missing training TX columns: {medians.index[medians.isna()].tolist()}")
    filled = extra.fillna(medians)
    return {"f0": f0, "extra_columns": list(EXTRA), "medians": medians.to_dict(),
            "means": filled.mean().to_dict(), "scales": filled.std(ddof=0).replace(0, 1).to_dict()}


def transform(raw, state):
    if state["extra_columns"] != list(EXTRA):
        raise ValueError("Unexpected frozen TX feature order")
    f0 = BaselinePreprocessor.from_state(state["f0"]).transform(raw)
    extra = extra_numeric(raw)
    values = [pd.Series(state[key], index=EXTRA, dtype=float) for key in ("medians", "means", "scales")]
    medians, means, scales = values
    if not np.isfinite(np.asarray(values)).all() or scales.le(0).any():
        raise ValueError("Invalid frozen median or scaling statistics")
    return pd.concat([f0, (extra.fillna(medians) - means) / scales], axis=1, verify_integrity=True)


def fit(raw, rows):
    weights, normalizer = return_weights(rows)
    start = perf_counter()
    state = fit_preprocessing(raw)
    training = transform(raw, state)
    with catch_warnings(), threadpool_limits(limits=MODEL_THREADS):
        simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(**PARAMS).fit(training, rows["y"].to_numpy(), sample_weight=weights)
    if model.classes_.tolist() != [0, 1] or not 0 < model.n_iter_[0] < PARAMS["max_iter"]:
        raise ValueError("Unexpected M1-Lag class layout or optimizer state")
    return model, state, normalizer, perf_counter() - start


def scores(model, raw, state):
    start = perf_counter()
    encoded = transform(raw, state)
    if list(model.feature_names_in_) != encoded.columns.tolist():
        raise ValueError("Frozen M1-Lag model feature order changed")
    with threadpool_limits(limits=MODEL_THREADS):
        result = model.predict_proba(encoded)[:, 1]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("Invalid weighted probabilities")
    return result, encoded, perf_counter() - start


def save_artifact(folder, model, state, metadata):
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / FILES[0])
    write_json(folder / FILES[1], state)
    write_json(folder / "manifest.json", {**metadata,
               "encoded_features": model.feature_names_in_.tolist(),
               "artifact_sha256": {name: digest(folder / name) for name in FILES}})


def check_recipe():
    config = read_json(L2_OUTPUT / "summary.json")
    rules = config["thresholds"]
    expected = {"config_id": "e3_taiex_negative_0525_nonnegative_0475",
                "negative": 0.525, "nonnegative": 0.475, "missing": 0.5}
    if (config["params"] != PARAMS or config["features"] != list(F0_FEATURES)
            or config["seed"] != SEED or rules != {"L2-A": 0.5, "L2-B": expected}
            or config["versions"]["scikit_learn"] != sklearn.__version__
            or digest(F0) != config["input_sha256"][F0.relative_to(ROOT).as_posix()]):
        raise ValueError("Local original F0, sklearn or experimental recipe differs from archived L2")
    return rules


def calls(p, raw, rule):
    return (p > rule).astype(int) if isinstance(rule, float) else (
        regime_predictions(p, raw["taiex_return"].to_numpy(), rule))


def intervals(daily):
    names = ("score_sum", "market_sum", "selection_sum")
    totals = daily.pivot(index=["fold", "date"], columns="arm", values=[*names, "n"])
    if totals.isna().any().any() or not totals["n"].eq(totals["n"]["L2-B"], axis=0).all().all():
        raise ValueError("Paired bootstrap requires the same evaluation dates and row counts")
    rng = np.random.default_rng(SEED)
    samples = {}
    for fold in FOLDS:
        n = totals["n"].loc[fold.name, "L2-B"].to_numpy()
        k = len(n)
        starts = rng.integers(k, size=(DRAWS, (k + BLOCK_DAYS - 1) // BLOCK_DAYS))
        index = ((starts[..., None] + np.arange(BLOCK_DAYS)) % k).reshape(DRAWS, -1)[:, :k]
        samples[fold.name] = n, index
    records = []
    for arm, control in MATCHED.items():
        for field in names:
            points, draws = [], []
            for year, (n, index) in samples.items():
                differences = (totals[field][arm] - totals[field][control]).loc[year].to_numpy()
                point = differences.sum() / n.sum()
                sampled = differences[index].sum(axis=1) / n[index].sum(axis=1)
                points.append(point)
                draws.append(sampled)
                records.append((arm, control, field, year, point, *np.quantile(sampled, [0.025, 0.975])))
            records.append((arm, control, field, "equal_year", np.mean(points),
                            *np.quantile(np.mean(draws, axis=0), [0.025, 0.975])))
    return pd.DataFrame(records, columns=["arm", "control", "component", "period", "delta", "low_95", "high_95"])


def extra_diagnostics(fold, model, raw_train, raw_valid, encoded, state):
    # The four features are common to every stock of a given session.
    coeff = pd.Series(model.coef_[0], index=encoded.columns).loc[list(EXTRA)]
    effects = encoded.loc[:, list(EXTRA)].mul(coeff).assign(date=raw_valid["date"])
    names = [f"{feature}_logit" for feature in EXTRA]
    effects = effects.rename(columns=dict(zip(EXTRA, names))).drop_duplicates()
    if effects["date"].duplicated().any():
        raise ValueError("TX logit contribution unexpectedly varies within a trading date")
    effects["tx_block_logit"] = effects[names].sum(axis=1)
    effects["fold"] = fold
    rows = []
    for feature, name in zip(EXTRA, names):
        train_day = raw_train.drop_duplicates("date")[feature]
        valid_day = raw_valid.drop_duplicates("date")[feature]
        rows.append(dict(fold=fold, feature=feature, scaled_coefficient=coeff[feature],
                         coefficient_per_raw_unit=coeff[feature] / state["scales"][feature],
                         training_median=state["medians"][feature], training_mean=state["means"][feature],
                         training_scale=state["scales"][feature],
                         training_missing_rate=train_day.isna().mean(),
                         validation_missing_rate=valid_day.isna().mean(), training_unique=train_day.nunique(),
                         validation_min=valid_day.min(), validation_max=valid_day.max(),
                         mean_validation_logit=effects[name].mean(), sd_validation_logit=effects[name].std(ddof=0),
                         mean_absolute_validation_logit=effects[name].abs().mean()))
    return pd.DataFrame(rows), effects


def score_validation(fold, arm, valid, returns, p, call):
    metrics, predictions, daily = score_arm(fold, arm, valid, returns, p, call)
    metrics.update(direction_auc=roc_auc_score(valid["y"], p),
                   market_sign_accuracy=np.mean(np.sign(daily["mean_sign"]) == np.sign(daily["mean_return"])),
                   mean_sign_return_correlation=daily["mean_sign"].corr(daily["mean_return"]))
    return metrics, predictions.rename(columns={"p_up": "weighted_score"}), daily


def artifact_metadata(rows, normalizer, seconds, model, rules):
    return {"arm_rules": rules, "archive_timing_basis": ASSUMPTION, "status": "exploratory_offline",
            "params": PARAMS, "seed": SEED, "logical_features": [*F0_FEATURES, *EXTRA],
            "scikit_learn": sklearn.__version__, "fold_training_weight_normalizer": normalizer,
            "training_rows": len(rows), "training_stocks": rows["stock_id"].nunique(),
            "training_from": rows["date"].min().date().isoformat(),
            "training_through": rows["date"].max().date().isoformat(),
            "fit_seconds": seconds, "optimizer_iterations": int(model.n_iter_[0])}


def run(output):
    if output.exists():
        raise FileExistsError(output)
    rules = check_recipe()
    start = perf_counter()
    futures, archive_hashes = historical_features()
    archive_seconds = perf_counter() - start
    targets, universe, market, f0 = load_history()
    if set(futures["date"]) != set(market["date"]):
        raise ValueError("Historical TX mapping must preserve every original market date")
    archive = pd.read_csv(L2_OUTPUT / "validation_predictions.csv", parse_dates=["date"],
                          dtype={"stock_id": str, "fold": str}).rename(columns={"score": "p_up"})
    old_metrics = pd.read_csv(L2_OUTPUT / "fold_metrics.csv", dtype={"fold": str}).set_index(["fold", "arm"])
    metrics, predictions, daily, coef, effects, timing = [], [], [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="m1-history-", dir=output.parent) as tmp:
        staging = Path(tmp) / "history"
        staging.mkdir()
        for fold in FOLDS:
            train, valid = split_market(market, targets, fold)
            if (set(train["stock_id"]) != set(universe) or set(valid["stock_id"]) != set(targets)
                    or train["date"].max() >= valid["date"].min() or train["date"].max().year > 2025):
                raise ValueError("M1-Lag chronological or stock universe mismatch")
            raw_train, raw_valid = (join_extra(join_f0(group, f0, include_label=False), futures)
                                    for group in (train, valid))
            model, state, normalizer, fit_seconds = fit(raw_train, train)
            l2_state = read_json(L2_OUTPUT / "models" / fold.name / "preprocessor.json")
            if state["f0"] != l2_state:
                raise ValueError(f"Unchanged F0 preprocessing differs from archived L2 in {fold.name}")
            p, encoded, inference_seconds = scores(model, raw_valid, state)
            timing.append(dict(fold=fold.name, fit_seconds=fit_seconds, inference_seconds=inference_seconds,
                               optimizer_iterations=int(model.n_iter_[0]), train_rows=len(train), eval_rows=len(valid)))
            metadata = artifact_metadata(train, normalizer, fit_seconds, model, rules)
            save_artifact(staging / "models" / fold.name, model, state, metadata)
            feature_rows, day_effects = extra_diagnostics(fold.name, model, raw_train, raw_valid, encoded, state)
            coef.append(feature_rows)
            effects.append(day_effects)
            returns = realized_returns(valid)
            for arm, control in MATCHED.items():
                decision = calls(p, raw_valid, rules[control])
                base_p, base_calls = archived_arm(archive, control, fold.name, valid, returns)
                np.testing.assert_array_equal(base_calls, calls(base_p, raw_valid, rules[control]))
                for name, prob, pred in ((arm, p, decision), (control, base_p, base_calls)):
                    metric, rows, days = score_validation(fold.name, name, valid, returns, prob, pred)
                    if name == control:
                        archived = old_metrics.loc[(fold.name, control)]
                        np.testing.assert_allclose(metric["official_score"], archived["official_score"], rtol=0, atol=1e-14)
                    metrics.append(metric)
                    predictions.append(rows)
                    daily.append(days)
            print(f"{fold.name}: one fit, {len(train):,} training rows, {len(valid):,} paired evaluation rows",
                  flush=True)

        folds = pd.DataFrame(metrics)
        days = pd.concat(daily, ignore_index=True)
        days["block"] = days["fold"] + "-B" + ((days["date"].dt.month - 1) // 4 + 1).astype(str)
        blocks = periods(days, "block")
        worst = blocks.loc[blocks.groupby("arm")["official_score"].idxmin()].set_index("arm")
        aggregate = []
        for arm, group in folds.groupby("arm"):
            aggregate.append({"arm": arm, "official_score": cv_score(group.set_index("fold")["official_score"].to_dict()),
                              **group[list(METRICS)].mean().to_dict(),
                              "worst_four_month_score": worst.at[arm, "official_score"],
                              "worst_block": worst.at[arm, "block"]})
        tables = {"fold_metrics": folds, "equal_year_metrics": pd.DataFrame(aggregate), "daily_scores": days,
                  "four_month_scores": blocks, "paired_intervals": intervals(days), "runtime": pd.DataFrame(timing),
                  "futures_coefficients": pd.concat(coef, ignore_index=True),
                  "daily_futures_logit": pd.concat(effects, ignore_index=True),
                  "validation_predictions": pd.concat(predictions, ignore_index=True),
                  "historical_feature_provenance": futures}
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False)
        write_json(staging / "summary.json", {
            "status": "exploratory_offline", "phase1_candidate": "M1-Lag-B", "params": PARAMS, "decision_rules": rules,
            "archive_timing_basis": ASSUMPTION, "seed": SEED, "folds": [fold.name for fold in FOLDS],
            "models_fitted": len(FOLDS), "archive_hashes": archive_hashes, "archive_processing_seconds": archive_seconds,
            "bootstrap": {"draws": DRAWS, "block_days": BLOCK_DAYS, "within_year": True, "seed": SEED},
            "input_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in (
                F0, L2_OUTPUT / "summary.json", L2_OUTPUT / "validation_predictions.csv",
                L2_OUTPUT / "fold_metrics.csv", HERE / "outputs" / "M1_LAG_HISTORICAL_COVERAGE.csv")},
        })
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"Historical outputs: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    run(parser.parse_args().output_dir)
