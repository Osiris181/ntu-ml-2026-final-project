"""Matched L2, N1 and retrospective N2 using the existing chronological protocol."""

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

from build_mops import FREQUENCY, SENTIMENT
from corpus import HERE, LOCAL, ROOT, read_json, write_json

sys.path.insert(0, str(ROOT))
from members.zhenci.logistic_regression.l1.analysis import BLOCK_DAYS, DRAWS, periods, score_arm
from members.zhenci.logistic_regression.l1.model import PARAMS, digest
from members.zhenci.logistic_regression.l2.diagnostics import realized_returns, return_weights
from members.zhenci.logistic_regression.l2.train_l2 import F0, OUTPUT as L2, archived_arm, load_history
from members.zhenci.xgboost.e1.predict_e1 import require_template_features
from members.zhenci.xgboost.e1.train_e1 import join_f0
from members.zhenci.xgboost.e3.evaluate_e3_market_regime import regime_predictions
from shared.data_loader import KEYS, load_market, load_metadata, validate_keys
from shared.evaluation import CLOSE, OPEN, cv_score
from shared.features import load_f0_dataset
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor
from shared.splits import FOLDS, HOLDOUT, SEED, split_market
from shared.submission import load_submission_template, write_submission
from shared.updated_features import load_updated_market

N1 = "N1-MOPS"
N2 = "N2-MOPS-retrospective"
ARMS = {N1: FREQUENCY, N2: (*FREQUENCY, *SENTIMENT)}
TABLES = {N1: "n1_features.csv", N2: "n2_retrospective_features.csv"}
TEMPLATE = ROOT / "sample_submission.csv"
RAW_F0 = ROOT / "data/processed/f0_with_updates.csv"
L2_PHASE1 = L2.parent / "phase1"
RESULTS = LOCAL / "experiment_v1"
MATRIX = LOCAL / "features_v1"


def recipe():
    entry = read_json(L2 / "summary.json")
    reference = read_json(L2_PHASE1 / "artifact" / "manifest.json")
    rules = entry["thresholds"]
    if (entry["params"] != PARAMS or reference["params"] != PARAMS
            or entry["features"] != list(F0_FEATURES) or entry["seed"] != SEED
            or rules["L2-A"] != 0.5 or rules["L2-B"] != reference["threshold"]
            or any(rules["L2-B"][key] != value for key, value in (
                ("negative", .525), ("nonnegative", .475), ("missing", .5)))
            or entry["versions"]["scikit_learn"] != sklearn.__version__
            or digest(F0) != entry["input_sha256"][F0.relative_to(ROOT).as_posix()]):
        raise ValueError("L2 archive recipe or inputs differ from the fixed protocol")
    return rules


def decide(scores, raw, rule):
    return (scores > rule).astype(int) if isinstance(rule, float) else (
        regime_predictions(scores, raw["taiex_return"].to_numpy(), rule).astype(int))


def join_features(raw, features, columns):
    validate_keys(raw)
    validate_keys(features)
    rows = raw.merge(features[[*KEYS, *columns]], on=KEYS, how="left", sort=False,
                     validate="one_to_one", indicator=True)
    if not rows["_merge"].eq("both").all() or not rows[KEYS].equals(raw[KEYS].reset_index(drop=True)):
        raise ValueError("External features must preserve the exact stock-date evaluation keys and order")
    return rows.drop(columns="_merge")


def read_features(matrix):
    manifest = read_json(matrix / "build_manifest.json")
    if not manifest["complete_collection_pass"]:
        raise ValueError("Full designated acquisition pass is incomplete. No full-protocol fits were run.")
    if not manifest["explicit_empty_query_check"]["calibrated"]:
        raise ValueError("The application no-match semantics were not reconciled on both exchanges")
    features = {}
    for arm, name in TABLES.items():
        if (matrix / name).is_file():
            frame = pd.read_csv(matrix / name, dtype={"stock_id": str}, parse_dates=["date"])
            if list(frame.columns) != [*KEYS, *ARMS[arm]]:
                raise ValueError(f"Unexpected feature contract for {arm}")
            features[arm] = frame
    if N1 not in features:
        raise ValueError("Missing required N1 feature matrix")
    if N2 in features:
        pd.testing.assert_frame_equal(features[N2][features[N1].columns], features[N1])
    return features


def numerical(raw, fields):
    return raw.loc[:, list(fields)].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)


def preprocessing(raw, fields):
    f0 = BaselinePreprocessor().fit(raw).to_state()
    values = numerical(raw, fields)
    medians = values.median()
    if medians.isna().any():
        raise ValueError(f"Training columns have no observed values: {medians.index[medians.isna()].tolist()}")
    filled = values.fillna(medians)
    return {"f0": f0, "external": list(fields), "medians": medians.to_dict(), "means": filled.mean().to_dict(),
            "scales": filled.std(ddof=0).replace(0, 1).to_dict()}


def transform(raw, state):
    fields = state["external"]
    values = numerical(raw, fields)
    median, mean, scale = [pd.Series(state[name], index=fields, dtype=float)
                           for name in ("medians", "means", "scales")]
    if not np.isfinite(np.asarray([median, mean, scale])).all() or scale.le(0).any():
        raise ValueError("Invalid preprocessing state")
    f0 = BaselinePreprocessor.from_state(state["f0"]).transform(raw)
    return pd.concat([f0, (values.fillna(median) - mean) / scale], axis=1, verify_integrity=True)


def fit(raw, rows, fields, weights, control_state):
    start = perf_counter()
    state = preprocessing(raw, fields)
    if state["f0"] != control_state:
        raise ValueError("F0 preprocessing does not reproduce L2 on the same training fold")
    x = transform(raw, state)
    with catch_warnings(), threadpool_limits(limits=2):
        simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(**PARAMS).fit(x, rows["y"].to_numpy(), sample_weight=weights)
    if list(model.classes_) != [0, 1]:
        raise ValueError("Invalid fitted classes")
    return model, state, perf_counter() - start


def predict(raw, model, state):
    start = perf_counter()
    x = transform(raw, state)
    if list(model.feature_names_in_) != x.columns.tolist():
        raise ValueError("Frozen encoded feature order changed")
    with threadpool_limits(limits=2):
        p = model.predict_proba(x)[:, 1]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid weighted logistic output")
    return p, x, perf_counter() - start


def save(folder, model, state, arm, rows, norm, seconds, rules):
    folder.mkdir(parents=True)
    joblib.dump(model, folder / "model.joblib")
    write_json(folder / "preprocessor.json", state)
    write_json(folder / "manifest.json", {
        "status": "exploratory_offline_not_cleared_for_upload", "arm": arm, "point_in_time": False,
        "params": PARAMS, "seed": SEED, "feature_columns": [*F0_FEATURES, *state["external"]],
        "encoded_columns": model.feature_names_in_.tolist(), "rules": rules, "fit_seconds": seconds,
        "scikit_learn": sklearn.__version__, "iterations": int(model.n_iter_[0]),
        "training_start": rows["date"].min().date().isoformat(), "training_end": rows["date"].max().date().isoformat(),
        "training_rows": len(rows), "return_weight_mean_magnitude": norm,
        "sha256": {n: digest(folder / n) for n in ("model.joblib", "preprocessor.json")},
    })


def matched_pairs(feature_arms):
    pairs = [(f"{arm}-{rule}", f"L2-{rule}") for arm in feature_arms for rule in ("A", "B")]
    if N2 in feature_arms:
        pairs.extend((f"{N2}-{rule}", f"{N1}-{rule}") for rule in ("A", "B"))
    return pairs


def bootstrap(daily, pairs):
    components = ("score_sum", "market_sum", "selection_sum")
    full = daily.pivot(index=["fold", "date"], columns="arm", values=[*components, "n"])
    if full.isna().any().any() or not full["n"].eq(full["n"]["L2-B"], axis=0).all().all():
        raise ValueError("Paired bootstrap requires identical evaluation dates and row counts")
    draws_by_year = {}
    rng = np.random.default_rng(SEED)
    for fold in FOLDS:
        n = full["n"].loc[fold.name, "L2-B"].to_numpy()
        size = len(n)
        start = rng.integers(size, size=(DRAWS, (size + BLOCK_DAYS - 1) // BLOCK_DAYS))
        draws_by_year[fold.name] = (n, ((start[..., None] + np.arange(BLOCK_DAYS)) % size)
                                    .reshape(DRAWS, -1)[:, :size])
    rows = []
    for arm, control in pairs:
        for name in components:
            point, draws = [], []
            for year, (n, index) in draws_by_year.items():
                difference = (full[name][arm] - full[name][control]).loc[year].to_numpy()
                point.append(difference.sum() / n.sum())
                draws.append(difference[index].sum(axis=1) / n[index].sum(axis=1))
                rows.append((arm, control, name, year, point[-1], *np.quantile(draws[-1], [.025, .975])))
            rows.append((arm, control, name, "equal_year", np.mean(point),
                         *np.quantile(np.mean(draws, axis=0), [.025, .975])))
    return pd.DataFrame(rows, columns=["arm", "control", "component", "period", "delta", "low_95", "high_95"])


def verify_control(archive, old, rules, market, targets, f0):
    verified = []
    for fold in FOLDS:
        _, valid = split_market(market, targets, fold)
        raw = join_f0(valid, f0, include_label=False)
        for name, rule in rules.items():
            returns = realized_returns(valid)
            p, yhat = archived_arm(archive, name, fold.name, valid, returns)
            np.testing.assert_array_equal(yhat, decide(p, raw, rule))
            metrics, _, _ = score_arm(fold.name, name, valid, returns, p, yhat)
            np.testing.assert_allclose(metrics["official_score"], old.loc[(fold.name, name), "official_score"],
                                       rtol=0, atol=1e-14)
            verified.append(metrics)
    return verified


def load_controls():
    archive = pd.read_csv(L2 / "validation_predictions.csv", dtype={"stock_id": str, "fold": str},
                          parse_dates=["date"]).rename(columns={"score": "p_up"})
    old = pd.read_csv(L2 / "fold_metrics.csv", dtype={"fold": str}).set_index(["fold", "arm"])
    return archive, old


def historical(matrix, output):
    if output.exists():
        raise FileExistsError(output)
    all_features = read_features(matrix)
    rules = recipe()
    targets, universe, market, f0 = load_history()
    archive, old = load_controls()
    verify_control(archive, old, rules, market, targets, f0)
    # Check the entire protocol before the first model fit. A blocked N2 arm leaves N1 executable.
    usable, blocked = {}, {}
    splits = {fold.name: split_market(market, targets, fold) for fold in FOLDS}
    for arm, features in all_features.items():
        try:
            for train, valid in splits.values():
                for rows in (train, valid):
                    matched = join_features(rows[KEYS], features, ARMS[arm])
                    for field in ARMS[arm]:
                        if not matched[field].notna().any():
                            raise ValueError(f"{field} has no observed values in the required period")
            usable[arm] = features
        except ValueError as error:
            blocked[arm] = str(error)
    if N1 not in usable:
        raise ValueError(f"N1 coverage is insufficient for full-protocol modeling: {blocked}")
    predictions, daily, metrics, timings, coefficients, contributions, all_weights = [], [], [], [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mops-history-", dir=output.parent) as temp:
        stage = Path(temp) / "history"
        stage.mkdir()
        for fold in FOLDS:
            train, valid = splits[fold.name]
            if set(train["stock_id"]) != set(universe) or len(set(valid["stock_id"])) != 50:
                raise ValueError("MOPS protocol requires the full official stock universes")
            if train["date"].max() >= valid["date"].min() or train["date"].max().year >= 2026:
                raise ValueError("MOPS temporal split violation")
            raw_train, raw_valid = (join_f0(rows, f0, include_label=False) for rows in (train, valid))
            weights, norm = return_weights(train)
            all_weights.append(train[KEYS].assign(fold=fold.name, sample_weight=weights))
            returns = realized_returns(valid)
            scored = {name: archived_arm(archive, name, fold.name, valid, returns) for name in rules}
            for arm, frame in usable.items():
                fields = ARMS[arm]
                a = join_features(raw_train, frame, fields)
                b = join_features(raw_valid, frame, fields)
                frozen = read_json(L2 / "models" / fold.name / "preprocessor.json")
                model, state, fit_seconds = fit(a, train, fields, weights, frozen)
                prob, x, predict_seconds = predict(b, model, state)
                save(stage / "models" / arm / fold.name, model, state, arm, train, norm, fit_seconds, rules)
                timings.append(dict(arm=arm, fold=fold.name, fit_seconds=fit_seconds, inference_seconds=predict_seconds,
                                    iterations=int(model.n_iter_[0]), converged=True, training_rows=len(train),
                                    evaluation_rows=len(valid)))
                weights_fit = pd.Series(model.coef_[0], index=x.columns).loc[list(fields)]
                signals = x[list(fields)].mul(weights_fit)
                for name in fields:
                    coefficients.append(dict(arm=arm, fold=fold.name, field=name, coefficient=weights_fit[name],
                                             train_missing=a[name].isna().mean(), eval_missing=b[name].isna().mean(),
                                             mean_logit=signals[name].mean(), mean_absolute_logit=signals[name].abs().mean()))
                contributions.append(valid[KEYS].assign(arm=arm, fold=fold.name,
                                     frequency_logit=signals[list(FREQUENCY)].sum(axis=1),
                                     sentiment_logit=signals.reindex(columns=SENTIMENT, fill_value=0).sum(axis=1)))
                for rule in ("A", "B"):
                    scored[f"{arm}-{rule}"] = prob, decide(prob, b, rules[f"L2-{rule}"])
            for name, (p, yhat) in scored.items():
                row, pred, day = score_arm(fold.name, name, valid, returns, p, np.asarray(yhat, dtype=int))
                metrics.append({**row, "direction_auc": roc_auc_score(valid["y"], p)})
                predictions.append(pred.rename(columns={"p_up": "weighted_score"}))
                daily.append(day)
            print(f"{fold.name} trained {len(usable)} MOPS representations on {len(train)} rows", flush=True)
        folds = pd.DataFrame(metrics)
        days = pd.concat(daily, ignore_index=True)
        days["month"] = days["date"].dt.strftime("%Y-%m")
        days["block"] = days["fold"] + "-B" + ((days["date"].dt.month - 1) // 4 + 1).astype(str)
        blocks = periods(days, "block")
        avg = folds.groupby("arm", sort=True).mean(numeric_only=True).reset_index()
        worst = blocks.loc[blocks.groupby("arm")["official_score"].idxmin(), ["arm", "block", "official_score"]]
        avg = avg.merge(worst.rename(columns={"official_score": "worst_four_month_score"}), on="arm")
        pred = pd.concat(predictions, ignore_index=True)
        pooled = []
        for arm, group in pred.groupby("arm"):
            score = float(group["contribution"].mean())
            calendar = days.loc[days["arm"].eq(arm)]
            pooled.append({"arm": arm, "official_score": score, "n": len(group),
                           "accuracy": group["predicted_y"].eq(group["actual_up"]).mean(),
                           "predicted_up_rate": group["predicted_y"].mean(),
                           "direction_auc": roc_auc_score(group["actual_up"], group["weighted_score"]),
                           "market_direction": calendar["market_sum"].sum() / len(group),
                           "stock_selection": calendar["selection_sum"].sum() / len(group),
                           "within_date_spearman": calendar["spearman"].mean()})
        tables = {"fold_metrics": folds, "equal_year_metrics": avg, "pooled_metrics": pd.DataFrame(pooled),
                  "daily_scores": days, "monthly_scores": periods(days, "month"), "four_month_scores": blocks,
                  "paired_intervals": bootstrap(days, matched_pairs(usable)), "runtime": pd.DataFrame(timings),
                  "coefficients": pd.DataFrame(coefficients), "block_logit": pd.concat(contributions, ignore_index=True),
                  "validation_predictions": pred}
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        for arm in avg["arm"]:
            np.testing.assert_allclose(
                cv_score(folds.loc[folds["arm"].eq(arm)].set_index("fold")["official_score"].to_dict()),
                avg.loc[avg["arm"].eq(arm), "official_score"].item(), rtol=0, atol=1e-15)
        pd.concat(all_weights, ignore_index=True).to_csv(stage / "fold_training_weights.csv.gz", index=False)
        write_json(stage / "summary.json", {
            "arms": list(usable), "blocked": blocked, "rules": rules, "config": PARAMS,
            "historical_models": len(usable) * len(FOLDS), "phase1_predefined_rule": "B", "point_in_time": False,
            "seed": SEED, "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "feature_hashes": {arm: digest(matrix / TABLES[arm]) for arm in usable},
            "code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
                *sorted(HERE.glob("*.py")), HERE.parent / "n2_mops/sentiment.py",
                HERE.parent / "n2_mops/requirements_nlp.txt", ROOT / "uv.lock")},
            "bootstrap": {"block_days": BLOCK_DAYS, "draws": DRAWS},
        })
        stage.rename(output)


def phase1_inputs():
    ids, universe = load_metadata(ROOT / "data")
    stocks, dates = load_submission_template(TEMPLATE, ids)
    if len(dates) != 84 or min(dates) <= HOLDOUT.eval_end:
        raise ValueError("Unexpected official Phase 1 schedule")
    return ids, universe, stocks, dates


def outcome_prices(stocks, dates, universe):
    """Return local adjusted prices only. The 2026 update labels are discarded."""
    later_path = ROOT / "updated_data_7_Nov/data"
    if not later_path.is_dir():
        return None
    original = load_market(ROOT / "data")
    later = load_updated_market(later_path, universe)
    if later["date"].min() <= original["date"].max():
        raise ValueError("Updated price source overlaps original market data")
    fields = [*KEYS, OPEN, CLOSE]
    selected = pd.concat([original[fields], later[fields]], ignore_index=True)
    selected = selected.loc[selected["stock_id"].isin(stocks) & selected["date"].isin(pd.to_datetime(dates))]
    validate_keys(selected)
    values = selected[[OPEN, CLOSE]].to_numpy()
    if len(selected) != 4200 or not np.isfinite(values).all() or (values <= 0).any():
        return None
    return selected.assign(y=selected[CLOSE].gt(selected[OPEN]).astype(int)).reset_index(drop=True)


def phase_metrics(prices, predictions, arm):
    validate_keys(predictions)
    joined = prices[KEYS].merge(predictions, on=KEYS, how="left", validate="one_to_one", sort=False)
    if len(predictions) != len(joined) or joined[["weighted_score", "predicted_y"]].isna().any().any():
        raise ValueError(f"Incorrect local evaluation keys: {arm}")
    p = joined["weighted_score"].to_numpy()
    decision = joined["predicted_y"].astype(int).to_numpy()
    metrics, _, daily = score_arm("phase1", arm, prices, realized_returns(prices), p, decision)
    metrics["direction_auc"] = roc_auc_score(prices["y"], p)
    return metrics, daily


def saved_l2_phase1(prices, ids, stocks, dates):
    reference = pd.read_csv(L2_PHASE1 / "phase1_predictions.csv", dtype={"stock_id": str}, parse_dates=["date"])
    manifest = read_json(L2_PHASE1 / "export_manifest.json")
    actual = ROOT / manifest["submission"]
    if digest(actual) != manifest["submission_sha256"]:
        raise ValueError("Saved L2-B submission differs from export hash")
    from shared.submission import build_submission

    expected = build_submission(reference, TEMPLATE, ids)
    saved = pd.read_csv(actual, dtype={"id": str})
    pd.testing.assert_frame_equal(expected, saved)
    if list(saved.columns) != ["id", *dates] or saved["id"].tolist() != stocks:
        raise ValueError("Archived L2-B CSV differs from current official Phase 1 layout")
    score, daily = phase_metrics(prices, reference, "L2-B")
    return score, daily


def baseline_replay():
    rules = recipe()
    targets, _, market, f0 = load_history()
    controls, old = load_controls()
    results = verify_control(controls, old, rules, market, targets, f0)
    ids, universe, stocks, dates = phase1_inputs()
    prices = outcome_prices(stocks, dates, universe)
    score = None
    if prices is not None:
        score, _ = saved_l2_phase1(prices, ids, stocks, dates)
    result = {"validated_fold_scores": results, "local_phase1": score,
              "recorded_rounded_server_score": 0.000659, "server_receipt_verified": False,
              "score_matches_reported_to_six_decimals": None if score is None else
              round(score["official_score"], 6) == 0.000659}
    write_json(HERE / "outputs" / "L2_SCORER_REGRESSION.json", result)
    print(f"Verified six archived L2 fold scores; L2-B local Phase 1: {score['official_score'] if score else 'unavailable'}")


def restore_predictions(folder, raw, rules):
    manifest = read_json(folder / "manifest.json")
    if manifest["training_end"] != HOLDOUT.train_end or manifest["rules"] != rules:
        raise ValueError("Frozen MOPS candidate has the wrong cutoff or threshold")
    for name, expected in manifest["sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Frozen candidate file changed: {name}")
    model = joblib.load(folder / "model.joblib")
    state = read_json(folder / "preprocessor.json")
    p, x, seconds = predict(raw, model, state)
    if list(x.columns) != manifest["encoded_columns"] or len(p) != 4200:
        raise ValueError("Unexpected Phase 1 encoded matrix or length")
    return raw[KEYS].assign(weighted_score=p, predicted_y=decide(p, raw, rules["L2-B"])), seconds


def phase1(matrix, history, output, submission_dir):
    if output.exists():
        raise FileExistsError(output)
    evidence = read_json(history / "summary.json")
    rules = recipe()
    if evidence["rules"] != rules or evidence["phase1_predefined_rule"] != "B":
        raise ValueError("Historical evaluation must precede fixed B refits")
    all_features = read_features(matrix)
    arms = evidence["arms"]
    for arm in arms:
        if digest(matrix / TABLES[arm]) != evidence["feature_hashes"][arm]:
            raise ValueError("Frozen feature matrix changed after historical validation")
    files = {arm: submission_dir / f"zhenci_{arm.lower().replace('-', '_')}_b_exploratory_phase1.csv" for arm in arms}
    if any(path.exists() for path in files.values()):
        raise FileExistsError("Use a new submission directory for replay")
    ids, universe, stocks, dates = phase1_inputs()
    _, _, market, f0 = load_history()
    train = market.loc[market["date"].between("2020-01-01", HOLDOUT.train_end)].reset_index(drop=True)
    if (set(train["stock_id"]) != set(universe) or train["date"].max() != pd.Timestamp(HOLDOUT.train_end)):
        raise ValueError("Final fit must use all official training stocks through December 31, 2025 only")
    raw_train = join_f0(train, f0, include_label=False)
    raw_phase1 = require_template_features(load_f0_dataset(RAW_F0), stocks, dates)
    weights, norm = return_weights(train)
    reference = read_json(L2_PHASE1 / "artifact" / "preprocessor.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    submission_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mops-phase1-", dir=output.parent) as tmp:
        staged = Path(tmp) / "phase1"
        staged.mkdir()
        all_results, archive = {}, {}
        for arm in arms:
            folder = staged / "models" / arm
            fields = ARMS[arm]
            tr = join_features(raw_train, all_features[arm], fields)
            ev = join_features(raw_phase1, all_features[arm], fields)
            model, state, fit_seconds = fit(tr, train, fields, weights, reference)
            save(folder, model, state, f"{arm}-B", train, norm, fit_seconds, rules)
            predictions, seconds = restore_predictions(folder, ev, rules)
            csv = write_submission(predictions, TEMPLATE, staged / files[arm].name, ids)
            restored = pd.read_csv(csv, dtype={"id": str})
            if (list(restored.columns) != ["id", *dates] or restored["id"].tolist() != stocks
                    or not np.array_equal(restored[dates].to_numpy().ravel(), predictions["predicted_y"])):
                raise ValueError("Phase 1 candidate CSV failed template round-trip")
            predictions.to_csv(staged / f"{arm}_predictions.csv", index=False)
            all_results[arm] = predictions
            archive[arm] = {"fit_seconds": fit_seconds, "inference_seconds": seconds, "rows": len(predictions),
                            "up": int(predictions["predicted_y"].sum()), "sha256": digest(csv), "csv": str(files[arm])}
        # Access the Phase 1 realized outcomes after saving both frozen models and predictions.
        prices = outcome_prices(stocks, dates, universe)
        if prices is not None:
            baseline, days = saved_l2_phase1(prices, ids, stocks, dates)
            metrics, daily = [baseline], [days]
            for arm, result in all_results.items():
                metric, days = phase_metrics(prices, result, f"{arm}-B")
                metric["delta_vs_l2_b"] = metric["official_score"] - baseline["official_score"]
                metrics.append(metric)
                daily.append(days)
            if N2 in all_results:
                metrics[-1]["delta_vs_n1_b"] = metrics[-1]["official_score"] - metrics[-2]["official_score"]
            pd.DataFrame(metrics).to_csv(staged / "phase1_metrics.csv", index=False)
            pd.concat(daily, ignore_index=True).to_csv(staged / "phase1_daily_scores.csv", index=False)
        write_json(staged / "manifest.json", {
            "status": "exploratory_offline_not_cleared_for_upload", "candidate_rule": "B",
            "history_sha256": digest(history / "summary.json"), "feature_hashes": evidence["feature_hashes"],
            "updated_f0_sha256": digest(RAW_F0), "template_sha256": digest(TEMPLATE), "outcomes_available": prices is not None,
            "outcome_sources": ["data/market", "updated_data_7_Nov/data/market"] if prices is not None else [],
            "arms": archive})
        written = []
        try:
            for arm, path in files.items():
                with path.open("xb") as file:
                    written.append(path)
                    file.write((staged / path.name).read_bytes())
            staged.rename(output)
        except BaseException:
            for path in written:
                path.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("baseline-replay", "historical", "phase1"))
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--history", type=Path, default=RESULTS / "history")
    parser.add_argument("--phase1", type=Path, default=RESULTS / "phase1")
    parser.add_argument("--submissions", type=Path, default=ROOT / "submissions")
    args = parser.parse_args()
    if args.command == "baseline-replay":
        baseline_replay()
    elif args.command == "historical":
        historical(args.matrix, args.history)
    else:
        phase1(args.matrix, args.history, args.phase1, args.submissions)
