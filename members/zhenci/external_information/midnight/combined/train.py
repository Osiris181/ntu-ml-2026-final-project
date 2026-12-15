"""Fit NM1/NM2 once per historical fold, then freeze one final fit per arm."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (ARMS, DEFAULT_TRAIN, M1, M1_LOCAL, MATCHES, N1, N2, NEW, ROOT, artifact_path,
                    join_blocks, mops_matrices)
from experiment import (L2, L2_PHASE1, RESULTS, archived_arm, bootstrap, decide, digest, fit, load_controls,
                        load_history, predict, read_json, recipe, realized_returns, return_weights, save, score_arm, write_json)
from retrospective_features import historical_features
from build_mops import FREQUENCY, SENTIMENT
from retrospective_features import EXTRA
from shared.evaluation import cv_score
from shared.splits import FOLDS, split_market
from members.zhenci.logistic_regression.l1.analysis import periods
from members.zhenci.xgboost.e1.train_e1 import join_f0


def predictions(path):
    frame = pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])
    return frame.rename(columns={"weighted_score": "p_up"} if "weighted_score" in frame else {"score": "p_up"})


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    rules = recipe()
    targets, universe, market, f0 = load_history()
    tx, tx_hashes = historical_features()
    mops, mops_hashes = mops_matrices()
    try:
        old_tx = pd.read_csv(M1_LOCAL / "experiment_history/historical_feature_provenance.csv", parse_dates=["date"])
        pd.testing.assert_frame_equal(tx[old_tx.columns], old_tx, check_dtype=False, rtol=1e-14, atol=1e-16)
        tx_check = "matched archived TX values"
    except (FileNotFoundError, PermissionError):
        tx_check = "rebuilt from the original audited selection and exact TX raw-record hashes"
    l2, archived_scores = load_controls()
    try:
        m1 = predictions(M1_LOCAL / "experiment_history/validation_predictions.csv")
    except (PermissionError, FileNotFoundError):
        m1 = None
    try:
        read_json(artifact_path(M1, output) / "manifest.json")
        reproduce_final_m1 = False
    except (PermissionError, FileNotFoundError):
        reproduce_final_m1 = True
    mops_predictions = predictions(RESULTS / "history/validation_predictions.csv")
    metrics, pred, daily, timing, coefs, logit = [], [], [], [], [], []
    for fold in FOLDS:
        train, valid = split_market(market, targets, fold)
        if set(train["stock_id"]) != set(universe) or train["date"].max() >= valid["date"].min():
            raise ValueError("Original fold or universe mismatch")
        raw_train, raw_valid = (join_f0(rows, f0, include_label=False) for rows in (train, valid))
        weights, norm = return_weights(train)
        returns = realized_returns(valid)
        scored = {}
        for name, control in (("L2", l2), (M1, m1), (N1, mops_predictions), (N2, mops_predictions)):
            if control is None:
                continue
            for s in ("A", "B"):
                arm = f"{name}-{s}"
                scored[arm] = archived_arm(control, arm, fold.name, valid, returns)
        fits = (*NEW, *((M1,) if m1 is None else ()))
        for arm in fits:
            fit_raw = join_blocks(raw_train, arm, tx, mops)
            eval_raw = join_blocks(raw_valid, arm, tx, mops)
            model, state, fit_seconds = fit(fit_raw, train, ARMS[arm], weights,
                                            read_json(L2 / "models" / fold.name / "preprocessor.json"))
            p, encoded, inference_seconds = predict(eval_raw, model, state)
            timing.append(dict(arm=arm, fold=fold.name, fit_seconds=fit_seconds,
                               inference_seconds=inference_seconds, iterations=int(model.n_iter_[0])))
            save(output / "fold_models" / arm / fold.name, model, state, arm, train, norm, fit_seconds, rules)
            contributions = encoded[list(ARMS[arm])].mul(pd.Series(model.coef_[0], index=encoded.columns))
            for feature in ARMS[arm]:
                coefs.append(dict(arm=arm, fold=fold.name, feature=feature,
                                  coefficient=model.coef_[0][encoded.columns.get_loc(feature)],
                                  train_missing_rate=fit_raw[feature].isna().mean(),
                                  eval_missing_rate=eval_raw[feature].isna().mean(),
                                  mean_abs_logit=contributions[feature].abs().mean()))
            logit.append(valid[["stock_id", "date"]].assign(arm=arm, fold=fold.name, **{
                f"{name}_logit": contributions.reindex(columns=cols, fill_value=0).sum(axis=1)
                for name, cols in (("tx", EXTRA), ("frequency", FREQUENCY), ("sentiment", SENTIMENT))}))
            for s in ("A", "B"):
                scored[f"{arm}-{s}"] = p, decide(p, eval_raw, rules[f"L2-{s}"])
        for arm, (p, yhat) in scored.items():
            np.testing.assert_array_equal(yhat, decide(p, raw_valid, rules[f"L2-{arm[-1]}"]))
            record, rows, days = score_arm(fold.name, arm, valid, returns, p, yhat.astype(int))
            if arm.startswith("L2-"):
                np.testing.assert_allclose(record["official_score"], archived_scores.loc[(fold.name, arm), "official_score"],
                                           rtol=0, atol=1e-14)
            metrics.append({**record, "direction_auc": roc_auc_score(valid["y"], p)})
            pred.append(rows)
            daily.append(days)
        print(f"{fold.name}: completed {len(fits)} fits with {len(valid):,} matched evaluation keys", flush=True)
    folds = pd.DataFrame(metrics)
    days = pd.concat(daily, ignore_index=True)
    days["month"] = days["date"].dt.strftime("%Y-%m")
    days["block"] = days["fold"] + "-B" + ((days["date"].dt.month - 1) // 4 + 1).astype(str)
    blocks = periods(days, "block")
    worst = blocks.loc[blocks.groupby("arm")["official_score"].idxmin()].rename(columns={"official_score": "worst_four_month"})
    means = folds.groupby("arm", as_index=False).mean(numeric_only=True).merge(worst[["arm", "block", "worst_four_month"]], on="arm")
    if m1 is None:
        prior = {"M1-Lag-A": .00070096, "M1-Lag-B": .00063678}
        for arm, value in prior.items():
            np.testing.assert_allclose(cv_score(folds.loc[folds.arm.eq(arm)].set_index("fold")["official_score"].to_dict()),
                                       value, atol=5e-9, rtol=0)
    pairs = [(f"{x}-{s}", f"{y}-{s}") for x, matches in MATCHES.items() for y in matches for s in ("A", "B")]
    for name, frame in {
        "fold_metrics": folds, "equal_year_metrics": means, "daily_scores": days,
        "monthly_scores": periods(days, "month"), "four_month_scores": blocks, "paired_uncertainty": bootstrap(days, pairs),
        "coefficients": pd.DataFrame(coefs), "runtime": pd.DataFrame(timing),
        "block_logit": pd.concat(logit), "validation_predictions": pd.concat(pred),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    # L2's archived loading routine already restricts market to 2020–2025.
    if market["date"].max() != pd.Timestamp("2025-12-31"):
        raise ValueError("Unexpected final freezing cutoff")
    train = join_f0(market, f0, include_label=False)
    market[["stock_id", "date"]].to_csv(output / "training_keys.csv", index=False)
    weights, norm = return_weights(market)
    control = read_json(L2_PHASE1 / "artifact" / "preprocessor.json")
    for arm in (*NEW, *((M1,) if reproduce_final_m1 else ())):
        model, state, seconds = fit(join_blocks(train, arm, tx, mops), market, ARMS[arm], weights, control)
        save(output / "models" / arm, model, state, f"{arm}-B", market, norm, seconds, rules)
    write_json(output / "manifest.json", {
        "training_through": "2025-12-31", "arm_features": {k: list(v) for k, v in ARMS.items()},
        "m1_historical_regenerated": m1 is None, "m1_frozen_regenerated": reproduce_final_m1,
        "m1_feature_verification": tx_check, "historical_tx_archives": tx_hashes,
        "mops_features": mops_hashes, "training_keys_sha256": digest(output / "training_keys.csv"),
        "dependency_lock_sha256": digest(ROOT / "uv.lock"), "rules": rules, "status": "offline_exploratory",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRAIN)
    run(parser.parse_args().output)
