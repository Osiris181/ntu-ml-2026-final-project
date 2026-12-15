"""Reconcile frozen November predictions and diagnose realized return contributions."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from common import (BASE, COMBINED, EN1, GLOBAL_FILE, LATEST, LOCAL, MIDNIGHT, REPLAY, ROOT,
                    align, daily_score, digest, frame, read_frozen, read_json, replay_frames,
                    replay_scopes, return_values, save_json)
from shared.data_loader import KEYS, load_global, load_metadata
from shared.evaluation import CLOSE, OPEN
from shared.features import GLOBAL_MAX_AGE_DAYS, GLOBAL_SERIES, build_f0_dataset
from shared.submission import load_submission_template
from shared.updated_features import load_updated_market


def previous_prices(market):
    prices = market[[*KEYS, OPEN, CLOSE]].sort_values(KEYS)
    grouped = prices.groupby("stock_id")
    prior = grouped[["date", OPEN, CLOSE]].shift().rename(columns={"date": "price_t1", OPEN: "prior_open", CLOSE: "prior_close"})
    return prices.join(prior)


def external_blocks(raw, previous, compare):
    # The earlier standalone scripts name their local module `common`. Load the
    # specific implementation by file path to avoid shadowing this module.
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("archived_combined_common", MIDNIGHT / "combined/common.py")
    implementation = module_from_spec(spec)
    spec.loader.exec_module(implementation)
    tx, mops = frame(REPLAY / "tx.csv"), frame(REPLAY / "mops.csv")
    cutoff = tx.date.dt.tz_localize("Asia/Taipei").dt.tz_convert("UTC")
    tx_available = tx[implementation.EXTRA[-1]].eq(0)
    if (not tx.loc[tx_available, "source_trade_date"].eq(tx.date.map(previous)).all()
            or not pd.to_datetime(tx.loc[tx_available, "session_end_utc"], utc=True).lt(cutoff[tx_available]).all()
            or not pd.to_datetime(tx.cutoff_utc, utc=True).equals(cutoff)):
        raise ValueError("Frozen futures dates or scheduled end disagree with midnight rule")
    rules = implementation.recipe()
    rows = []
    for name in implementation.ARMS:
        if name == "L2":
            continue
        arm = f"{name}-B"
        values = implementation.join_blocks(raw, name, tx, mops)
        frozen, manifest = implementation.frozen_score(name, values, implementation.DEFAULT_TRAIN, rules)
        expected = align(frozen, compare.loc[compare.arm.eq(arm)])
        np.testing.assert_allclose(frozen.weighted_score, expected.weighted_score, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(frozen.predicted_y, expected.predicted_y)
        if manifest != read_json(COMBINED / "phase2_predictions/manifest.json")["model_manifest_sha256"][name]:
            raise ValueError(f"Changes to matched model manifest for {arm}")
        folder = implementation.artifact_path(name, implementation.DEFAULT_TRAIN)
        state = read_json(folder / "preprocessor.json")
        state.setdefault("external", state.get("extra_columns"))
        model = joblib.load(folder / "model.joblib")
        _, x, _ = implementation.predict(values, model, state)
        terms = x.mul(model.coef_.ravel(), axis=1)
        logit = model.decision_function(x)
        np.testing.assert_allclose(terms.sum(axis=1) + model.intercept_.item(), logit, atol=1e-12, rtol=0)
        tau = np.where(raw.taiex_return.isna(), rules["L2-B"]["missing"],
                       np.where(raw.taiex_return.lt(0), rules["L2-B"]["negative"], rules["L2-B"]["nonnegative"]))
        base = raw[KEYS].assign(arm=arm, predicted_margin=frozen.weighted_score - tau, logit=logit)
        for block, prefix in (("futures", "tx_"), ("disclosure_counts", "mops_count_"), ("nlp", "mops_mean_")):
            fields = [c for c in state["external"] if c.startswith(prefix)]
            if block == "disclosure_counts":
                fields += [c for c in state["external"] if c.startswith("mops_missing_")]
            if block == "nlp":
                fields += [c for c in state["external"] if c.startswith("mops_sentiment_")]
            if not fields:
                continue
            term = terms[fields].sum(axis=1)
            row = base.assign(block=block, block_logit=term, abs_block_logit=term.abs(),
                              raw_missing_cells=values[fields].isna().sum(axis=1), fields=len(fields),
                              up_without_block=expit(logit - term) > tau, up_with_block=frozen.predicted_y)
            rows.append(row)
    joined = pd.concat(rows)
    return joined.groupby(["date", "arm", "block"]).agg(
        rows=("stock_id", "size"), fields=("fields", "first"), missing_cells=("raw_missing_cells", "sum"),
        mean_margin=("predicted_margin", "mean"), mean_logit=("logit", "mean"),
        mean_block_logit=("block_logit", "mean"), mean_abs_block_logit=("abs_block_logit", "mean"),
        estimated_up_if_block_zero=("up_without_block", "mean"), actual_model_up=("up_with_block", "mean")).reset_index()


def input_audit(market, globals_, raw, keys, provenance, sessions):
    source = provenance.copy()
    for field in source.columns.difference(KEYS):
        source[field] = pd.to_datetime(source[field])
        if not source[field].dropna().lt(source.loc[source[field].notna(), "date"]).all():
            raise ValueError(f"Future information in archived provenance for {field}")
    rows = []
    for day, expected in keys.groupby("date"):
        t1 = market.loc[market.date.lt(day) & market.stock_id.isin(expected.stock_id)]
        t1 = t1.sort_values(["stock_id", "date"]).groupby("stock_id").tail(2)
        src = source.loc[source.date.eq(day)]
        t1_date = src.stock_id.map(t1.groupby("stock_id").date.max())
        t2 = src.stock_id.map(t1.groupby("stock_id").date.min())
        if not (src.stock_t1.equals(t1_date) and src.stock_t2.equals(t2)):
            raise ValueError("Stock source dates failed the historical slice check")
        one = raw.loc[raw.date.eq(day)]
        fields = {"date": day, "key_basis": expected.key_basis.unique().item(), "keys": len(one),
                  "f0_missing_cells": int(one.isna().sum().sum()), "prediction_rows_reproduced": len(one)}
        fields.update({"mops_sentiment_missing_keys_" + str(window): 50 - int(sessions.at[day, f"mops_sentiment_available_{window}d"])
                       for window in (1, 3, 5)})
        fields["tx_available"] = bool(sessions.at[day, "tx_available"])
        historical = market.loc[market.date.lt(day)]
        rebuilt = build_f0_dataset(pd.concat([historical, expected[KEYS]], ignore_index=True), globals_.loc[globals_.date.lt(day)])
        pd.testing.assert_frame_equal(one.reset_index(drop=True),
                                      align(one, rebuilt.loc[rebuilt.date.eq(day)]), atol=1e-12, rtol=1e-12)
        for name, symbol in GLOBAL_SERIES.items():
            levels = globals_.loc[globals_.date.lt(day) & globals_[symbol].notna()]
            latest = levels.date.max()
            age = (day - latest).days if pd.notna(latest) else None
            expected_source = latest if age is not None and age <= GLOBAL_MAX_AGE_DAYS else pd.NaT
            actual_source = src[symbol + "_source_date"]
            if not (actual_source.eq(expected_source).all() if pd.notna(expected_source) else actual_source.isna().all()):
                raise ValueError(f"Archived {symbol} source disagrees with frozen F0 policy")
            fields.update({name + "_latest_source": latest, name + "_age_days": age,
                           name + "_stale": age is None or age > GLOBAL_MAX_AGE_DAYS,
                           name + "_missing": int(one[name].isna().sum())})
        rows.append(fields)
    return pd.DataFrame(rows)


def saved_files(pred, outcomes, ids):
    results = []
    for path in sorted((ROOT / "submissions").glob("*.csv")):
        if not ("phase2_" in path.name or "2026-11-18" in path.name):
            continue
        stocks, dates = load_submission_template(path, ids)
        if len(dates) != 1:
            continue
        day = pd.Timestamp(dates[0])
        real = outcomes.loc[outcomes.date.eq(day)]
        if len(real) != len(stocks):
            continue
        arm = "L3-B" if "l3_b" in path.name else "E3" if "e3_taiex" in path.name else None
        calls = pd.read_csv(path, dtype={"id": str}).rename(columns={"id": "stock_id", dates[0]: "predicted_y"}).assign(date=day)
        archived = pred.loc[pred.date.eq(day) & pred.arm.eq(arm)]
        matches = int(align(calls, archived).predicted_y.eq(calls.predicted_y).sum()) if arm is not None else None
        results.append({"date": day, "arm": arm, "file": path.name, "sha256": digest(path),
                        "counted_upload_status": "unverified", "matching_replay_calls": matches,
                        **daily_score(real, calls)})
    return pd.DataFrame(results)


def main(output, update):
    if output.exists():
        raise FileExistsError(output)
    ids, universe = load_metadata(BASE)
    keys, raw, provenance = replay_frames()
    sources = align(keys, frame(REPLAY / "f0_provenance.csv"))
    sessions = frame(REPLAY / "session_coverage.csv").set_index("date")
    archive = {name: read_frozen(path) for name, path in {"EN1": EN1 / "phase2", "combined": COMBINED / "phase2_predictions"}.items()}
    (ens, em), (combined, cm) = archive.values()
    for name, sha in cm["input_hashes"].items():
        if digest(REPLAY / name) != sha:
            raise ValueError(f"Existing futures/MOPS replay input changed: {name}")
    a, b = (align(keys, tbl.loc[tbl.arm.eq("L2-B")]) for tbl in (ens, combined))
    np.testing.assert_array_equal(a.predicted_y, b.predicted_y)
    np.testing.assert_allclose(a.raw_score, b.weighted_score, atol=1e-14, rtol=0)
    pred = pd.concat([ens, combined.loc[~combined.arm.eq("L2-B")]], ignore_index=True)
    for name, group in pred.groupby("arm"):
        ordered = align(keys, group)
        if not ordered[["key_basis", "template_position"]].equals(keys[["key_basis", "template_position"]]):
            raise ValueError(f"{name} has mismatched template ordering")
    market, globals_ = load_updated_market(LATEST, universe), load_global(LATEST)
    audits = input_audit(market, globals_, raw, keys, sources, sessions)
    blocks = external_blocks(raw, sessions.previous_stock_date, combined)
    data = load_updated_market(update, universe) if update != LATEST else market
    latest_prices = previous_prices(data)
    coverage, outcomes, daily, differences = [], [], [], []
    scopes = replay_scopes()
    for day, day_keys in keys.groupby("date"):
        ds = day.date().isoformat()
        expected = day_keys[KEYS].reset_index(drop=True)
        one = expected.merge(latest_prices, on=KEYS, how="left", validate="one_to_one")
        eligible = np.isfinite(one[[OPEN, CLOSE]]) & one[[OPEN, CLOSE]].gt(0)
        count = int(eligible.all(axis=1).sum())
        complete = count == 50
        scope_names = [name for name, dates in scopes.items() if ds in dates]
        if scope_names and not complete:
            raise ValueError(f"Existing complete replay date missing outcomes: {ds}")
        if complete and not scope_names:
            if raw.loc[raw.date.eq(day)].isna().any().any():
                complete = False
            else:
                scope_names.append("additional_complete_date")
        coverage.append({"date": day, "key_basis": day_keys.key_basis.unique().item(), "valid_return_keys": count,
                         "scored": complete, "outcome_update": str(update), "counted_upload_status": "unverified",
                         "scope_membership": ";".join(scope_names),
                         "reason": "" if complete else "missing_outcomes" if count < 50 else "incomplete_f0"})
        if not complete:
            continue
        outcomes.append(one)
        r = return_values(one)
        prior = np.isfinite(one[["prior_open", "prior_close"]]).all(axis=1) & one[["prior_open", "prior_close"]].gt(0).all(axis=1)
        known = prior & one.price_t1.eq(pd.Timestamp(sessions.at[day, "previous_stock_date"]))
        f0 = align(expected, raw.loc[raw.date.eq(day)])
        np.testing.assert_allclose(f0.loc[known, "intraday_return_1d"],
                                   (one.prior_close / one.prior_open - 1)[known], rtol=0, atol=1e-12)
        context = {"actual_up_rate": (r > 0).mean(), "mean_intraday_return": r.mean(),
                   "median_intraday_return": np.median(r), "mean_abs_intraday_return": np.abs(r).mean(),
                   "previous_stock_sign_missing_keys": int((~known).sum()),
                   "previous_taiex_sign_missing_keys": int(f0.taiex_return.isna().sum()),
                   "adjusted_prior_close_keys": int(known.sum()),
                   "mean_overnight_gap": (one[OPEN] / one.prior_close - 1).where(known).mean(),
                   "mean_close_to_close_return": (one[CLOSE] / one.prior_close - 1).where(known).mean()}
        base = {"Always-Up": 1, "Always-Down": 0,
                "Previous-stock-direction": (known & one.prior_close.gt(one.prior_open)).astype(int),
                "Previous-TAIEX-direction": f0.taiex_return.gt(0).astype(int)}
        pairs = {name: align(expected, group).predicted_y for name, group in pred.loc[pred.date.eq(day)].groupby("arm")}
        for name, value in {**pairs, **base}.items():
            metrics = daily_score(one, expected.assign(predicted_y=value))
            for scope in scope_names:
                daily.append({"scope": scope, "date": day, "key_basis": day_keys.key_basis.unique().item(),
                              "arm": name, "arm_type": "learned" if name in pairs else "deterministic_baseline",
                              **context, **metrics})
            if name in pairs:
                for control in ("L2-B", "L3-B"):
                    old = pairs[control]
                    changed = value.ne(old).to_numpy()
                    difference = np.mean(2 * (value - old) * r)
                    differences.append({"date": day, "arm": name, "control": control,
                                        "changed_keys": int(changed.sum()), "score_delta": difference,
                                        "arm_changed_mean": np.mean((2 * value.to_numpy()[changed] - 1) * r[changed]) if changed.any() else np.nan,
                                        "control_changed_mean": np.mean((2 * old.to_numpy()[changed] - 1) * r[changed]) if changed.any() else np.nan})
    table = pd.DataFrame(daily).sort_values(["scope", "arm", "date"])
    table["cumulative_score"] = table.groupby(["scope", "arm"]).official_score.cumsum()
    summary = table.groupby(["scope", "arm", "arm_type"]).agg(
        dates=("date", "size"), official_score_sum=("official_score", "sum"),
        official_score_mean=("official_score", "mean"), positive_days=("official_score", lambda s: s.gt(0).sum()),
        worst_day=("official_score", "min"), market_direction_sum=("market_direction", "sum"),
        stock_selection_sum=("stock_selection", "sum"), predicted_up_rate=("predicted_up_rate", "mean")).reset_index()
    prices = pd.concat(outcomes, ignore_index=True)
    reconciled = saved_files(pred, prices, ids)
    output.mkdir(parents=True)
    for name, rows in {"daily": table, "summary": summary, "coverage": pd.DataFrame(coverage),
                       "disagreements": pd.DataFrame(differences), "external_block_diagnostics": blocks,
                       "input_audit": audits, "saved_submission_reconciliation": reconciled}.items():
        rows.to_csv(output / f"D0_{name}.csv", index=False)
    save_json(output / "D0_manifest.json", {"scopes": scopes, "f0_input_hashes": provenance,
              "f0_source_hash": digest(REPLAY / "f0_provenance.csv"), "old_ensemble_predictions": em["prediction_sha256"],
              "old_combined_predictions": cm["prediction_sha256"], "phase2_update": str(update),
              "raw_global_sha256": digest(LATEST / GLOBAL_FILE), "counted_upload_status": "unverified"})
    print(f"D0: {len(summary)} arm/scope rows and {len(reconciled)} saved files reconciled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOCAL / "diagnostics")
    parser.add_argument("--outcomes", type=Path, default=LATEST)
    args = parser.parse_args()
    main(args.output, args.outcomes)
