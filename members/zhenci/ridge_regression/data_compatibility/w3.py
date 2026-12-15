"""Audit the W3 stock-session fix and build isolated exploratory training inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit import (BASE, CACHE, COL, HERE, KEYS, NUMERIC_FEATURES, ROOT, STOCKS,
                   UPDATES, build_f0_dataset, clean_stock, comparisons, intraday, read_finmind)
from w3_import import fix_sessions, outcomes
from members.zhenci.ridge_regression.l3.export_phase2 import ARTIFACT, frozen_recipe, predict
from members.zhenci.logistic_regression.l1.model import digest
from shared.data_loader import MARKET_COLUMNS, load_global, load_market, load_metadata
from shared.evaluation import CLOSE, OPEN, evaluate_predictions
from shared.updated_features import combine_feature_history, load_updated_market

VINTAGE = ROOT / "updated_data_29_nov/data"
EN1 = ROOT / "members/zhenci/ensemble/en1/local"
REPLAY = ROOT / "members/zhenci/external_information/midnight/n1_mops/local/phase2_replay/inputs"
AUDIT = HERE / "local/w3_audit"
TRAINING = HERE / "local/w3_training"
DATE_END = {"may": "2026-05-31", "october": "2026-10-31"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    return pd.read_csv(path, dtype={"stock_id": str, "id": str}, parse_dates=["date"])


def input_hashes(original, latest):
    result = {}
    for folder in (original, latest):
        for path in [*sorted((folder / "market").glob("*.csv")), folder / "global/global_data.csv"]:
            result[path.relative_to(ROOT).as_posix()] = digest(path)
    for path in (BASE / "info.json", ROOT / "shared/features.py", ROOT / "shared/updated_features.py",
                 HERE / "w3_import.py", HERE / "w3.py"):
        result[path.relative_to(ROOT).as_posix()] = digest(path)
    return result


def aligned(keys, values):
    out = keys[KEYS].merge(values, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not out.pop("_merge").eq("both").all():
        raise ValueError("Missing comparison stock-date key")
    return out


def check_seam(stock, later, folder):
    rows = []
    keys = ("2026-08-31", "2026-09-01")
    for sid in STOCKS:
        feed = read_finmind(folder, f"{sid}_price_2026.json").rename(columns={"open": "native_open", "close": "native_close"})
        if feed.empty:
            raise ValueError("Missing bounded source used for the cross-bundle adjustment check")
        feed = feed.set_index("date")
        for day, data in zip(keys, (stock, later)):
            matches = data.loc[data.stock_id.eq(sid) & data.date.eq(day)]
            source = feed.loc[pd.Timestamp(day)]
            rows.append((sid, day, matches[OPEN].item() / source.native_open, matches[CLOSE].item() / source.native_close))
    values = pd.DataFrame(rows, columns=["stock_id", "date", "open_factor", "close_factor"])
    for _, group in values.groupby("stock_id"):
        np.testing.assert_allclose(group[["open_factor", "close_factor"]], group.open_factor.iloc[0], atol=1e-10, rtol=1e-9)
    return values


def indicators(market):
    ordered = market.sort_values(KEYS)
    close = ordered.groupby("stock_id")[CLOSE]
    last = close.shift()
    change = ordered[CLOSE] - last
    true_range = pd.concat([ordered[COL["high"]] - ordered[COL["low"]], (ordered[COL["high"]] - last).abs(),
                            (ordered[COL["low"]] - last).abs()], axis=1).max(axis=1)

    def wilder(x):
        return x.groupby(ordered.stock_id).transform(lambda s: s.ewm(alpha=1/14, adjust=False).mean())

    def ema(x, n):
        return x.groupby(ordered.stock_id).transform(lambda s: s.ewm(span=n, adjust=False).mean())

    middle = close.transform(lambda s: s.rolling(5).mean())
    width = 2 * close.transform(lambda s: s.rolling(5).std(ddof=0))
    macd = ema(ordered[CLOSE], 12) - ema(ordered[CLOSE], 26)
    candidates = {"SMA30": ("SMA", close.transform(lambda s: s.rolling(30).mean())),
                  "BB5_mid": ("BBANDS_mid", middle), "BB5_upper": ("BBANDS_upper", middle + width),
                  "BB5_lower": ("BBANDS_lower", middle - width),
                  "RSI14": ("RSI", 100 - 100 / (1 + wilder(change.clip(lower=0)) / wilder(-change.clip(upper=0)))),
                  "ATR14": ("ATR", wilder(true_range)), "MACD_line_12_26": ("MACD", macd),
                  "MACD_histogram_12_26_9": ("MACD", macd - ema(macd, 9))}
    rows = []
    for name, start, stop in (("original_2025", "2025-01-01", "2025-12-31"),
                              ("original_2026", "2026-01-01", "2026-08-31"),
                              ("bundle_2026", "2026-09-01", DATE_END["october"])):
        block = ordered.date.between(start, stop)
        for formula, (field, hypothesis) in candidates.items():
            source = ordered.loc[block, field]
            reference = hypothesis.loc[block]
            paired = source.notna() & reference.notna()
            diff = (source[paired] - reference[paired]).abs()
            matched = np.isclose(source[paired], reference[paired], atol=1e-8, rtol=1e-8)
            rows.append((name, formula, field, int(paired.sum()), int(matched.sum()), matched.mean(), diff.median(), diff.max()))
    return pd.DataFrame(rows, columns=["period", "diagnostic_formula", "supplied_field", "paired", "matches", "fraction_match",
                                       "median_abs_difference", "max_abs_difference"])


def update_labels(folder, universe, market):
    labels = pd.concat([pd.read_csv(folder / "market" / f"{sid}.csv", usecols=["date", "y"], parse_dates=["date"])
                        .assign(stock_id=sid) for sid in universe], ignore_index=True)
    return aligned(market[KEYS], labels)


def daily_raw(keys, original, original_g, folder, universe):
    day = keys.date.unique().item()
    stocks = load_updated_market(folder, universe)
    globals_ = load_global(folder)
    # Match the existing manual terminal-date cut. Earlier closure placeholders
    # stay in the control arm and are filtered only in the W3 arm.
    stocks = stocks.loc[stocks.date.lt(pd.Timestamp(day))]
    globals_ = globals_.loc[globals_.date.lt(pd.Timestamp(day))]
    prior = stocks.date.max()
    last = stocks.loc[stocks.date.eq(prior) & stocks.stock_id.isin(keys.stock_id)]
    if len(last) != len(keys) or not clean_stock(last)[1].all():
        raise ValueError(f"No full completed prior target session for {day}")
    old, global_history = combine_feature_history(original, stocks, original_g, globals_)
    corrected, cleaned_global = fix_sessions(old, global_history)
    results = [aligned(keys, build_f0_dataset(pd.concat([values, keys[KEYS]], ignore_index=True), index))
               for values, index in ((old, global_history), (corrected, cleaned_global))]
    return results, prior


def compare_scope(scope, old, new, prices, recipe, output):
    pd.testing.assert_frame_equal(old[KEYS], new[KEYS])
    for side, values in (("original", old), ("corrected", new)):
        values.to_csv(output / f"{scope}_{side}_f0.csv", index=False)
    f0 = comparisons(scope, new, old, KEYS, NUMERIC_FEATURES)
    a, b = (predict(frame, ARTIFACT, recipe, expected_rows=len(frame)) for frame in (old, new))
    calls = a.merge(b, on=KEYS, suffixes=("_original", "_corrected"), validate="one_to_one")
    calls["call_changed"] = calls.predicted_y_original.ne(calls.predicted_y_corrected)
    calls["return_delta"] = calls.predicted_return_corrected - calls.predicted_return_original
    calls["changed_feature_cells"] = (~np.isclose(old[list(NUMERIC_FEATURES)], new[list(NUMERIC_FEATURES)],
                                                  atol=1e-10, rtol=1e-9, equal_nan=True)).sum(axis=1)
    calls.to_csv(output / f"{scope}_predictions.csv", index=False)
    daily = calls.groupby("date").agg(keys=("stock_id", "size"), changed_calls=("call_changed", "sum"),
        rows_with_feature_changes=("changed_feature_cells", lambda x: x.gt(0).sum()), changed_feature_cells=("changed_feature_cells", "sum"),
        max_abs_return_delta=("return_delta", lambda s: s.abs().max()), original_up=("predicted_y_original", "sum"),
        corrected_up=("predicted_y_corrected", "sum")).reset_index()
    both = calls.merge(prices[KEYS + [OPEN, CLOSE]], on=KEYS, how="left", validate="one_to_one")
    scored = []
    for day, candles in both.groupby("date"):
        if intraday(candles).notna().all():
            row = {"date": day}
            for side in ("original", "corrected"):
                p = candles[KEYS].assign(predicted_y=candles[f"predicted_y_{side}"])
                row["score_" + side] = evaluate_predictions(candles, p)["official_score"]
            scored.append(row)
    scores = pd.DataFrame(scored, columns=["date", "score_original", "score_corrected"])
    if scores.empty:
        scores["date"] = pd.to_datetime(scores["date"])
    return f0, daily.merge(scores, on="date", how="left").assign(scope=scope), calls


def audit(output):
    output.mkdir(parents=True, exist_ok=False)
    ids, universe = load_metadata(BASE)
    original, original_g = load_market(BASE), load_global(BASE)
    latest, latest_g = load_updated_market(UPDATES, universe), load_global(UPDATES)
    older = load_updated_market(ROOT / "updated_data_29_nov/data", universe)
    end = DATE_END["october"]
    later = latest.loc[latest.date.le(end)]
    gathered = update_labels(UPDATES, universe, later)
    old, index = combine_feature_history(original, later, original_g, latest_g.loc[latest_g.date.le(end)])
    fixed, fixed_index = fix_sessions(old, index)
    eligible = fixed.date.ge("2026-09-01")
    correct_targets = outcomes(aligned(fixed.loc[eligible, KEYS], fixed.merge(gathered, on=KEYS, how="left", validate="one_to_one")))
    if len(correct_targets) != 3900:
        raise ValueError("Expected 39 complete organizer trading sessions through October")
    compare_columns = [*KEYS, *MARKET_COLUMNS[:-1]]
    pd.testing.assert_frame_equal(later[compare_columns].reset_index(drop=True),
        aligned(later[KEYS], older[compare_columns]), check_exact=True)
    pd.testing.assert_frame_equal(latest_g.loc[latest_g.date.le(end)].reset_index(drop=True),
        load_global(VINTAGE).loc[lambda x: x.date.le(end)].reset_index(drop=True), check_exact=True)
    if clean_stock(original)[0].any():
        raise ValueError("Unexpected placeholders in the original competition history")
    check_seam(original, later, CACHE).to_csv(output / "adjustment_seam.csv", index=False)
    technical = indicators(fixed)
    technical.to_csv(output / "indicator_fingerprints.csv", index=False)
    if not np.isclose(technical.loc[technical.period.eq("bundle_2026") & technical.diagnostic_formula.eq("SMA30"),
                                    "fraction_match"].item(), 1.):
        raise ValueError("Organizer SMA fails the cross-boundary continuity check")
    recipe = frozen_recipe()
    a, b = (build_f0_dataset(stock, dates) for stock, dates in ((old, index), (fixed, fixed_index)))
    comparisons_table, days = [], []
    for scope, start, stop in (("original_2025_2026", "2025-01-01", "2026-08-31"),
                              ("organizer_sep_oct", "2026-09-01", end)):
        key = b.loc[b.date.between(start, stop) & b.stock_id.isin(ids), KEYS]
        vals, daily, _ = compare_scope(scope, aligned(key, a), aligned(key, b), fixed, recipe, output)
        comparisons_table += vals
        days.append(daily)

    replay_keys = table(REPLAY / "keys.csv")
    source = read_json(EN1 / "scores/phase2_evaluation_manifest.json")
    archived = table(REPLAY / "f0.csv")
    expected_manifest = read_json(EN1 / "phase2/manifest.json")
    for name in ("keys.csv", "f0.csv"):
        if digest(REPLAY / name) != expected_manifest["input_provenance"][name]:
            raise ValueError(f"Replay archive changed: {name}")
    pairs = []
    for day, keys in replay_keys.groupby("date", sort=True):
        (left, right), _ = daily_raw(keys, original, original_g, VINTAGE, universe)
        pd.testing.assert_frame_equal(left, aligned(keys, archived), atol=1e-10, rtol=1e-9)
        pairs.append((left, right))
    november_prices_path = EN1 / "scores/phase2_outcomes_only.csv"
    if digest(november_prices_path) != source["outcomes_sha256"]:
        raise ValueError("Archived November evaluation prices changed")
    november_prices = table(november_prices_path)
    known = aligned(november_prices[KEYS], latest[KEYS + [OPEN, CLOSE]])
    pd.testing.assert_frame_equal(november_prices[KEYS + [OPEN, CLOSE]], known, atol=1e-10, rtol=1e-9)
    p2_prices = pd.concat([november_prices, latest.loc[latest.date.ge("2026-11-30"), KEYS + [OPEN, CLOSE]]])
    vals, daily, calls = compare_scope("phase2_november", *(pd.concat(parts, ignore_index=True) for parts in zip(*pairs)),
                                        p2_prices, recipe, output)
    frozen = table(EN1 / "phase2/predictions.csv").loc[lambda x: x.arm.eq("L3-B")]
    np.testing.assert_array_equal(calls.predicted_y_original, aligned(calls, frozen).predicted_y)
    reproduced = len(calls)
    for name, dates in source["comparison_dates"].items():
        days.append(daily.loc[daily.date.isin(pd.to_datetime(dates))].assign(scope=name))
    comparisons_table += vals
    days.append(daily)
    actual = []
    for day, bundle in (("2026-11-23", "updated_data_21_Nov"), ("2026-11-24", "updated_data_23_Nov"),
                        ("2026-11-25", "updated_data_24_Nov"), ("2026-12-01", "updated_data_1_Dec"),
                        ("2026-12-02", "updated_data_2_Dec")):
        disk = pd.read_csv(ROOT / f"submissions/zhenci_l3_b_phase2_{day}.csv", dtype={"id": str})
        if disk.columns.tolist() != ["id", day] or disk.id.tolist() != ids:
            raise ValueError(f"Saved submission does not follow the expected date/roster: {day}")
        key = pd.DataFrame({"stock_id": disk.id, "date": pd.Timestamp(day)})
        matrices, prior = daily_raw(key, original, original_g, ROOT / bundle / "data", universe)
        vals, daily, calls = compare_scope(f"saved_{day}", *matrices, p2_prices, recipe, output)
        np.testing.assert_array_equal(calls.predicted_y_original, disk[day])
        actual.append(daily.assign(prior_stock_date=prior, saved_binary_calls_reproduced=50))
        comparisons_table += vals
    days += actual
    pd.DataFrame(comparisons_table).to_csv(output / "feature_comparison.csv", index=False)
    pd.concat(days, ignore_index=True).to_csv(output / "daily_comparison.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({"input_sha256": input_hashes(BASE, UPDATES),
        "original_rows": len(original), "original_placeholder_rows": 0, "closure_rows_removed": len(old) - len(fixed),
        "sampled_seam_prices_matched": True, "organizer_labeled_rows_verified": len(correct_targets),
        "archived_november_binary_calls_reproduced": reproduced, "deployment_changed": False,
        "organizer_same_schema": True, "original_updated_direct_overlap": 0,
        "validated_for": "controlled_exploratory_training_using_supplied_fields_with_unverified_vintage"}, indent=2), encoding="utf-8")


def prepare(output, audit_path):
    state = read_json(audit_path / "manifest.json")
    if input_hashes(BASE, UPDATES) != state["input_sha256"] or not state["sampled_seam_prices_matched"]:
        raise ValueError("Run a compatibility audit on these exact sources first")
    _, universe = load_metadata(BASE)
    original, original_g = load_market(BASE), load_global(BASE)
    later, later_g = load_updated_market(UPDATES, universe), load_global(UPDATES)
    output.mkdir(parents=True, exist_ok=False)
    prepared = {}
    for name, cutoff in DATE_END.items():
        stock = original.loc[original.date.le(cutoff)]
        index = original_g.loc[original_g.date.le(cutoff)]
        if name == "october":
            update = later.loc[later.date.le(cutoff)]
            update = update.merge(update_labels(UPDATES, universe, update), on=KEYS, validate="one_to_one")
            stock = pd.concat([stock, update], ignore_index=True)
            index = pd.concat([index, later_g.loc[later_g.date.le(cutoff)]], ignore_index=True)
        stock, index = fix_sessions(stock, index)
        if set(stock.stock_id) != set(universe) or stock.date.gt(cutoff).any() or index.date.gt(cutoff).any():
            raise ValueError("W3 training source eligibility or stock universe differs")
        features = build_f0_dataset(stock, index)
        target = aligned(features, outcomes(stock))
        prepared[name] = (features, target)
        if name == "october":
            for early, full in zip(prepared["may"], prepared["october"]):
                pd.testing.assert_frame_equal(early, full.loc[full.date.le(DATE_END["may"])].reset_index(drop=True))
        destination = output / name
        destination.mkdir()
        files = {"f0.csv": features, "targets.csv": target, "stock_coverage.csv": target.groupby("stock_id").date.agg(
            first="min", last="max", rows="size").reset_index()}
        for file, values in files.items():
            values.to_csv(destination / file, index=False)
        (destination / "manifest.json").write_text(json.dumps({"cutoff": cutoff, "last_session": features.date.max().date().isoformat(),
            "stocks": features.stock_id.nunique(), "rows": len(features), "sessions": features.date.nunique(),
            "status": "exploratory_dataset_only", "preprocessing_fitted": False, "reserve_protocol_approval_before_fit": True,
            "compatibility_audit_sha256": digest(audit_path / "manifest.json"),
            "sha256": {file: digest(destination / file) for file in files}}, indent=2), encoding="utf-8")
        print(f"{name}: {len(features):,} rows through {features.date.max().date()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "prepare"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    args = parser.parse_args()
    if args.action == "audit":
        audit(args.output or AUDIT)
    else:
        prepare(args.output or TRAINING, args.audit)
