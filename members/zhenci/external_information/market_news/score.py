"""Join realized prices to frozen N4 predictions and score matched Phase 1 and Phase 2 keys."""

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from common import (BASE, EN1, LATEST, LOCAL, TEMPLATE, align, daily_score, digest, frame,
                    read_frozen, read_json, replay_frames, replay_scopes, save_json)
from generate_predictions import PHASE1_OUT, PHASE1_UPDATE, PHASE2_OUT
from regime import FIELDS
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import CLOSE, OPEN, evaluate_predictions
from shared.submission import load_submission_template
from shared.updated_features import load_updated_market

os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / "mpl"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ("L2-B", "L3-B", "N4-B")


def complete_prices(required, stock):
    rows = required[KEYS].merge(stock[[*KEYS, OPEN, CLOSE]], on=KEYS, how="left", validate="one_to_one")
    values = rows[[OPEN, CLOSE]]
    count = int((np.isfinite(values) & values.gt(0)).all(axis=1).sum())
    return rows, count


def matched_days(prices, preds, dates, scope):
    selected = prices.loc[prices.date.isin(dates)]
    if not selected.groupby("date").size().eq(50).all() or selected.date.nunique() != len(dates):
        raise ValueError(f"Expected complete stock coverage for {scope}")
    all_rows = []
    for name in ARMS:
        group = preds.loc[preds.arm.eq(name) & preds.date.isin(dates)]
        group = align(selected, group)
        for day, candles in selected.groupby("date", sort=True):
            calls = group.loc[group.date.eq(day)]
            basis = calls.key_basis.unique().item()
            all_rows.append({"scope": scope, "date": day, "arm": name, "key_basis": basis,
                             **daily_score(candles, calls)})
    return pd.DataFrame(all_rows)


def score_phase1(pred, ids, universe, output):
    stocks, dates = load_submission_template(TEMPLATE, ids)
    dates = pd.to_datetime(dates)
    keys = pd.MultiIndex.from_product([stocks, dates], names=KEYS).to_frame(index=False)
    old = load_market(BASE)
    new = load_updated_market(PHASE1_UPDATE, universe)
    if old.date.max() >= new.date.min():
        raise ValueError("Phase 1 outcomes vintages overlap")
    prices, count = complete_prices(keys, pd.concat([old, new]))
    if count != len(keys) or len(keys) != 4200:
        raise ValueError("Incomplete Phase 1 scoring outcomes")
    daily = matched_days(prices, pred, dates, "phase1_template")
    daily.to_csv(output / "phase1_daily.csv", index=False)
    result = []
    for arm, group in pred.groupby("arm"):
        calls = align(prices, group).assign(predicted_y=lambda p: p.predicted_y.astype(np.int64))
        metrics = evaluate_predictions(prices, calls)
        detail = daily.loc[daily.arm.eq(arm)]
        metrics.update(predicted_up_rate=detail.predicted_up_rate.mean(),
                       market_direction=detail.market_direction.mean(), stock_selection=detail.stock_selection.mean())
        np.testing.assert_allclose(metrics["official_score"], detail.official_score.mean(), atol=1e-14, rtol=0)
        result.append({"arm": arm, **metrics})
    result = pd.DataFrame(result)
    prior = pd.read_csv(EN1 / "scores/phase1_scores.csv").set_index("arm").official_score
    for arm in ("L2-B", "L3-B"):
        np.testing.assert_allclose(result.loc[result.arm.eq(arm), "official_score"].item(), prior[arm], atol=1e-14, rtol=0)
    result.to_csv(output / "phase1_scores.csv", index=False)
    return result


def score_phase2(pred, folder, universe, outcome_update, output, manifest):
    keys, raw, provenance = replay_frames()
    if manifest["input_f0"] != provenance:
        raise ValueError("Phase 2 scoring expects the matched November replay prediction folder")
    archive = EN1 / "scores/phase2_outcomes_only.csv"
    previous = read_json(EN1 / "scores/phase2_evaluation_manifest.json")
    if digest(archive) != previous["outcomes_sha256"] or any(
            name not in pred.arm.unique() for name in ARMS):
        raise ValueError("Reuse the full frozen Phase 2 replay with all reference arms")
    old = frame(archive)
    scopes = replay_scopes()
    scored = set(pd.to_datetime(scopes["roster_diagnostic"]))
    expected = keys.loc[keys.date.isin(scored)]
    align(expected, old)
    update = load_updated_market(outcome_update, universe)
    regime_path = folder / "N4_regime_provenance.csv"
    if digest(regime_path) != manifest["regime_provenance_sha256"]:
        raise ValueError("N4 replay feature provenance changed after inference")
    regime = frame(regime_path).set_index("date")
    f0_complete = raw.groupby("date").apply(lambda g: not g.isna().any().any(), include_groups=False)
    coverage, additional, prices = [], [], [old]
    for day, key in keys.groupby("date"):
        if day in scored:
            count = 50
            selected = True
            source = "immutable_EN1_outcomes"
            reason = ""
        else:
            second, count = complete_prices(key, update)
            selected = bool(count == 50 and f0_complete[day] and regime.loc[day, list(FIELDS)].notna().all())
            source = "local_outcome_update"
            reason = "" if selected else "incomplete_adjusted_prices" if count < 50 else "unobserved_feature_cells"
            if selected:
                additional.append(day)
                prices.append(second)
        coverage.append({"date": day, "key_basis": key.key_basis.unique().item(), "realized_price_keys": count,
                         "scored": selected, "source": source, "reason": reason,
                         "n4_fields_observed": int(regime.loc[day, list(FIELDS)].notna().sum()),
                         "f0_complete": bool(f0_complete[day]), "official_counted_status": "unverified"})
    if additional:
        scopes["extended_roster_replay"] = sorted([*scopes["roster_diagnostic"], *(day.date().isoformat() for day in additional)])
    prices = pd.concat(prices, ignore_index=True)
    daily = pd.concat([matched_days(prices, pred, pd.to_datetime(dates), name) for name, dates in scopes.items()])
    daily = daily.sort_values(["scope", "arm", "date"])
    daily["cumulative_score"] = daily.groupby(["scope", "arm"]).official_score.cumsum()
    daily.to_csv(output / "phase2_daily.csv", index=False)
    summary = daily.groupby(["scope", "arm"]).agg(
        days=("date", "size"), cumulative_score=("official_score", "sum"), average_score=("official_score", "mean"),
        worst_day=("official_score", "min"), positive_days=("official_score", lambda s: int(s.gt(0).sum())),
        accuracy=("accuracy", "mean"), up_rate=("predicted_up_rate", "mean"),
        direction_sum=("market_direction", "sum"), selection_sum=("stock_selection", "sum")).reset_index()
    old_summary = pd.read_csv(EN1 / "scores/phase2_summary.csv")
    for name in replay_scopes():
        new = summary.loc[summary.scope.eq(name)].set_index("arm").cumulative_score
        control = old_summary.loc[old_summary.scope.eq(name)].set_index("arm")
        for arm in ("L2-B", "L3-B"):
            np.testing.assert_allclose(new[arm], control.at[arm, "cumulative"], atol=1e-14, rtol=0)
    summary.to_csv(output / "phase2_summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "phase2_coverage.csv", index=False)
    paired = daily.pivot(index=["scope", "date"], columns="arm", values="official_score")
    paired["n4_minus_l3"] = paired["N4-B"] - paired["L3-B"]
    paired["n4_minus_l2"] = paired["N4-B"] - paired["L2-B"]
    paired.reset_index().to_csv(output / "phase2_paired_daily.csv", index=False)
    for scope, rows in daily.groupby("scope"):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for arm, group in rows.groupby("arm"):
            ax.plot(group.date, group.cumulative_score, marker="o", label=arm)
        ax.set(xticks=sorted(rows.date.unique()), title=scope.replace("_", " "), ylabel="Cumulative local score")
        ax.axhline(0, color="#777", linewidth=.8)
        ax.tick_params(axis="x", rotation=35)
        ax.legend()
        fig.savefig(output / f"{scope}.png", dpi=155)
        plt.close(fig)
    return summary, scopes


def run(phase1, phase2, output, outcomes):
    if output.exists():
        raise FileExistsError(output)
    p1, m1 = read_frozen(phase1)
    p2, m2 = read_frozen(phase2)
    if (m1["phase"] != "phase1" or m2["phase"] != "phase2"
            or m1["training_manifest_sha256"] != m2["training_manifest_sha256"]):
        raise ValueError("Expected matching frozen N4 predictions for both phases")
    ids, universe = load_metadata(BASE)
    output.mkdir(parents=True)
    ph1 = score_phase1(p1, ids, universe, output)
    ph2, scopes = score_phase2(p2, phase2, universe, outcomes, output, m2)
    save_json(output / "manifest.json", {"phase1_predictions": m1["prediction_sha256"],
              "phase2_predictions": m2["prediction_sha256"], "phase2_scopes": scopes,
              "phase1_outcomes": [str(BASE), str(PHASE1_UPDATE)], "phase2_additional_outcomes": str(outcomes),
              "official_server_verification": False})
    print(ph1.to_string(index=False), ph2.to_string(index=False), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=PHASE1_OUT)
    parser.add_argument("--phase2", type=Path, default=PHASE2_OUT)
    parser.add_argument("--outcomes", type=Path, default=LATEST)
    parser.add_argument("--output", type=Path, default=LOCAL / "scores")
    args = parser.parse_args()
    run(args.phase1, args.phase2, args.output, args.outcomes)
