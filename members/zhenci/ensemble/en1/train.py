"""Verify original fits, freeze fitting-window scales and evaluate EN0/EN1 folds."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from common import (ROOT, TRAIN, F0, L2, L3, E1_ARCHIVE, MODELS, ENSEMBLES, PRIMARY,
                    aligned, blend, digest, frame, freeze_paths, infer, join_f0, load_predictor, margins,
                    original_recipe, training_scale, write_json)
from members.zhenci.logistic_regression.l1.analysis import BLOCK_DAYS, DRAWS, periods, score_arm
from members.zhenci.logistic_regression.l1.train_l1 import load_history
from members.zhenci.logistic_regression.l2.train_l2 import fit_weighted
from members.zhenci.logistic_regression.l2.diagnostics import realized_returns, return_weights
from members.zhenci.ridge_regression.l3.train_l3 import fit_ridge
from shared.data_loader import KEYS
from shared.splits import FOLDS, SEED, split_market
from shared.preprocessing import BaselinePreprocessor


def fit_equivalent(member, train, raw, recipe, output):
    if member == "L2-B":
        model, pre, _, _ = fit_weighted(raw, train["y"].to_numpy(), return_weights(train)[0])
    elif member == "L3-B":
        model, pre, _ = fit_ridge(raw, realized_returns(train))
    else:
        pre = BaselinePreprocessor()
        encoded = pre.fit_transform(raw)
        model = xgb.train(recipe["params"], xgb.DMatrix(encoded, label=train["y"].to_numpy(), nthread=4),
                          num_boost_round=recipe["rounds"])
    output.mkdir(parents=True, exist_ok=False)
    pre_path = output / "preprocessor.json"
    write_json(pre_path, pre.to_state())
    if member == "E3":
        model_path = output / "model.json"
        model.save_model(str(model_path))
    else:
        model_path = output / "model.joblib"
        joblib.dump(model, model_path)
    return model_path, pre_path


def control_archive(member, year, valid, l2, l3, e1):
    source = l2 if member == "L2-B" else l3
    subset = source.loc[source["arm"].eq(member) & source["fold"].eq(year)]
    check = aligned(valid, subset)
    np.testing.assert_allclose(check["realized_return"], realized_returns(valid), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(check["actual_up"], valid["y"])
    if member == "E3":
        probabilities = aligned(valid, e1.loc[e1["fold"].eq(year) & e1["seed"].eq(SEED)])
        np.testing.assert_allclose(check["continuous_score"], probabilities["p_up"], rtol=0, atol=1e-7)
    return check["score" if member == "L2-B" else "continuous_score"], check["predicted_y"]


def member_record(member, fold, train, raw, output):
    start = perf_counter()
    recipe = original_recipe(member, fold)
    paths = freeze_paths(member, fold)
    try:
        hashes = tuple(digest(path) for path in paths)
        if hashes != tuple(recipe["source_hashes"]):
            raise ValueError(f"{member} original artifact checksum changed")
        action = "reused"
    except (FileNotFoundError, PermissionError):
        paths = fit_equivalent(member, train, raw, recipe, output / "reproduced" / fold / member)
        hashes = tuple(digest(path) for path in paths)
        action = "reproduced_original_recipe"
    record = {**recipe, "paths": [str(p.relative_to(ROOT)) for p in paths], "hashes": hashes, "action": action,
              "training_rows": len(train), "training_through": train["date"].max().date().isoformat()}
    if member == "L3-B":
        expected_delta = .05 * np.abs(realized_returns(train)).mean()
        np.testing.assert_allclose(recipe["delta"], expected_delta, atol=5e-17, rtol=0)
        # CSV formatting may round the archived fold delta. Use the original formula.
        record["delta"] = float(expected_delta)
    pre, model = load_predictor(member, record)
    pre_check = BaselinePreprocessor().fit(raw)
    if pre_check.to_state() != pre.to_state():
        raise ValueError(f"{member} preprocessor differs from training-window state")
    values = infer(member, raw, pre, model)
    train_margin, _ = margins(member, values, raw["taiex_return"], record["rule"], record["delta"])
    record["scale"] = training_scale(train_margin)
    record["training_keys_sha256"] = sha256(train[KEYS].to_csv(index=False).encode()).hexdigest()
    record["freeze_seconds"] = perf_counter() - start
    return record, pre, model


def agreement(fold, data, r, actual, dates):
    summary, days = [], []
    for a, b in combinations(data, 2):
        one = pd.DataFrame({"date": dates, "a": data[a], "b": data[b], "r": r, "actual": actual})
        one["up_a"], one["up_b"] = one["a"].gt(0), one["b"].gt(0)
        one["agree"] = one.up_a.eq(one.up_b)
        one["both_wrong"] = one.up_a.ne(one.actual) & one.up_b.ne(one.actual)
        one["s_a"], one["s_b"] = 2 * one.up_a.astype(int) - 1, 2 * one.up_b.astype(int) - 1
        one["score_a"], one["score_b"] = one.s_a * r, one.s_b * r
        rows = []
        for day, group in one.groupby("date", sort=True):
            rows.append({"fold": fold, "member_a": a, "member_b": b, "date": day, "n": len(group),
                         "rank_correlation": group["a"].rank().corr(group["b"].rank()) if
                         group["a"].nunique() > 1 and group["b"].nunique() > 1 else np.nan,
                         "agreement": group.agree.mean(), "both_wrong": group.both_wrong.mean(),
                         "up_a": group.up_a.mean(), "up_b": group.up_b.mean(),
                         "score_a": group.score_a.mean(), "score_b": group.score_b.mean(),
                         "common_direction": abs(group.s_a.mean()) >= .8 and abs(group.s_b.mean()) >= .8
                         and np.sign(group.s_a.mean()) == np.sign(group.s_b.mean())})
        day_table = pd.DataFrame(rows)
        diff = one.loc[~one.agree]
        full_a, full_b = diff.score_a.sum() / len(one), diff.score_b.sum() / len(one)
        np.testing.assert_allclose(full_a - full_b, (one.score_a - one.score_b).mean(), atol=1e-14, rtol=0)
        summary.append({"fold": fold, "member_a": a, "member_b": b,
                        "pearson_margin": one.a.corr(one.b), "spearman_margin": one.a.rank().corr(one.b.rank()),
                        "mean_daily_rank_correlation": day_table.rank_correlation.mean(),
                        "undefined_rank_days": int(day_table.rank_correlation.isna().sum()),
                        "daily_official_score_correlation": day_table.score_a.corr(day_table.score_b),
                        "agreement_rate": one.agree.mean(), "disagreement_rows": len(diff), "up_a": one.up_a.mean(),
                        "up_b": one.up_b.mean(), "conditional_disagreement_score_a": diff.score_a.mean(),
                        "conditional_disagreement_score_b": diff.score_b.mean(), "full_score_a_from_disagreement": full_a,
                        "full_score_b_from_disagreement": full_b, "full_score_difference": full_a - full_b,
                        "common_direction_days": int(day_table.common_direction.sum()), "both_wrong_rate": one.both_wrong.mean()})
        days.append(day_table)
    return summary, days


def uncertainty(daily, ensembles):
    pivot = daily.pivot(index=["fold", "date"], columns="arm", values=["n", "score_sum", "market_sum", "selection_sum"])
    counts = pivot["n"]
    if pivot.isna().any().any() or not counts.eq(counts.iloc[:, 0], axis=0).all().all():
        raise ValueError("Bootstrap requires identical stock-date keys")
    samples = {}
    rng = np.random.default_rng(SEED)
    for fold in FOLDS:
        n = counts.loc[fold.name].iloc[:, 0].to_numpy()
        size = len(n)
        start = rng.integers(size, size=(DRAWS, (size + BLOCK_DAYS - 1) // BLOCK_DAYS))
        index = ((start[..., None] + np.arange(BLOCK_DAYS)) % size).reshape(DRAWS, -1)[:, :size]
        samples[fold.name] = (n, index)
    out = []
    for arm, members in ensembles.items():
        reference = [name for name in MODELS if name in counts and (name in members or name in ("L2-B", "L3-B"))]
        for base in reference:
            for component in ("score_sum", "market_sum", "selection_sum"):
                diff = pivot[component][arm] - pivot[component][base]
                points, draws = [], []
                for year, (n, index) in samples.items():
                    delta = diff.loc[year].to_numpy()
                    points.append(delta.sum() / n.sum())
                    draws.append(delta[index].sum(axis=1) / n[index].sum(axis=1))
                    out.append((arm, base, year, component, points[-1], *np.quantile(draws[-1], [.025, .975])))
                out.append((arm, base, "equal_year", component, np.mean(points),
                            *np.quantile(np.mean(draws, axis=0), [.025, .975])))
    return pd.DataFrame(out, columns=["arm", "reference", "period", "component", "delta", "low_95", "high_95"])


def run(output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    targets, universe, market, f0 = load_history()
    l2 = frame(L2 / "outputs/validation_predictions.csv")
    l3 = frame(L3 / "outputs/validation_predictions.csv")
    e1 = frame(E1_ARCHIVE / "validation_predictions.csv")
    metrics, predictions, daily, pair_records, pair_days, verification = [], [], [], [], [], []
    records, evaluation, blocked = {}, {}, {}
    folds = [(fold.name, *split_market(market, targets, fold)) for fold in FOLDS]
    for year, train, valid in [*folds, ("final", market.sort_values(["date", "stock_id"]).reset_index(drop=True), None)]:
        if set(train["stock_id"]) != set(universe) or train.date.max().year > 2025:
            raise ValueError("Frozen training universe or last date differs")
        raw = join_f0(train, f0, include_label=False)
        raw_valid = join_f0(valid, f0, include_label=False) if valid is not None else None
        records[year], evaluation[year] = {}, {}
        for member in MODELS:
            try:
                rec, pre, model = member_record(member, year, train, raw, output)
                check = {"fold": year, "member": member, "source": rec["action"], "training_rows": len(train),
                         "scale": rec["scale"], "freeze_seconds": rec["freeze_seconds"]}
                if valid is not None:
                    start = perf_counter()
                    score = infer(member, raw_valid, pre, model)
                    margin, limits = margins(member, score, raw_valid["taiex_return"], rec["rule"], rec["delta"])
                    elapsed = perf_counter() - start
                    expected, call = control_archive(member, year, valid, l2, l3, e1)
                    tolerance = 1e-7 if member == "E3" else 1e-12
                    np.testing.assert_allclose(score, expected, rtol=0, atol=tolerance)
                    np.testing.assert_array_equal(margin > 0, call)
                    check.update(verified_calls=len(call), score_max_abs_error=np.max(np.abs(score - expected)),
                                 inference_seconds=elapsed, validation_mean_abs_margin=np.abs(margin).mean())
                    evaluation[year][member] = (margin, score, limits)
                records[year][member] = rec
                verification.append(check)
            except (OSError, ValueError, AssertionError) as exc:
                blocked[f"{year}/{member}"] = str(exc)
        print(f"{year}: verified {list(records[year])}", flush=True)
    available = set.intersection(*(set(values) for values in records.values()))
    arms = {name: members for name, members in ENSEMBLES.items() if set(members).issubset(available)}
    write_json(output / "frozen_scales.json", {
        "fit_records": records, "active_members": [m for m in MODELS if m in available], "ensembles": arms, "primary": PRIMARY,
        "blocked": blocked, "scaling": "mean absolute signed B margin on fit training rows", "seed": SEED,
        "training_cutoff": "2025-12-31", "versions": {"sklearn": sklearn.__version__, "xgboost": xgb.__version__},
        "f0_sha256": digest(F0), "feature_code_sha256": digest(ROOT / "shared/features.py"),
        "preprocessing_code_sha256": digest(ROOT / "shared/preprocessing.py"),
    })
    pd.DataFrame(verification).to_csv(output / "constituent_verification.csv", index=False)
    if not arms:
        raise ValueError(f"No ensemble has verified constituents across the design: {blocked}")
    for year, _, valid in folds:
        inputs = {member: evaluation[year][member][0] for member in MODELS if member in available}
        summary, by_day = agreement(year, inputs, realized_returns(valid), valid["y"].to_numpy(), valid.date.to_numpy())
        pair_records.extend(summary)
        pair_days.extend(by_day)
    pd.DataFrame(pair_records).to_csv(output / "EN0_diversity.csv", index=False)
    pd.concat(pair_days).to_csv(output / "EN0_daily_diversity.csv", index=False)
    for year, _, valid in folds:
        inputs = {member: evaluation[year][member][0] for member in MODELS if member in available}
        scales = {member: records[year][member]["scale"] for member in inputs}
        start = perf_counter()
        model_values = {**inputs, **{arm: blend(members, inputs, scales) for arm, members in arms.items()}}
        blend_seconds = perf_counter() - start
        for name, value in model_values.items():
            row, calls, days = score_arm(year, name, valid, realized_returns(valid), value, (value > 0).astype(int))
            metrics.append({**row, "direction_auc": roc_auc_score(valid["y"], value),
                            "ensemble_blends_total_seconds": blend_seconds})
            predictions.append(calls.rename(columns={"p_up": "margin"}))
            daily.append(days)
    yearly = pd.DataFrame(metrics)
    day_table = pd.concat(daily, ignore_index=True)
    day_table["month"] = day_table["date"].dt.strftime("%Y-%m")
    day_table["block"] = day_table["fold"] + "-B" + ((day_table["date"].dt.month - 1) // 4 + 1).astype(str)
    four_month = periods(day_table, "block")
    idx = four_month.groupby("arm")["official_score"].idxmin()
    worst = four_month.loc[idx, ["arm", "block", "official_score"]].rename(columns={"official_score": "worst_four_month"})
    means = yearly.groupby("arm", as_index=False).mean(numeric_only=True).merge(worst, on="arm")
    for name, table in {"historical_fold_scores": yearly, "historical_mean_scores": means, "historical_daily": day_table,
                        "historical_monthly": periods(day_table, "month"), "historical_four_month": four_month,
                        "historical_predictions": pd.concat(predictions), "historical_paired_ci": uncertainty(day_table, arms)}.items():
        table.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRAIN)
    run(parser.parse_args().output)
