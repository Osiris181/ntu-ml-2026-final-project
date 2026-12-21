"""Compare Jianxuan's pooled MLP, random search, and a genetic algorithm."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, FinalPreprocessor, intraday_returns, training_target
from members.jianxuan.stage4.s4_4_mlp_blend import MLP_PARAMS, TARGET_SCALE
from members.zhenci.xgboost.e3.evaluate_e3_market_regime import regime_predictions
from members.zhenci.xgboost.e3.predict_e3_market_regime import selected_rule
from shared.data_loader import KEYS, load_metadata, load_global
from shared.evaluation import OPEN, CLOSE, evaluate_predictions
from shared.features import build_f0_dataset, load_f0_dataset
from shared.splits import E1_SEEDS, FOLDS, Split, split_market
from shared.updated_features import combine_feature_history, load_updated_market

CONFIG = CONFIGS["regressor__top_half"]
SEARCH_SPLITS = (Split("2021", "2020-12-31", "2021-01-01", "2021-12-31"),
                 Split("2022", "2021-12-31", "2022-01-01", "2022-12-31"))
GENES = {
    "hidden_layer_sizes": ((16,), (32,), (64,), (32, 16), (64, 32), (64, 32, 16)),
    "alpha": (0.00001, 0.0001, 0.001, 0.01),
    "learning_rate_init": (0.0001, 0.0003, 0.001, 0.003),
    "batch_size": (256, 512, 1024),
    "max_iter": (10, 20, 30),
}
POPULATION = 4
GENERATIONS = 3
SEARCH_SEED = 42
BASELINE = tuple(values.index(MLP_PARAMS[key]) for key, values in GENES.items())
BASE = ROOT / "data"
REPLAY = ROOT / "results/phase2_2026-12-21"
UPDATE = ROOT / "updated_data_21_Dec/data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def decode(chromosome):
    return {**MLP_PARAMS, **{name: values[gene] for (name, values), gene in zip(GENES.items(), chromosome, strict=True)}}


def prepare(market, features, ids, split):
    train_rows, valid_rows = split_market(market, ids, split)
    train = join_features(train_rows, features, KEYS + [OPEN, CLOSE])
    valid = join_features(valid_rows, features, KEYS)
    target, clip = training_target(train, CONFIG)
    pre = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(train)
    quotes = valid_rows[KEYS + [OPEN, CLOSE]]
    pd.testing.assert_frame_equal(valid[KEYS], quotes[KEYS])
    return {"x": pre.transform(train).to_numpy(), "y": target * TARGET_SCALE,
            "xv": pre.transform(valid).to_numpy(), "quotes": quotes, "keys": valid[KEYS],
            "clip": clip, "train_rows": len(train), "train_end": train.date.max().date().isoformat()}


def fit_predict(matrix, chromosome, seed):
    start = time.perf_counter()
    with warnings.catch_warnings(), threadpool_limits(limits=2):
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator = MLPRegressor(**decode(chromosome), random_state=seed).fit(matrix["x"], matrix["y"])
        predicted = estimator.predict(matrix["xv"]) / TARGET_SCALE
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite MLP predictions")
    return estimator, predicted, time.perf_counter() - start


def score(matrix, predicted):
    values = matrix["keys"].assign(predicted_y=(predicted > 0).astype(int))
    return evaluate_predictions(matrix["quotes"], values), values


def search(matrices, output):
    """Equal unique-candidate budgets, shared initial population and fitness."""
    rng = np.random.default_rng(SEARCH_SEED)
    cache, records = {}, []
    def candidate():
        return tuple(int(rng.integers(len(values))) for values in GENES.values())

    def fresh(excluded):
        result = candidate()
        while result in excluded:
            result = candidate()
        return result

    def evaluate(chromosome, method, generation):
        if chromosome not in cache:
            fold_scores, seconds = [], 0.
            for name, matrix in matrices.items():
                _, predictions, elapsed = fit_predict(matrix, chromosome, SEARCH_SEED)
                result, _ = score(matrix, predictions)
                fold_scores.append(result["official_score"])
                seconds += elapsed
            mean, worst = float(np.mean(fold_scores)), float(min(fold_scores))
            cache[chromosome] = {"score_2021": fold_scores[0], "score_2022": fold_scores[1], "mean_score": mean,
                                "worst_score": worst, "fitness": .75 * mean + .25 * worst, "fit_seconds": seconds}
        row = {"method": method, "generation": generation, "chromosome": json.dumps(chromosome),
               "parameters": json.dumps(decode(chromosome)), **cache[chromosome]}
        records.append(row)
        pd.DataFrame(records).to_csv(output / "search_trials.csv", index=False)
        print(f"{method} generation {generation}: {chromosome} fitness {row['fitness']*10000:+.2f} bps ({row['fit_seconds']:.1f}s)", flush=True)
        return row["fitness"]

    initial = [BASELINE]
    while len(initial) < POPULATION:
        initial.append(fresh(initial))
    population = initial.copy()
    ga = {chromosome: evaluate(chromosome, "GA", 0) for chromosome in initial}
    for generation in range(1, GENERATIONS):
        parents = sorted(population, key=lambda c: -ga[c])[:2]
        children = []
        while len(children) < POPULATION:
            for _ in range(100):
                child = [parents[int(rng.integers(2))][i] for i in range(len(GENES))]
                mutation = int(rng.integers(len(GENES)))
                choices = [x for x in range(len(tuple(GENES.values())[mutation])) if x != child[mutation]]
                child[mutation] = int(rng.choice(choices))
                child = tuple(child)
                if child not in ga and child not in children:
                    break
            else:
                child = fresh(set(ga) | set(children))
            children.append(child)
        for chromosome in children:
            ga[chromosome] = evaluate(chromosome, "GA", generation)
        population = sorted([*population, *children], key=lambda c: -ga[c])[:POPULATION]

    random = {chromosome: evaluate(chromosome, "Random", 0) for chromosome in initial}
    for index in range(POPULATION, POPULATION * GENERATIONS):
        chromosome = fresh(random)
        random[chromosome] = evaluate(chromosome, "Random", index // POPULATION)
    assert len(ga) == len(random) == POPULATION * GENERATIONS
    return {"MLP-baseline": BASELINE, "MLP-random": max(random, key=random.get), "MLP-GA": max(ga, key=ga.get)}


def historical_evaluation(matrices, configs, output):
    rows, predictions = [], []
    for fold, matrix in matrices.items():
        for seed in E1_SEEDS:
            fitted = {}
            for arm, chromosome in configs.items():
                if chromosome not in fitted:
                    _, values, elapsed = fit_predict(matrix, chromosome, seed)
                    fitted[chromosome] = values, elapsed
                values, elapsed = fitted[chromosome]
                metrics, keys = score(matrix, values)
                rows.append({"arm": arm, "fold": fold, "seed": seed, "fit_seconds": elapsed, **metrics})
                predictions.append(keys.assign(arm=arm, fold=fold, seed=seed, predicted_return=values))
                print(f"{fold} seed {seed} {arm}: {metrics['official_score']*10000:+.2f} bps ({elapsed:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(output / "historical_fold_metrics.csv", index=False)
    # Reuse the original E3 probabilities and rule on the identical full-year keys.
    e1_path = ROOT / "results/zheng_xgboost_e1_five_seeds_v1/validation_predictions.csv"
    source = pd.read_csv(e1_path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])
    rule_path = ROOT / "results/zhenci_xgboost_e3_market_regime_v2/summary.json"
    rule = selected_rule(json.loads(rule_path.read_text()), "xgboost_initial_v1")
    f0 = load_f0_dataset(BASE / "processed/f0.csv")
    for fold, matrix in matrices.items():
        taiex = matrix["keys"].merge(f0[KEYS + ["taiex_return"]], on=KEYS, validate="one_to_one").taiex_return
        for seed in E1_SEEDS:
            saved = matrix["keys"].merge(source.loc[source.fold.eq(fold) & source.seed.eq(seed), KEYS + ["p_up"]],
                                          on=KEYS, validate="one_to_one")
            assert len(saved) == len(matrix["keys"])
            calls = regime_predictions(saved.p_up.to_numpy(), taiex.to_numpy(), rule)
            metrics = evaluate_predictions(matrix["quotes"], saved[KEYS].assign(predicted_y=calls))
            rows.append({"arm": "E3", "fold": fold, "seed": seed, **metrics})
    metrics = pd.DataFrame(rows)
    yearly = metrics.groupby(["arm", "fold"]).official_score.mean().unstack()
    summary = yearly.assign(mean_score=yearly.mean(axis=1), worst_year=yearly.min(axis=1), year_std=yearly.std(axis=1, ddof=0))
    summary = summary.join(metrics.groupby("arm").accuracy.mean()).sort_values("mean_score", ascending=False)
    metrics.to_csv(output / "historical_fold_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "historical_predictions.csv.gz", index=False, compression="gzip")
    summary.to_csv(output / "historical_summary.csv")
    return metrics, summary


def phase2_evaluation(market, global_data, ids, configs, output):
    # W3/W4's verified October-fit data provide identical, nonoverlapping training keys for all three MLPs.
    dataset = ROOT / "members/zhenci/ridge_regression/data_compatibility/local/w3_training/october"
    state = json.loads((dataset / "manifest.json").read_text())
    for name, checksum in state["sha256"].items():
        assert digest(dataset / name) == checksum
    raw = load_f0_dataset(dataset / "f0.csv")
    labels = pd.read_csv(dataset / "targets.csv", dtype={"stock_id": str}, parse_dates=["date"])
    assert len(raw) == len(labels) == 165646 and raw.date.max() == pd.Timestamp("2026-10-30")
    target = raw[KEYS].merge(labels[KEYS + ["realized_return"]], on=KEYS, validate="one_to_one").realized_return.to_numpy()
    low, high = np.quantile(target, [.01, .99])
    pre = FinalPreprocessor(CONFIG.extra, CONFIG.drop).fit(raw)
    replay_state = json.loads((REPLAY / "manifest.json").read_text())
    baseline_path = REPLAY / "predictions.csv"
    assert digest(baseline_path) == replay_state["output_sha256"][baseline_path.name]
    recorded = pd.read_csv(baseline_path, dtype={"stock_id": str}, parse_dates=["date"], usecols=KEYS + ["arm", "predicted_y"])
    keys = recorded.loc[recorded.arm.eq("E3"), KEYS].reset_index(drop=True)
    assert len(keys) == 1300 and keys.date.min() > raw.date.max()
    _, universe = load_metadata(BASE)
    updated = load_updated_market(UPDATE, universe)
    updated_global = load_global(UPDATE)
    combined, index = combine_feature_history(market, updated, global_data, updated_global)
    # Reuse the same conservative stock-session repair used by W3/W4 and C1.
    sys.path.insert(0, str(ROOT / "members/zhenci/ridge_regression/data_compatibility"))
    from w3_import import fix_sessions
    fixed, fixed_index = fix_sessions(combined, index)
    forecast = keys.merge(build_f0_dataset(fixed, fixed_index), on=KEYS, validate="one_to_one")
    quotes = keys.merge(updated[KEYS + [OPEN, CLOSE]], on=KEYS, validate="one_to_one")
    assert len(forecast) == len(quotes) == len(keys) and set(keys.stock_id) == set(ids)
    matrix = {"x": pre.transform(raw).to_numpy(), "y": np.clip(target, low, high) * TARGET_SCALE,
              "xv": pre.transform(forecast).to_numpy(), "keys": keys, "quotes": quotes}
    final = output / "frozen"
    final.mkdir()
    joblib.dump(pre, final / "preprocessor.joblib")
    fitted, predictions, artifacts = {}, [], {}
    for arm, chromosome in configs.items():
        if chromosome not in fitted:
            fitted[chromosome] = fit_predict(matrix, chromosome, SEARCH_SEED)
        model, values, elapsed = fitted[chromosome]
        path = final / f"{arm}.joblib"
        joblib.dump(model, path)
        artifacts[arm] = {"parameters": decode(chromosome), "model_sha256": digest(path), "fit_seconds": elapsed}
        result, keys_with_calls = score(matrix, values)
        predictions.append(keys_with_calls.assign(arm=arm, predicted_return=values))
        print(f"Phase 2 {arm}: {result['official_score']*10000:+.2f} bps ({elapsed:.1f}s)", flush=True)
    new = pd.concat(predictions, ignore_index=True)
    panel = pd.concat([recorded, new], ignore_index=True)
    daily = []
    for (arm, day), calls in panel.groupby(["arm", "date"]):
        assert len(calls) == 50
        metrics = evaluate_predictions(quotes.loc[quotes.date.eq(day)], calls[KEYS + ["predicted_y"]])
        daily.append({"arm": arm, "date": day, **metrics, "predicted_up_rate": calls.predicted_y.mean()})
    daily = pd.DataFrame(daily)
    assert daily.groupby("arm").size().eq(26).all()
    old_daily = pd.read_csv(REPLAY / "daily_scores.csv", parse_dates=["date"]).query('scope == "all_sessions"')
    matched = old_daily.merge(daily, on=["date", "arm"], validate="one_to_one")
    assert len(matched) == len(old_daily)
    np.testing.assert_allclose(matched.official_score_x, matched.official_score_y, atol=1e-12, rtol=0)
    result = daily.groupby("arm").agg(mean_score=("official_score", "mean"), accuracy=("accuracy", "mean"),
             daily_std=("official_score", "std"), predicted_up_rate=("predicted_up_rate", "mean"))
    weekly = daily.assign(week_start=daily.date - pd.to_timedelta(daily.date.dt.day_of_week, unit="D"))
    weekly = weekly.groupby(["arm", "week_start"]).agg(sessions=("date", "size"), mean_score=("official_score", "mean")).reset_index()
    complete = weekly.loc[weekly.sessions.eq(5)].groupby("arm").mean_score.agg(worst_week="min", positive_weeks=lambda s: int(s.gt(0).sum()))
    result = result.join(complete).sort_values("mean_score", ascending=False)
    new.to_csv(output / "phase2_predictions.csv", index=False)
    daily.to_csv(output / "phase2_daily.csv", index=False)
    weekly.to_csv(output / "phase2_weekly.csv", index=False)
    result.to_csv(output / "phase2_summary.csv")
    write_json(final / "manifest.json", {"cutoff": "2026-10-31", "last_training_date": "2026-10-30",
        "training_rows": len(raw), "seed": SEARCH_SEED, "clipping": [float(low), float(high)],
        "target_scale": TARGET_SCALE, "decision": "predicted_return > 0", "model_files": artifacts,
        "preprocessor_sha256": digest(final / "preprocessor.joblib"), "training_dataset_sha256": digest(dataset / "manifest.json")})
    return result


def paired_intervals(market, output):
    """Descriptive date-block intervals, preserving the stock and seed dependence."""
    predictions = pd.read_csv(output / "historical_predictions.csv.gz", dtype={"stock_id": str}, parse_dates=["date"])
    quotes = market[KEYS].assign(r=intraday_returns(market))
    rows = predictions.merge(quotes, on=KEYS, validate="many_to_one")
    assert len(rows) == len(predictions)
    rows["score"] = (2 * rows.predicted_y - 1) * rows.r
    h = rows.groupby(["fold", "date", "seed", "arm"]).score.mean().groupby(["fold", "date", "arm"]).mean().unstack("arm")
    rng = np.random.default_rng(42)

    def indices(n, block):
        starts = rng.integers(n - block + 1, size=(10000, (n + block - 1) // block))
        return (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :n]

    results = []
    groups = []
    for fold, group in h.groupby(level="fold"):
        counts = rows.loc[rows.fold.eq(fold) & rows.seed.eq(42) & rows.arm.eq("MLP-baseline")].groupby("date").size()
        counts = counts.reindex(group.index.get_level_values("date")).to_numpy()
        groups.append((group, counts, indices(len(group), 5)))
    for arm in ("MLP-GA", "MLP-random"):
        means, distributions = [], []
        for group, counts, draws in groups:
            delta = group[arm].sub(group["MLP-baseline"]).to_numpy()
            means.append(np.average(delta, weights=counts))
            distributions.append(np.average(delta[draws], weights=counts[draws], axis=1))
        low, high = np.quantile(np.mean(distributions, axis=0), [.025, .975])
        results.append({"scope": "historical", "arm": arm, "reference": "MLP-baseline",
                        "mean_delta": np.mean(means), "lower_95": low, "upper_95": high})
    scores = pd.read_csv(output / "phase2_daily.csv", parse_dates=["date"]).pivot(index="date", columns="arm", values="official_score")
    draws = indices(len(scores), 3)
    for arm, reference in (("MLP-GA", "MLP-baseline"), ("MLP-baseline", "E3"), ("MLP-baseline", "W4-4-B")):
        delta = scores[arm].sub(scores[reference]).to_numpy()
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        results.append({"scope": "phase2", "arm": arm, "reference": reference,
                        "mean_delta": delta.mean(), "lower_95": low, "upper_95": high})
    pd.DataFrame(results).to_csv(output / "paired_block_intervals.csv", index=False)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    market, features = training_features(BASE)
    ids, _ = load_metadata(BASE)
    inner = {split.name: prepare(market, features, ids, split) for split in SEARCH_SPLITS}
    configs = search(inner, output)
    write_json(output / "selected_configs.json", {name: decode(c) for name, c in configs.items()})
    del inner
    print("Frozen configurations:", {name: decode(c) for name, c in configs.items()}, flush=True)
    matrices = {fold.name: prepare(market, features, ids, fold) for fold in FOLDS}
    hist_metrics, hist = historical_evaluation(matrices, configs, output)
    del matrices
    print("Historical comparison:\n", hist.to_string(), flush=True)
    phase2 = phase2_evaluation(market, load_global(BASE), ids, configs, output)
    print("Phase 2 comparison:\n", phase2.to_string(), flush=True)
    paired = []
    cells = hist_metrics.pivot(index=["fold", "seed"], columns="arm", values="official_score")
    for arm in ("MLP-random", "MLP-GA"):
        delta = cells[arm] - cells["MLP-baseline"]
        paired.append({"arm": arm, "mean_delta": float(delta.mean()), "wins_of_15": int(delta.gt(0).sum()),
                      "worst_year_delta": float(delta.groupby("fold").mean().min())})
    pd.DataFrame(paired).to_csv(output / "historical_paired.csv", index=False)
    paired_intervals(market, output)
    write_json(output / "manifest.json", {"search_periods": [s.name for s in SEARCH_SPLITS], "outer_validation": [s.name for s in FOLDS],
        "search_budget_per_method": POPULATION * GENERATIONS, "population": POPULATION, "generations": GENERATIONS,
        "search_seed": SEARCH_SEED, "outer_seeds": list(E1_SEEDS), "fitness": "0.75 mean annual official score + 0.25 worst annual official score",
        "genetic_search_space": GENES, "baseline_source": "members/jianxuan/stage6/no_top_half.py and stage4/s4_4_mlp_blend.py",
        "baseline_params": MLP_PARAMS, "target": "plain adjusted intraday return, training 1st/99th percentile clipping, scaled by 100",
        "phase2": "retrospective diagnostic, corrected October refit, seed 42, 26 dates", "scikit_learn": sklearn.__version__,
        "outputs_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "local/ga_v1")
    run(parser.parse_args().output)
