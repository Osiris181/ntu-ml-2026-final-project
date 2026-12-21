"""Matched MLP disclosure-count and headline-sentiment ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from members.zhenci.mlp.experiment import (BASE, BASELINE, CONFIG, TARGET_SCALE, digest, fit_predict, score, write_json)
from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import FinalPreprocessor, intraday_returns, training_target
from shared.data_loader import KEYS, load_metadata, validate_keys
from shared.evaluation import CLOSE, OPEN, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import E1_SEEDS, FOLDS, split_market
from shared.submission import load_submission_template
from shared.updated_features import load_updated_market
from members.zhenci.xgboost.e1.predict_e1 import require_template_features

MIDNIGHT = ROOT / "members/zhenci/external_information/midnight"
MATRIX = MIDNIGHT / "n1_mops/local/features_v1"
REPLAY_INPUTS = MIDNIGHT / "n1_mops/local/phase2_replay/inputs"
MLP = HERE / "local/ga_v1"
EARLIER_REPLAY = ROOT / "results/phase2_2026-12-21"
COUNTS = tuple(f"mops_{measure}_{days}d" for measure in ("count", "missing") for days in (1, 3, 5))
SENTIMENT = tuple(f"mops_{measure}_{days}d" for measure in ("mean_pos", "mean_neg", "sentiment_available") for days in (1, 3, 5))
ARMS = {"MLP-baseline": (), "MLP-counts": COUNTS, "MLP-sentiment": (*COUNTS, *SENTIMENT)}


def read_table(path):
    frame = pd.read_csv(path, dtype={"stock_id": str}, parse_dates=["date"])
    return frame


def checked_features():
    archived = json.loads((MIDNIGHT / "combined/local/training/manifest.json").read_text())
    paths = {"N1-MOPS": MATRIX / "n1_features.csv", "N2-MOPS-retrospective": MATRIX / "n2_retrospective_features.csv"}
    frames = {}
    for name, path in paths.items():
        if digest(path) != archived["mops_features"][name]:
            raise ValueError(f"Archived MOPS feature hash changed: {name}")
        frames[name] = read_table(path)
        validate_keys(frames[name])
    primary = frames["N2-MOPS-retrospective"]
    assert primary.columns.tolist() == [*KEYS, *COUNTS, *SENTIMENT]
    pd.testing.assert_frame_equal(frames["N1-MOPS"], primary[[*KEYS, *COUNTS]])
    build = json.loads((MATRIX / "build_manifest.json").read_text())
    assert build["complete_collection_pass"] and build["explicit_empty_query_check"]["calibrated"]
    state = json.loads((MATRIX / "sentiment_manifest.json").read_text())
    assert state["failures"] == 0 and state["titles"] == state["successes"]
    return primary, {name: digest(path) for name, path in paths.items()}


def join_external(raw, external):
    assert not raw.duplicated(KEYS).any() and not external.duplicated(KEYS).any()
    joined = raw.merge(external, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True)
    if not joined.pop("_merge").eq("both").all():
        raise ValueError("Cached disclosure data do not cover the requested stock-date keys")
    pd.testing.assert_frame_equal(joined[KEYS], raw[KEYS].reset_index(drop=True))
    return joined


def matrix_for(train, valid, quotes, extras, baseline=None):
    truth, clip = training_target(train, CONFIG)
    pre = FinalPreprocessor(extras, CONFIG.drop).fit(train)
    x, xv = pre.transform(train).to_numpy(), pre.transform(valid).to_numpy()
    if baseline is not None:
        np.testing.assert_array_equal(x[:, :baseline["x"].shape[1]], baseline["x"])
        np.testing.assert_array_equal(xv[:, :baseline["xv"].shape[1]], baseline["xv"])
        np.testing.assert_array_equal(truth * TARGET_SCALE, baseline["y"])
    result = {"x": x, "xv": xv, "y": truth * TARGET_SCALE, "keys": valid[KEYS], "quotes": quotes,
              "clip": clip}
    return result, pre


def historical(market, features, ids, output):
    state = json.loads((MLP / "manifest.json").read_text())
    baseline_metrics = pd.read_csv(MLP / "historical_fold_metrics.csv", dtype={"fold": str})
    for name in ("historical_fold_metrics.csv", "historical_predictions.csv.gz"):
        assert digest(MLP / name) == state["outputs_sha256"][name]
    baseline_pred = read_table(MLP / "historical_predictions.csv.gz").loc[lambda x: x.arm.eq("MLP-baseline")].copy()
    baseline_pred["fold"] = baseline_pred.fold.astype(str)
    results, rows = [], []
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, ids, fold)
        train = join_features(train_rows, features, KEYS + [OPEN, CLOSE])
        valid = join_features(valid_rows, features, KEYS)
        quotes = valid_rows[KEYS + [OPEN, CLOSE]]
        pd.testing.assert_frame_equal(valid[KEYS], quotes[KEYS])
        base, _ = matrix_for(train, valid, quotes, ())
        for seed in E1_SEEDS:
            old = baseline_pred.loc[baseline_pred.fold.eq(fold.name) & baseline_pred.seed.eq(seed)]
            aligned = valid[KEYS].merge(old, on=KEYS, validate="one_to_one")
            assert len(aligned) == len(valid) == len(old)
            result, calls = score(base, aligned.predicted_return.to_numpy())
            np.testing.assert_array_equal(calls.predicted_y, aligned.predicted_y)
            expected = baseline_metrics.loc[baseline_metrics.arm.eq("MLP-baseline") & baseline_metrics.fold.eq(fold.name) & baseline_metrics.seed.eq(seed)]
            np.testing.assert_allclose(result["official_score"], expected.official_score.item(), atol=1e-13, rtol=0)
            rows.append(aligned)
            results.append({"fold": fold.name, "seed": seed, "arm": "MLP-baseline", **result})
        for arm, extras in ARMS.items():
            if not extras:
                continue
            matrix, _ = matrix_for(train, valid, quotes, extras, base)
            for seed in E1_SEEDS:
                _, estimate, elapsed = fit_predict(matrix, BASELINE, seed)
                result, calls = score(matrix, estimate)
                results.append({"fold": fold.name, "seed": seed, "arm": arm, "fit_seconds": elapsed, **result})
                rows.append(calls.assign(fold=fold.name, seed=seed, arm=arm, predicted_return=estimate))
                pd.DataFrame(results).to_csv(output / "historical_fold_metrics.csv", index=False)
                print(f"{fold.name} seed {seed} {arm}: {result['official_score']*1e4:+.2f} bps ({elapsed:.1f}s)", flush=True)
    metrics = pd.DataFrame(results)
    pred = pd.concat(rows, ignore_index=True)
    assert metrics.groupby("arm").size().eq(15).all()
    assert metrics.pivot(index=["fold", "seed"], columns="arm", values="n_eval").nunique(axis=1).eq(1).all()
    years = metrics.groupby(["arm", "fold"]).official_score.mean().unstack()
    summary = years.assign(mean_score=years.mean(axis=1), worst_year=years.min(axis=1),
                           year_std=years.std(axis=1, ddof=0), after_checkpoint_mean=years[["2024", "2025"]].mean(axis=1))
    summary = summary.join(metrics.groupby("arm").accuracy.mean()).sort_values("mean_score", ascending=False)
    metrics.to_csv(output / "historical_fold_metrics.csv", index=False)
    pred.to_csv(output / "historical_predictions.csv.gz", index=False, compression="gzip")
    summary.to_csv(output / "historical_summary.csv")
    return pred, summary


def november(market, features, output):
    # December material is not present in the cached external-feature panel, and
    # the cached historical MOPS data cannot support the October-refit policy.
    external_manifest = json.loads((MIDNIGHT / "combined/local/phase2_predictions/manifest.json").read_text())
    for name in ("f0.csv", "mops.csv", "keys.csv", "manifest.json"):
        assert digest(REPLAY_INPUTS / name) == external_manifest["input_hashes"][name]
    valid = join_external(read_table(REPLAY_INPUTS / "f0.csv"), read_table(REPLAY_INPUTS / "mops.csv"))
    ids, universe = load_metadata(BASE)
    assert len(valid) == 550 and valid.groupby("date").size().eq(50).all() and set(valid.stock_id) == set(ids)
    train = join_features(market.loc[market.date.le("2025-12-31")], features, KEYS + [OPEN, CLOSE])
    assert len(train) == 145847 and train.date.max() < valid.date.min()
    update = ROOT / "updated_data_21_Dec/data"
    later = load_updated_market(update, universe)
    quotes = valid[KEYS].merge(later[KEYS + [OPEN, CLOSE]], on=KEYS, validate="one_to_one")
    assert len(quotes) == len(valid)
    base, _ = matrix_for(train, valid, quotes, ())
    final = output / "frozen"
    final.mkdir()
    preds, files = [], {}
    for arm, extras in ARMS.items():
        matrix, pre = matrix_for(train, valid, quotes, extras, base)
        model, estimate, elapsed = fit_predict(matrix, BASELINE, 42)
        result, calls = score(matrix, estimate)
        preds.append(calls.assign(arm=arm, predicted_return=estimate))
        paths = (final / f"{arm}.joblib", final / f"{arm}_preprocessor.joblib")
        joblib.dump(model, paths[0])
        joblib.dump(pre, paths[1])
        files[arm] = {p.name: digest(p) for p in paths}
        print(f"November {arm}: {result['official_score']*1e4:+.2f} bps ({elapsed:.1f}s)", flush=True)
    predictions = pd.concat(preds, ignore_index=True)
    old_meta = json.loads((EARLIER_REPLAY / "manifest.json").read_text())
    old_path = EARLIER_REPLAY / "predictions.csv"
    assert digest(old_path) == old_meta["output_sha256"][old_path.name]
    old = read_table(old_path)
    previous_mlp_path = MLP / "phase2_predictions.csv"
    assert digest(previous_mlp_path) == json.loads((MLP / "manifest.json").read_text())["outputs_sha256"][previous_mlp_path.name]
    october = read_table(previous_mlp_path).loc[lambda x: x.arm.eq("MLP-baseline")].assign(arm="MLP-baseline-October")
    external_path = MIDNIGHT / "combined/local/phase2_predictions/predictions.csv"
    assert digest(external_path) == external_manifest["prediction_sha256"]
    external = read_table(external_path).loc[lambda x: x.arm.isin(["N1-MOPS-B", "N2-MOPS-retrospective-B"])]
    controls = pd.concat([old[KEYS + ["arm", "predicted_y"]], october[KEYS + ["arm", "predicted_y"]],
                          external[KEYS + ["arm", "predicted_y"]]], ignore_index=True)
    controls = controls.loc[controls.date.isin(valid.date.unique())]
    panel = pd.concat([predictions, controls], ignore_index=True)
    daily = []
    for (arm, date), group in panel.groupby(["arm", "date"]):
        assert len(group) == 50
        result = evaluate_predictions(quotes.loc[quotes.date.eq(date)], group[KEYS + ["predicted_y"]])
        daily.append({"arm": arm, "date": date, **result, "predicted_up_rate": group.predicted_y.mean()})
    daily = pd.DataFrame(daily)
    assert daily.groupby("arm").size().eq(11).all()
    summary = daily.groupby("arm").agg(mean_score=("official_score", "mean"), accuracy=("accuracy", "mean"),
              daily_std=("official_score", "std"), predicted_up_rate=("predicted_up_rate", "mean")).sort_values("mean_score", ascending=False)
    predictions.to_csv(output / "november_predictions.csv", index=False)
    daily.to_csv(output / "november_daily.csv", index=False)
    summary.to_csv(output / "november_summary.csv")
    write_json(final / "manifest.json", {"training_cutoff": "2025-12-31", "training_rows": len(train), "seed": 42,
        "target_scale": TARGET_SCALE, "clipping": base["clip"], "fields": ARMS, "model_hashes": files,
        "source": "cached MOPS disclosure headline features, exclusive midnight Taipei cutoff"})
    return predictions, daily, summary, quotes, valid


def comparisons(pred, n_daily, n_predictions, n_quotes, market, features, n_features, output):
    historical_actual = market[KEYS].assign(r=intraday_returns(market))
    hist = pred.merge(historical_actual, on=KEYS, validate="many_to_one")
    assert len(hist) == len(pred)
    hist["score"] = (2 * hist.predicted_y - 1) * hist.r
    h = hist.groupby(["fold", "date", "seed", "arm"]).score.mean().groupby(["fold", "date", "arm"]).mean().unstack("arm")
    rng = np.random.default_rng(42)

    def draws(n, block):
        starts = rng.integers(n - block + 1, size=(10000, (n + block - 1) // block))
        return (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :n]

    groups = []
    for fold, rows in h.groupby(level="fold"):
        weights = hist.loc[hist.arm.eq("MLP-baseline") & hist.seed.eq(42) & hist.fold.eq(fold)].groupby("date").size()
        weights = weights.reindex(rows.index.get_level_values("date")).to_numpy()
        groups.append((rows, weights, draws(len(rows), 5)))
    november_scores = n_daily.pivot(index="date", columns="arm", values="official_score")
    n_draws = draws(len(november_scores), 3)
    contrasts = []
    for arm, ref in (("MLP-counts", "MLP-baseline"), ("MLP-sentiment", "MLP-baseline"), ("MLP-sentiment", "MLP-counts")):
        means, distributions = [], []
        for rows, weights, index in groups:
            delta = rows[arm].sub(rows[ref]).to_numpy()
            means.append(np.average(delta, weights=weights))
            distributions.append(np.average(delta[index], weights=weights[index], axis=1))
        low, high = np.quantile(np.mean(distributions, axis=0), [.025, .975])
        contrasts.append({"scope": "historical", "arm": arm, "reference": ref, "mean_delta": np.mean(means),
                          "lower_95": low, "upper_95": high, "winning_years": int(np.sum(np.asarray(means) > 0))})
        nd = november_scores[arm].sub(november_scores[ref]).to_numpy()
        low, high = np.quantile(nd[n_draws].mean(axis=1), [.025, .975])
        contrasts.append({"scope": "november", "arm": arm, "reference": ref, "mean_delta": nd.mean(),
                          "lower_95": low, "upper_95": high, "winning_days": int((nd > 0).sum())})
    result = pd.DataFrame(contrasts)
    result.to_csv(output / "paired_intervals.csv", index=False)

    # Coverage-conditioned diagnostics group by a feature known before prediction.
    available = "mops_sentiment_available_5d"
    history = hist.merge(features[KEYS + [available]], on=KEYS, validate="many_to_one")
    nov = n_predictions.merge(n_quotes[KEYS].assign(r=intraday_returns(n_quotes)), on=KEYS, validate="many_to_one")
    nov = nov.merge(n_features[KEYS + [available]], on=KEYS, validate="many_to_one")
    nov["score"] = (2 * nov.predicted_y - 1) * nov.r
    coverage = pd.concat([history.assign(scope="historical"), nov.assign(scope="november")])
    conditional = coverage.groupby(["scope", "arm", available]).agg(rows=("score", "size"), mean_score=("score", "mean")).reset_index()
    conditional.to_csv(output / "sentiment_coverage_scores.csv", index=False)
    return result, conditional


def phase1_replay(market, matrix, output):
    """Additional local comparison on all 84 Phase 1 dates with the same frozen fits."""
    ids, universe = load_metadata(BASE)
    template = ROOT / "sample_submission.csv"
    stocks, dates = load_submission_template(template, ids)
    assert len(dates) == 84
    archive = MIDNIGHT / "combined/local/phase1_predictions/manifest.json"
    assert digest(template) == json.loads(archive.read_text())["template_sha256"]
    f0 = BASE / "processed/f0_with_updates.csv"
    valid = join_external(require_template_features(load_f0_dataset(f0), stocks, dates), matrix)
    updated = load_updated_market(ROOT / "updated_data_7_Nov/data", universe)
    prices = pd.concat([market[KEYS + [OPEN, CLOSE]], updated[KEYS + [OPEN, CLOSE]]], ignore_index=True)
    quotes = valid[KEYS].merge(prices, on=KEYS, validate="one_to_one")
    assert len(quotes) == len(valid) == 4200
    state = json.loads((output / "frozen/manifest.json").read_text())
    forecasts, results, daily = [], [], []
    for arm, extras in ARMS.items():
        model_path = output / "frozen" / f"{arm}.joblib"
        pre_path = output / "frozen" / f"{arm}_preprocessor.joblib"
        for path in (model_path, pre_path):
            assert digest(path) == state["model_hashes"][arm][path.name]
        pre, model = joblib.load(pre_path), joblib.load(model_path)
        assert pre.extra == extras
        values = model.predict(pre.transform(valid).to_numpy()) / TARGET_SCALE
        rows = valid[KEYS].assign(arm=arm, predicted_return=values, predicted_y=(values > 0).astype(int))
        result = evaluate_predictions(quotes, rows[KEYS + ["predicted_y"]])
        forecasts.append(rows)
        results.append({"arm": arm, **result, "predicted_up_rate": rows.predicted_y.mean()})
        for date, day in rows.groupby("date"):
            day_result = evaluate_predictions(quotes.loc[quotes.date.eq(date)], day[KEYS + ["predicted_y"]])
            daily.append({"arm": arm, "date": date, **day_result})
    summary = pd.DataFrame(results).sort_values("official_score", ascending=False)
    days = pd.DataFrame(daily)
    scores = days.pivot(index="date", columns="arm", values="official_score")
    assert len(scores) == 84
    rng = np.random.default_rng(42)
    starts = rng.integers(len(scores) - 4, size=(10000, (len(scores) + 4) // 5))
    indices = (starts[..., None] + np.arange(5)).reshape(len(starts), -1)[:, :len(scores)]
    contrasts = []
    for arm, ref in (("MLP-counts", "MLP-baseline"), ("MLP-sentiment", "MLP-baseline"), ("MLP-sentiment", "MLP-counts")):
        delta = scores[arm].sub(scores[ref]).to_numpy()
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        contrasts.append({"arm": arm, "reference": ref, "mean_delta": delta.mean(), "lower_95": low, "upper_95": high,
                          "winning_days": int((delta > 0).sum())})
    pd.concat(forecasts, ignore_index=True).to_csv(output / "phase1_predictions.csv", index=False)
    summary.to_csv(output / "phase1_summary.csv", index=False)
    days.to_csv(output / "phase1_daily.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "phase1_paired.csv", index=False)
    print("Local Phase 1 comparison:\n", summary.to_string(index=False), flush=True)
    return summary


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    matrix, hashes = checked_features()
    market, stock_features = training_features(BASE)
    stock_features = stock_features.loc[stock_features.date.le("2025-12-31")].reset_index(drop=True)
    features = join_external(stock_features, matrix)
    ids, _ = load_metadata(BASE)
    pred, summary = historical(market, features, ids, output)
    print("Historical comparison:\n", summary.to_string(), flush=True)
    nov_pred, daily, nov_summary, quotes, valid = november(market, features, output)
    result, conditional = comparisons(pred, daily, nov_pred, quotes, market, features, valid, output)
    phase1_replay(market, matrix, output)
    print("November comparison:\n", nov_summary.to_string(), flush=True)
    print(result.to_string(index=False), flush=True)
    print(conditional.to_string(index=False), flush=True)
    write_json(output / "manifest.json", {"method": "fixed original MLP architecture, only append disclosure feature blocks",
        "arms": ARMS, "historical_seeds": list(E1_SEEDS), "historical_folds": [f.name for f in FOLDS],
        "november_training_cutoff": "2025-12-31", "november_seed": 42,
        "november_evaluation_dates": [d.strftime("%Y-%m-%d") for d in sorted(pd.DatetimeIndex(valid.date.unique()))],
        "temporal_limit": "headline checkpoint released 2023-07-12; retrospective historical features and unverified publication versions",
        "external_feature_hashes": hashes, "sentiment_manifest_sha256": digest(MATRIX / "sentiment_manifest.json"),
        "original_mlp_manifest_sha256": digest(MLP / "manifest.json"),
        "november_feature_manifest_sha256": digest(REPLAY_INPUTS / "manifest.json"),
        "output_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "local/sentiment_v1")
    run(parser.parse_args().output)
