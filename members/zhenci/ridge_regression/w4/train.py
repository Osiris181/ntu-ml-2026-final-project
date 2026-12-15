"""Verify W3-2 uniform parity and freeze the two weighted Ridge fits."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from settings import ARMS, CONFIG, DESIGN, EXT, EXT_ARMS, EXT_CONFIG, EXT_MODELS, MODELS, ROOT, W3_LOCAL
from common import BASE, DATASETS, KEYS, align, digest, read_json, table, write_json
from members.zhenci.ridge_regression.w3.train import load_training, validate_training
from members.zhenci.ridge_regression.l3.export_phase2 import ARTIFACT
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, PARAMS
from shared.data_loader import load_metadata
from shared.preprocessing import BaselinePreprocessor, F0_FEATURES


def weights_for(dates, cutoff, years):
    dates = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"))
    end = pd.Timestamp(cutoff)
    if (dates.empty or dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize())
            or pd.isna(end) or end != end.normalize() or end.tz is not None
            or not np.isfinite(years) or years <= 0):
        raise ValueError("Expected nonempty whole calendar dates and a positive half-life")
    age = (end - dates).days.to_numpy(dtype=np.float64)
    if (age < 0).any():
        raise ValueError("Future dates cannot receive training weights")
    raw = np.exp2(-age / (DESIGN["days_per_year"] * years))
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Nonfinite or nonpositive recency weight")
    normalized = raw / raw.mean()
    if not np.isfinite(normalized).all() or (normalized <= 0).any():
        raise ValueError("Invalid normalized weight")
    np.testing.assert_allclose(normalized.mean(), 1., atol=1e-14, rtol=0)
    return raw, normalized


def fit_weighted(x, r, w):
    if (len(x) != len(r) or len(r) != len(w) or not x.index.equals(pd.RangeIndex(len(x)))
            or not np.isfinite(r).all() or not np.isfinite(w).all() or (w <= 0).any()):
        raise ValueError("Invalid ordered training matrix, targets or weights")
    start = perf_counter()
    with threadpool_limits(limits=2):
        model = Ridge(**PARAMS).fit(x, r, sample_weight=w)
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_):
        raise ValueError("Nonfinite Ridge coefficients")
    return model, perf_counter() - start


def weight_stats(arm, dates, raw, weights, period, *, quarterly=False):
    date_weights = pd.DataFrame({"date": dates, "raw": raw, "weight": weights})
    group = "quarter" if quarterly else "year"
    date_weights[group] = (date_weights.date.dt.to_period("Q").astype(str) if quarterly else date_weights.date.dt.year)
    stats = date_weights.groupby(group).agg(rows=("date", "size"), raw_mean=("raw", "mean"), raw_min=("raw", "min"),
        raw_max=("raw", "max"), normalized_mean=("weight", "mean"), normalized_min=("weight", "min"),
        normalized_max=("weight", "max"), weight_sum=("weight", "sum"), dates=("date", "nunique")).reset_index()
    stats["weight_share"] = stats.weight_sum / weights.sum()
    by_day = date_weights.groupby("date").weight.sum().to_numpy()
    info = {"arm": arm, "period": period, "rows": len(dates), "dates": len(by_day),
            "row_ess": float(weights.sum() ** 2 / np.square(weights).sum()),
            "date_ess": float(by_day.sum() ** 2 / np.square(by_day).sum())}
    return stats.assign(arm=arm, period=period), info


def verify_uniform(ordinary, frozen, pre, directory, p2, outcomes):
    f0 = table(directory / "phase2_november_corrected_f0.csv")
    for day in ("2026-12-01", "2026-12-02"):
        f0 = pd.concat([f0, table(directory / f"saved_{day}_corrected_f0.csv")], ignore_index=True)
    archive = table(p2)
    archive = archive.loc[archive.arm.eq("W3-2-B")]
    raw = align(archive, f0, exact=True)
    transformed = pre.transform(raw)
    expected = frozen.predict(transformed)
    candidate = ordinary.predict(transformed)
    limit = archive.decision_threshold.to_numpy()
    np.testing.assert_allclose(candidate, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(candidate, archive.predicted_return, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(candidate > limit, archive.predicted_y)
    results = []
    daily = pd.read_csv(outcomes, parse_dates=["date"])
    for scope, dates in read_json(outcomes.parent / "manifest.json")["phase2_scopes"].items():
        saved = daily.loc[daily.scope.eq(scope) & daily.arm.eq("W3-2-B")].set_index("date")
        selected = archive.date.isin(pd.to_datetime(dates))
        if not np.array_equal((candidate[selected] > limit[selected]).astype(int), archive.loc[selected, "predicted_y"]):
            raise ValueError("Uniform control binary replay differs")
        # With verified identical 50-stock keyed binary vectors, the exact same
        # realized-price scores are reproduced in score.py for every saved session.
        results.append({"scope": scope, "rows": int(selected.sum()), "binary_mismatches": 0,
                        "cumulative_w3_2_reference": float(saved.official_score.sum())})
    return {"maximum_abs_return_discrepancy": float(np.max(np.abs(candidate - expected))),
            "prediction_keys": len(archive), "scope_verification": results}


def run(output, arms=ARMS, config=CONFIG):
    if output.exists():
        raise FileExistsError(output)
    if DESIGN["ridge"] != PARAMS:
        raise ValueError("W4 Ridge parameters differ from L3")
    frozen_dir = W3_LOCAL / "frozen/W3-2"
    lineage = read_json(W3_LOCAL / "frozen/manifest.json")
    old = read_json(frozen_dir / "manifest.json")
    if digest(frozen_dir / "manifest.json") != lineage["model_manifests"]["W3-2"]:
        raise ValueError("W3-2 frozen manifest changed")
    if any(digest(frozen_dir / f) != h for f, h in old["file_sha256"].items()):
        raise ValueError("W3-2 frozen artifact changed")
    if any(digest(ROOT / file) != h for file, h in old["feature_source_sha256"].items()):
        raise ValueError("W3 source definitions changed")
    _, universe = load_metadata(BASE)
    raw, target, dataset, dataset_hash = load_training(DATASETS, "W3-2")
    cutoff = DESIGN["cutoff"]
    r = validate_training(raw, target, cutoff, universe)
    key_hash = sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest()
    if (len(raw) != DESIGN["rows"] or raw.date.max() != pd.Timestamp(DESIGN["last_training_session"])
            or old["train_end"] != cutoff or old["training_key_sha256"] != key_hash or old["dataset_manifest_sha256"] != dataset_hash
            or old["dataset_inputs_sha256"] != dataset["sha256"] or old["scikit_learn"] != sklearn.__version__
            or old["params"] != PARAMS or old["features"] != list(F0_FEATURES) or old["primary_rule"] != "B"
            or old["sample_weighting"] != "uniform" or old["delta"] != DELTA_MULTIPLIER * np.abs(r).mean()):
        raise ValueError("W3-2 lineage or fixed fit setting differs")
    saved_state = read_json(frozen_dir / "preprocessor.json")
    if BaselinePreprocessor().fit(raw).to_state() != saved_state:
        raise ValueError("Unweighted training-only preprocessing differs from W3-2")
    pre = BaselinePreprocessor.from_state(saved_state)
    x = pre.transform(raw)
    frozen = joblib.load(frozen_dir / "model.joblib")
    if x.columns.tolist() != old["encoded_feature_order"] or list(frozen.feature_names_in_) != x.columns.tolist():
        raise ValueError("Encoded feature order differs from W3-2")
    ordinary, duration = fit_weighted(x, r, np.ones(len(raw), dtype=np.float64))
    np.testing.assert_allclose(ordinary.coef_, frozen.coef_, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ordinary.intercept_, frozen.intercept_, atol=1e-12, rtol=0)
    replay = W3_LOCAL / "predictions/phase2_predictions.csv"
    if digest(replay) != read_json(replay.parent / "manifest.json")["predictions_sha256"][replay.name]:
        raise ValueError("W3 predictions have changed")
    parity = verify_uniform(ordinary, frozen, pre, DATASETS.parent / "w3_audit", replay, W3_LOCAL / "scores/phase2_daily.csv")
    parity["fit_seconds"] = duration
    output.mkdir(parents=True)
    write_json(output / "uniform_parity.json", parity)
    weights, ess, coefficients, hashes = [], [], [], {}
    for arm, years in arms.items():
        w, normalized = weights_for(raw.date, cutoff, years)
        model, seconds = fit_weighted(x, r, normalized)
        stats, info = weight_stats(arm, raw.date, w, normalized, "final_2026")
        weights.append(stats)
        ess.append(info)
        folder = output / arm
        folder.mkdir()
        joblib.dump(model, folder / "model.joblib")
        # Persist the exact W3-2 preprocessing bytes.
        (folder / "preprocessor.json").write_bytes((frozen_dir / "preprocessor.json").read_bytes())
        c = pd.DataFrame({"arm": arm, "feature": list(model.feature_names_in_), "uniform": frozen.coef_, "weighted": model.coef_})
        c = pd.concat([c, pd.DataFrame({"arm": [arm], "feature": ["intercept"], "uniform": [frozen.intercept_], "weighted": [model.intercept_]})])
        coefficients.append(c.assign(delta=lambda x: x.weighted - x.uniform))
        meta = {**old, "candidate": arm, "half_life_years": years, "sample_weighting": "mean-one calendar-day exponential",
                "intercept": float(model.intercept_), "solver_used": getattr(model, "solver_", "unavailable"),
                "fit_seconds": seconds, "file_sha256": {f: digest(folder / f) for f in ("model.joblib", "preprocessor.json")}}
        write_json(folder / "manifest.json", meta)
        hashes[arm] = digest(folder / "manifest.json")
        print(f"Frozen {arm} on {len(raw):,} rows, fit {seconds:.2f}s", flush=True)
    pd.concat(weights, ignore_index=True).to_csv(output / "yearly_weights.csv", index=False)
    pd.DataFrame(ess).to_csv(output / "effective_sample_size.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(output / "coefficients.csv", index=False)
    if config == EXT_CONFIG:
        all_yearly, quarterly, all_ess = [], [], []
        for arm, years in {"W3-2": None, **ARMS, **arms}.items():
            if years is None:
                w = normalized = np.ones(len(raw), dtype=np.float64)
            else:
                w, normalized = weights_for(raw.date, cutoff, years)
            annual, info = weight_stats(arm, raw.date, w, normalized, "final_2026")
            quarter, _ = weight_stats(arm, raw.date, w, normalized, "final_2026", quarterly=True)
            all_yearly.append(annual)
            quarterly.append(quarter)
            all_ess.append(info)
        pd.concat(all_yearly, ignore_index=True).to_csv(output / "all_yearly_weights.csv", index=False)
        pd.concat(quarterly, ignore_index=True).to_csv(output / "all_quarterly_weights.csv", index=False)
        pd.DataFrame(all_ess).to_csv(output / "all_effective_sample_size.csv", index=False)
    write_json(output / "manifest.json", {"model_manifests": hashes, "config_sha256": digest(config),
        "base_config_sha256": digest(CONFIG),
        "dataset_manifest_sha256": dataset_hash, "w3_2_sha256": digest(frozen_dir / "manifest.json"),
        "l3_manifest_sha256": digest(ARTIFACT / "manifest.json"), "training_key_sha256": key_hash,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "phase1": "training overlap / not applicable"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    if args.extension:
        run(args.output or EXT_MODELS, EXT_ARMS, EXT_CONFIG)
    else:
        run(args.output or MODELS)
