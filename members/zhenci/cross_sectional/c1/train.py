"""Fit the four fixed C1 components per historical cutoff and for October 2026."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

from c1_common import (BASE, CONFIG, DATASETS, DESIGN, HISTORY, HERE, KEYS, MODELS, ROOT, W4_BASE, align,
                       digest, read_json, roster, table, write_json)
from c1_model import SCHEMA, Preprocessor, complete_roster, components, representations
from members.zhenci.ridge_regression.w3.train import load_training, validate_training
from members.zhenci.ridge_regression.w4.train import fit_weighted, weights_for
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, PARAMS
from shared.data_loader import load_global, load_market
from shared.evaluation import CLOSE, OPEN
from shared.features import load_f0_dataset
from shared.preprocessing import F0_FEATURES

CODE = (HERE / "c1_model.py", ROOT / "shared/features.py", ROOT / "shared/preprocessing.py",
        ROOT / "members/zhenci/ridge_regression/data_compatibility/w3_import.py")


def fit_cutoff(directory, tag, cutoff, raw, target, source_market, source_global, ids, universe, reference_delta):
    target = align(raw, target, exact=True)
    realized = validate_training(raw, target, cutoff, universe)
    recent = source_market.loc[source_market.date.le(cutoff)]
    index = source_global.loc[source_global.date.le(cutoff)]
    named, restored = complete_roster(raw, raw.date, ids, recent, index)
    market, stock, coverage = representations(raw, named, ids)
    labels, counts = components(target, ids)
    if counts.target_outcomes.eq(0).any():
        raise ValueError("A training date lacks target outcomes. Matched uniform reference needs reconciliation on the reduced keys.")
    if len(labels) != len(raw) or not labels[KEYS].equals(stock[KEYS]):
        raise ValueError("Component labels and training keys disagree")
    mu = market.date.map(counts.set_index("date").mu).to_numpy()
    residual = labels.residual.to_numpy()
    delta = float(DELTA_MULTIPLIER * np.abs(realized).mean())
    np.testing.assert_allclose(delta, reference_delta, atol=1e-14, rtol=0)
    directory.mkdir()
    merged_coverage = coverage.merge(counts[["date", "target_outcomes"]], on="date", validate="one_to_one")
    merged_coverage["reconstructed_f0_keys"] = merged_coverage.date.map(restored.groupby("date").size()).fillna(0).astype(int)
    merged_coverage.to_csv(directory / "training_coverage.csv", index=False)
    restored.to_csv(directory / "restored_feature_keys.csv", index=False)
    stats, coefficients, hashes, schemas = [], [], {}, {}
    for part, frame, truth in (("market", market, mu), ("stock", stock, residual)):
        started = perf_counter()
        pre = Preprocessor(part).fit(frame)
        matrix = pre.transform(frame)
        pre_time = perf_counter() - started
        schemas[part] = {"logical": [*SCHEMA[part][0], SCHEMA[part][1]], "encoded": matrix.columns.tolist()}
        prep_file = directory / f"{part}_preprocessor.json"
        write_json(prep_file, pre.state)
        hashes[prep_file.name] = digest(prep_file)
        for half in ("uniform", "recent"):
            w = np.ones(len(frame), dtype=np.float64) if half == "uniform" else weights_for(
                frame.date, cutoff, DESIGN["recency_half_life_years"])[1]
            model, seconds = fit_weighted(matrix, truth, w)
            path = directory / f"{part}_{half}.joblib"
            joblib.dump(model, path)
            hashes[path.name] = digest(path)
            daily = pd.Series(w).groupby(frame.date.reset_index(drop=True)).sum().to_numpy()
            stats.append({"scope": tag, "component": part, "weight": half, "rows": len(matrix), "dates": frame.date.nunique(),
                          "ess": float(w.sum() ** 2 / np.square(w).sum()),
                          "date_ess": float(daily.sum() ** 2 / np.square(daily).sum()), "fit_seconds": seconds,
                          "preprocess_seconds": pre_time, "solver": model.solver_})
            coefficients.extend({"scope": tag, "component": part, "weight": half, "feature": name, "coef": coef}
                                for name, coef in zip([*matrix.columns, "intercept"], [*model.coef_, model.intercept_]))
    flag = labels.stock_id.isin(ids)
    state = {"scope": tag, "cutoff": cutoff, "last_training_date": raw.date.max().date().isoformat(),
             "stock_rows": len(stock), "market_rows": len(market), "target_outcome_partial_days": int(counts.target_outcomes.lt(len(ids)).sum()),
             "excluded_training_days": 0, "reconstructed_feature_only_keys": len(restored), "target_stock_ids": ids,
             "residual_target_mean_target_universe": float(labels.loc[flag, "residual"].mean()),
             "residual_target_mean_other_stocks": float(labels.loc[~flag, "residual"].mean()), "delta": delta,
             "raw_f0_fields": list(F0_FEATURES), "schema": schemas, "model_files_sha256": hashes,
             "training_key_sha256": sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest(),
             "target_sha256": sha256(target[KEYS + ["realized_return"]].to_csv(index=False).encode()).hexdigest()}
    write_json(directory / "manifest.json", state)
    gaps = pd.concat([part[list(schema[0])].isna().mean().rename_axis("feature").reset_index(name="missing_rate").assign(component=name)
                      for name, part, schema in (("market", market, SCHEMA["market"]), ("stock", stock, SCHEMA["stock"]))])
    print(f"{tag}: {len(market):,} market dates, {len(stock):,} stock rows; four fitted components", flush=True)
    return stats, coefficients, gaps.assign(scope=tag)


def run(output):
    ids, universe = roster()
    original, globals_ = load_market(BASE), load_global(BASE)
    raw, target, prepared, data_hash = load_training(DATASETS, "W3-2")
    base = read_json(W4_BASE / "frozen/manifest.json")
    w3_fit = read_json(W4_BASE.parent.parent / "w3/local/frozen/W3-2/manifest.json")
    if (len(raw) != DESIGN["training_rows"] or raw.date.max() != pd.Timestamp(DESIGN["last_training_date"])
            or prepared["cutoff"] != DESIGN["cutoff"] or base["dataset_manifest_sha256"] != data_hash
            or prepared["sha256"] != w3_fit["dataset_inputs_sha256"]
            or base["training_key_sha256"] != sha256(raw[KEYS].to_csv(index=False).encode()).hexdigest()):
        raise ValueError("C1 input dataset does not match the verified W3/W4 October training data")
    windows_path = HISTORY / "windows.csv"
    windows = pd.read_csv(windows_path).loc[lambda x: x.arm.eq("W4-3")]
    if windows.scope.tolist() != ["2023_october", "2024_october", "2025_october"]:
        raise ValueError("Expected exact historical October windows")
    archived_f0 = load_f0_dataset(BASE / "processed/f0.csv")
    original_y = original[KEYS].assign(realized_return=(original[CLOSE] - original[OPEN]) / original[OPEN], y=original.y)
    output.mkdir(parents=True, exist_ok=False)
    stats, coef, missing, hashes = [], [], [], {}
    for row in windows.itertuples():
        prior = archived_f0.loc[archived_f0.date.le(row.cutoff)].reset_index(drop=True)
        if len(prior) != row.training_rows or prior.date.max() != pd.Timestamp(row.last_training_date):
            raise ValueError("C1 historical training window differs from W4")
        labels = original_y.loc[original_y.date.le(row.cutoff)]
        result = fit_cutoff(output / row.scope, row.scope, row.cutoff, prior, labels, original, globals_, ids, universe, row.delta)
        s, c, m = result
        stats.extend(s)
        coef.extend(c)
        missing.append(m)
        hashes[row.scope] = digest(output / row.scope / "manifest.json")
    # All roster gaps in the final dataset belong to dates in the original ZIP.
    absent_dates = raw.loc[raw.stock_id.isin(ids)].groupby("date").size()
    if absent_dates[absent_dates.ne(len(ids))].index.max() > original.date.max():
        raise ValueError("Expected a source bundle for later missing roster features")
    s, c, m = fit_cutoff(output / "final", "final", DESIGN["cutoff"], raw, target, original, globals_, ids, universe, w3_fit["delta"])
    stats.extend(s)
    coef.extend(c)
    missing.append(m)
    hashes["final"] = digest(output / "final/manifest.json")
    pd.DataFrame(stats).to_csv(output / "component_fits.csv", index=False)
    pd.DataFrame(coef).to_csv(output / "coefficients.csv", index=False)
    pd.concat(missing).to_csv(output / "training_missingness.csv", index=False)
    write_json(output / "manifest.json", {"config_sha256": digest(CONFIG), "prepared_october_dataset_sha256": data_hash,
        "historical_windows_sha256": digest(windows_path), "historical_f0_sha256": digest(BASE / "processed/f0.csv"),
        "cutoff_manifests_sha256": hashes, "ridge": PARAMS, "feature_code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in CODE},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "phase1": "training overlap / not applicable"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODELS)
    run(parser.parse_args().output)
