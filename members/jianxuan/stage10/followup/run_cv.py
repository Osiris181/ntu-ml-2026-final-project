"""Fit the registered rank-target comparison and audit grouped permutation importance."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from members.jianxuan.final.features import VSA_KLINE_FEATURES
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN
from members.jianxuan.stage10 import eval_cv, fit_cv as cv
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.splits import E1_SEEDS, FOLDS, split_market

OUT = cv.ROOT / "results/jianxuan_stage10_followup"
ARCHIVE = cv.ROOT / "results/jianxuan_stage10_inputs"
ARMS = ("base", "rank_target")


def rank_target(train):
    returns = pd.Series(cv.intraday_returns(train), index=train.index)
    if not np.isfinite(returns).all():
        raise ValueError("Nonfinite training return")
    grouped = returns.groupby(train["date"])
    n = grouped.transform("size")
    return ((grouped.rank(method="average") - (n + 1) / 2) / n).to_numpy()


def feature_groups(columns):
    groups = {"institutional": ["foreign_ownership", "foreign_net_buy_ratio", "trust_net_buy_ratio",
                                "rank_foreign_net_buy_ratio"], "margin": list(MARGIN),
              "daytrade": list(DAYTRADE), "candle_volume": list(VSA_KLINE_FEATURES)}
    assigned = {c for fields in groups.values() for c in fields}
    groups["price_activity"] = [c for c in columns if c not in assigned and not c.startswith("stock_id=")]
    return {name: [columns.index(c) for c in fields] for name, fields in groups.items()}


def permutation_drops(model, x_valid, dates, returns, base, columns, fold):
    rng = np.random.default_rng(42)
    days = dates.groupby(dates, sort=True).indices
    baseline = np.mean(np.where(base > 0, returns, -returns))
    groups = feature_groups(columns)
    rows = []
    for rep in range(10):
        permutation = np.empty(len(returns), dtype=int)
        for ix in days.values():
            permutation[ix] = rng.permutation(ix)
        for name, cols in groups.items():
            perturbed = x_valid.copy()
            perturbed[:, cols] = x_valid[np.ix_(permutation, cols)]
            score = model.predict(perturbed)
            official = np.mean(np.where(score > 0, returns, -returns))
            rows.append(dict(fold=fold, seed=42, repeat=rep+1, group=name,
                             n_columns=len(cols), original_score=baseline, permuted_score=official,
                             importance=baseline-official))
    return pd.DataFrame(rows)


def evaluate(frames, output):
    full = pd.concat(frames, ignore_index=True)
    metrics = eval_cv.metrics(full, ["fold", "seed"], ARMS)
    seed_cv = metrics.groupby(["arm", "seed"], as_index=False)["official_score"].mean()
    deployment = full.groupby(["fold", "date", "stock_id"], as_index=False)[["r", *ARMS]].mean()
    deployed = eval_cv.metrics(deployment, ["fold"], ARMS)
    pair = ("rank_target", "base")
    gate = eval_cv.paired_gate(metrics, *pair)
    gate.update(eval_cv.bootstrap_pairs(full, [pair])[pair])
    for arm in ARMS:
        subset = seed_cv.loc[seed_cv.arm == arm, "official_score"]
        gate[arm + "_cv"] = subset.mean()
        gate[arm + "_seed_sd"] = subset.std(ddof=1)
        gate[arm + "_deployment_cv"] = deployed.loc[deployed.arm == arm, "official_score"].mean()
    metrics.to_csv(output / "fold_seed_metrics.csv", index=False)
    seed_cv.to_csv(output / "seed_cv.csv", index=False)
    deployed.to_csv(output / "deployment_fold_metrics.csv", index=False)
    pd.DataFrame([{"candidate": pair[0], **gate}]).to_csv(output / "cv_table.csv", index=False)
    return gate


def run():
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    market = load_market(cv.ROOT / "data")
    market = market[market.date.between("2020-01-01","2025-12-31")].copy()
    global_data = load_global(cv.ROOT / "data")
    target_ids, _ = load_metadata(cv.ROOT / "data")
    hashes = pd.read_csv(ARCHIVE / "sha256.csv").set_index("path").sha256
    with tempfile.TemporaryDirectory() as temp:
        for name in ("margin.csv", "daytrade.csv"):
            data = gzip.decompress((ARCHIVE / (name + ".gz")).read_bytes())
            if hashlib.sha256(data).hexdigest() != hashes["data_finmind/" + name]:
                raise ValueError("FinMind snapshot changed")
            (Path(temp) / name).write_bytes(data)
        features = cv.build_features(market, global_data[global_data.date <= "2025-12-31"], set(),
                                     finmind_dir=Path(temp))
    old = eval_cv.load_parts(cv.OUT / "parts", cv.ROOT / "data")
    run_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prereg_hash = hashlib.sha256(Path(__file__).with_name("PREREG.md").read_bytes()).hexdigest()
    frames, importance, timings = [], [], []
    for fold in FOLDS:
        tr, va = split_market(market, target_ids, fold)
        train = cv.join_features(tr, features, KEYS + ["etl:adj_open","etl:adj_close"])
        valid = cv.join_features(va, features, KEYS)
        x, xv, info = cv.matrices(train, valid, cv.BASE.extra)
        previous = json.loads((cv.OUT / "parts" / f"{fold.name}_42.json").read_text())["base_preprocessing"]
        for key in ("train_input_hash", "valid_input_hash", "columns"):
            if info[key] != previous[key]:
                raise ValueError(f"Design matrix differs from base: {fold.name}/{key}")
        rank = rank_target(train)
        reference = old.loc[old.fold.eq(fold.name) & old.seed.eq(42)]
        if not reference[KEYS].reset_index(drop=True).equals(valid[KEYS]):
            raise ValueError("Base row order differs from validation")
        alpha, _ = cv.training_target(train, cv.BASE)
        start = time.perf_counter()
        model = RandomForestRegressor(**cv.PARAMS, random_state=42).fit(x, alpha)
        base = model.predict(xv)
        np.testing.assert_allclose(base, reference.base, rtol=1e-10, atol=1e-12)
        parity = float(np.max(np.abs(base-reference.base.to_numpy())))
        pi = permutation_drops(model, xv, valid.date, reference.r.to_numpy(), base, info["columns"], fold.name)
        pi.to_csv(parts / f"{fold.name}_importance.csv", index=False)
        importance.append(pi)
        timings.append({"fold":fold.name,"seed":42,"operation":"baseline_fit_predict_permutation",
                        "seconds":time.perf_counter()-start,"parity_max_abs":parity})
        print(f"{fold.name} base parity {parity:.2g}, grouped permutations done", flush=True)
        for seed in E1_SEEDS:
            path = parts / f"{fold.name}_{seed}.csv.gz"
            meta = parts / f"{fold.name}_{seed}.json"
            identity = dict(script=run_hash, prereg=prereg_hash, target=hashlib.sha256(rank.tobytes()).hexdigest(),
                            train=info["train_input_hash"], valid=info["valid_input_hash"])
            ref = old.loc[old.fold.eq(fold.name) & old.seed.eq(seed), ["fold","seed",*KEYS,"r","base"]]
            if path.exists() and meta.exists():
                record = json.loads(meta.read_text())
                if record["identity"] != identity or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError(f"Stale or changed cached unit {path}")
            else:
                pred, times = cv.regression(x, rank, xv, seed)
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite rank score")
                tmp = path.with_suffix(".tmp")
                ref.assign(rank_target=pred).to_csv(tmp, index=False, compression="gzip")
                os.replace(tmp, path)
                record = {"identity":identity,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),**times}
                cv.write_json(meta,record)
            frame = pd.read_csv(path, dtype={"fold":str,"stock_id":str},parse_dates=["date"])
            if not frame[KEYS].reset_index(drop=True).equals(ref[KEYS].reset_index(drop=True)):
                raise ValueError("Stored prediction key mismatch")
            np.testing.assert_allclose(frame[["r","base"]], ref[["r","base"]], rtol=1e-10, atol=1e-12)
            frames.append(frame)
            timings.append({"fold":fold.name,"seed":seed,"operation":"rank_fit_predict",
                            "seconds":record["train_seconds"]+record["predict_seconds"]})
            print(f"{fold.name}/{seed} saved", flush=True)
    result = evaluate(frames, OUT)
    pi = pd.concat(importance,ignore_index=True)
    pi.to_csv(OUT / "group_permutations.csv",index=False)
    table = pi.pivot_table(index="group", columns="fold", values="importance",aggfunc="mean")
    table["mean"] = table.mean(axis=1)
    table.to_csv(OUT / "group_importance.csv")
    pd.DataFrame(timings).to_csv(OUT / "timings.csv",index=False)
    print(result,flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
