"""Replay fixed validation models and measure same-date grouped permutation drops."""
import gzip
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from members.jianxuan.final.features import VSA_KLINE_FEATURES, add_alpha_features
from members.jianxuan.stage9.common9 import LGBM_A, MARGIN, DAYTRADE, WYCKOFF
from members.jianxuan.stage10 import fit_cv as cv
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.features import build_f0_dataset
from shared.splits import FOLDS, split_market

OUT = cv.ROOT / "results/jianxuan_stage10_pi"
ARCHIVE = cv.ROOT / "results/jianxuan_stage10_inputs"
RIDGE_EXTRA = tuple(c for c in cv.BASE.extra if c not in MARGIN + DAYTRADE)
ARMS = ("base", "market_offset", "equal_wyckoff", "sign_classifier", "weighted_classifier", "lgbm_a", "ridge_alpha")


def input_frames():
    market = load_market(cv.ROOT / "data")
    market = market[market.date.between("2020-01-01", "2025-12-31")]
    g = load_global(cv.ROOT / "data")
    g = g[g.date <= "2025-12-31"]
    hashes = pd.read_csv(ARCHIVE / "sha256.csv").set_index("path").sha256
    with tempfile.TemporaryDirectory() as tmp:
        for filename in ("margin.csv", "daytrade.csv"):
            data = gzip.decompress((ARCHIVE / (filename + ".gz")).read_bytes())
            if hashlib.sha256(data).hexdigest() != hashes["data_finmind/" + filename]:
                raise ValueError("FinMind archive changed")
            (Path(tmp) / filename).write_bytes(data)
        retail = cv.build_features(market, g, {"wyckoff"}, finmind_dir=Path(tmp))
    ridge = add_alpha_features(build_f0_dataset(market, g), market)
    return market, retail, ridge


def col_groups(columns):
    groups = {"institutional": ["foreign_ownership", "foreign_net_buy_ratio", "trust_net_buy_ratio",
                                "rank_foreign_net_buy_ratio"],
              "margin": MARGIN, "daytrade": DAYTRADE, "candle_volume": VSA_KLINE_FEATURES, "wyckoff": WYCKOFF}
    covered = {c for cols in groups.values() for c in cols}
    groups["price_activity"] = [c for c in columns if c not in covered and not c.startswith("stock_id=")]
    return {name: [columns.index(c) for c in cols] for name, cols in groups.items()
            if all(c in columns for c in cols)}


def official(scores, returns):
    return float(np.mean(np.where(scores > 0, returns, -returns)))


def read_scores(path):
    return pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])


def score_models(models, matrices, offset):
    base, wy, ridge = matrices
    raw = models["base"].predict(base)
    return {
        "base": raw, "market_offset": raw + offset,
        "equal_wyckoff": (raw + models["wy"].predict(wy)) / 2,
        "sign_classifier": models["sign_classifier"].predict_proba(base)[:, 1] - .5,
        "weighted_classifier": models["weighted_classifier"].predict_proba(base)[:, 1] - .5,
        "ridge_alpha": models["ridge_alpha"].predict(ridge),
        "lgbm_a": models["lgbm_a"].booster_.predict(base, num_threads=7),
    }


def run():
    OUT.mkdir(exist_ok=True)
    target_ids, _ = load_metadata(cv.ROOT / "data")
    market, retail, ridge = input_frames()
    archived_extra = {
        "ridge_alpha": read_scores(cv.ROOT / "results/jianxuan_stage4_2_v1/validation_predictions.csv.gz"),
        "lgbm_a": read_scores(cv.SAVED / "lgbm_a.csv.gz"),
    }
    rows, checks = [], []
    for fold in FOLDS:
        tr, va = split_market(market, target_ids, fold)
        training, valid, groups = [], [], []
        prices = KEYS + ["etl:adj_open", "etl:adj_close"]
        train = cv.join_features(tr, retail, prices)
        y, _ = cv.training_target(train, cv.BASE)
        offset = pd.Series(cv.intraday_returns(train)).groupby(train.date).mean().mean()
        for f, extra in [(retail,cv.BASE.extra), (retail,cv.BASE.extra + WYCKOFF), (ridge,RIDGE_EXTRA)]:
            train_rows = cv.join_features(tr, f, prices)
            valid_rows = cv.join_features(va, f, KEYS)
            x, xv, info = cv.matrices(train_rows, valid_rows, extra)
            training.append(x)
            valid.append(xv)
            groups.append(col_groups(info["columns"]))
        ref = read_scores(cv.OUT / "parts" / f"{fold.name}_42.csv.gz")
        if not ref[KEYS].equals(valid_rows[KEYS]) or ref.duplicated(KEYS).any():
            raise ValueError("Different evaluation keys")
        r = cv.intraday_returns(va)
        np.testing.assert_allclose(r, ref.r, rtol=1e-10, atol=1e-12)
        for name, scores in archived_extra.items():
            saved = scores.loc[scores.fold.eq(fold.name) & scores.seed.eq(42)].sort_values(["date","stock_id"])
            if not saved[KEYS].reset_index(drop=True).equals(ref[KEYS]):
                raise ValueError(f"Archived evaluation keys differ for {name}")
            ref[name] = saved.score.to_numpy()
        start = time.perf_counter()
        base, wy, linear = training
        models = {
            "base": RandomForestRegressor(**cv.PARAMS, random_state=42).fit(base, y),
            "wy": RandomForestRegressor(**cv.PARAMS, random_state=42).fit(wy, y),
            "ridge_alpha": Ridge(alpha=1.0).fit(linear, y),
            "lgbm_a": LGBMRegressor(**LGBM_A, random_state=42, n_jobs=7, verbose=-1).fit(base, y),
        }
        for name, weight in (("sign_classifier", None), ("weighted_classifier", np.abs(y))):
            models[name] = RandomForestClassifier(**cv.PARAMS, random_state=42).fit(base, y > 0, sample_weight=weight)
        original = score_models(models, valid, offset)
        baseline = {}
        for name, score in original.items():
            np.testing.assert_allclose(score, ref[name], rtol=1e-10, atol=1e-12, err_msg=name)
            flips = int(np.count_nonzero((score > 0) != (ref[name] > 0)))
            if flips:
                raise ValueError(f"{name} has {flips} decision mismatches")
            baseline[name] = official(score,r)
            checks.append(dict(model=name,fold=fold.name,n=len(r),decision_mismatches=flips,
                               max_abs=float(np.max(np.abs(score-ref[name])))))
        print(f"{fold.name} seven baselines matched in {time.perf_counter()-start:.1f}s",flush=True)
        by_day = ref.date.groupby(ref.date,sort=True).indices
        rng = np.random.default_rng(42)
        for rep in range(1,11):
            ix = np.empty(len(r),dtype=int)
            for day in by_day.values():
                ix[day] = rng.permutation(day)
            for group in groups[1]:
                changed = list(valid)
                for i, matrix_groups in enumerate(groups):
                    if group in matrix_groups:
                        cols = matrix_groups[group]
                        changed[i] = valid[i].copy()
                        changed[i][:,cols] = valid[i][np.ix_(ix,cols)]
                for name, score in score_models(models, changed, offset).items():
                    g = groups[1] if name == "equal_wyckoff" else groups[2] if name == "ridge_alpha" else groups[0]
                    if group not in g:
                        continue
                    perturbed = official(score,r)
                    rows.append(dict(model=name,fold=fold.name,repeat=rep,group=group,original_score=baseline[name],
                                     permuted_score=perturbed,importance=baseline[name]-perturbed))
        print(f"{fold.name} ten repeats complete",flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tabular.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT / "tabular_parity.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
