"""PREREG_RESEARCH_ABCD §1.4: nested walk-forward RF predictions inside each purged outer training window.

    .venv/bin/python -m members.jianxuan.shadow.abcd_inner verify   # refit purged 2023 seed 42, compare to controls_42
    .venv/bin/python -m members.jianxuan.shadow.abcd_inner run      # 8 cutoffs x 5 seeds, cached
    .venv/bin/python -m members.jianxuan.shadow.abcd_inner assemble # per-fold inner OOF panels + checks

Inputs are cut to date <= 2025-12-31 right after parsing; no 2026 row reaches features, fits or scores.
Writes only results/jianxuan_shadow/research_abcd/.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"        # before numpy is imported anywhere

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.model import RF_PARAMS, training_target
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage9.common9 import BASE, build_features
from members.jianxuan.stage11.common import CLOSE, KEYS, OPEN, ROOT, matrices, save
from shared.splits import E1_SEEDS

CUTOFF = pd.Timestamp("2025-12-31")           # holdout and everything later is never used
N_JOBS = 4
EMBARGO = 5                                    # sessions between training end and first predicted session
OUT = ROOT / "results/jianxuan_shadow/research_abcd"
CACHE = OUT / "inner_oof/cache"
BLOCK_STARTS = pd.date_range("2021-01-01", "2024-07-01", freq="6MS")   # 2021H1 ... 2024H2
YEARS = (2023, 2024, 2025)
PREREG = Path(__file__).with_name("PREREG_RESEARCH_ABCD.md")


def check_prereg():
    expected = Path(__file__).with_name("PREREG_RESEARCH_ABCD.sha256").read_text().split()[0]
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != expected:
        raise SystemExit("PREREG_RESEARCH_ABCD.md differs from its registered hash; write a v2 first.")


def truncated_finmind(dest):
    for name in ("margin", "daytrade"):                  # the only files retail_features reads
        f = pd.read_csv(ROOT / "data_finmind" / f"{name}.csv", dtype={"stock_id": str})
        f[pd.to_datetime(f.date) <= CUTOFF].to_csv(dest / f"{name}.csv", index=False)


def load():
    market, glob, targets = load_inputs(ROOT / "data", ROOT / "data_new")
    market = market[market.date <= CUTOFF].reset_index(drop=True)
    glob = glob[glob.date <= CUTOFF].reset_index(drop=True)
    with tempfile.TemporaryDirectory() as tmp:
        truncated_finmind(Path(tmp))
        features = build_features(market, glob, set(), Path(tmp))
    full = features.merge(market[KEYS + [OPEN, CLOSE]], on=KEYS, validate="one_to_one").sort_values(["date", "stock_id"])
    full = full.reset_index(drop=True)
    assert full.date.max() <= CUTOFF and market.date.max() <= CUTOFF and glob.date.max() <= CUTOFF
    digest = hashlib.sha256(pd.util.hash_pandas_object(full, index=False).to_numpy().tobytes())
    digest.update(json.dumps(RF_PARAMS, sort_keys=True, default=str).encode())
    return full, targets, digest.hexdigest()


def sessions(full):
    return pd.DatetimeIndex(sorted(full.date.unique()))


def outer_ends(days):
    """Purged training end E_k: the 6th session before the validation year's first session."""
    return {y: days[days < days[days.year == y].min()][-(EMBARGO + 1)] for y in YEARS}


def blocks(days):
    """(block label, training cutoff, predicted sessions) for each half-year block."""
    out = []
    for start in BLOCK_STARTS:
        pred = days[(days >= start) & (days < start + pd.DateOffset(months=6))]
        cutoff = days[days < pred.min()][-(EMBARGO + 1)]
        out.append((f"{start:%Y}H{1 if start.month == 1 else 2}", cutoff, pred))
    return out


def fit_predict(full, cutoff, pred_days, seed):
    train = full[full.date <= cutoff]
    test = full[full.date.isin(pred_days)]
    x, xt = matrices(train, test)
    y, _ = training_target(train, BASE)
    rf = RandomForestRegressor(**(RF_PARAMS | {"n_jobs": N_JOBS}), random_state=seed)
    return test[KEYS].assign(rf=rf.fit(x, y).predict(xt)), len(train)


def log(row):
    path = OUT / "inner_oof/fit_log.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def verify():
    full, _, digest = load()
    days = sessions(full)
    end = outer_ends(days)[2023]
    test = days[days.year == 2023]
    start = time.perf_counter()
    mine, n = fit_predict(full, end, test, 42)
    ref = pd.read_pickle(ROOT / "results/jianxuan_stage11/parts/2023/controls_42.pkl")
    both = mine.merge(ref[KEYS + ["rf"]], on=KEYS, suffixes=("", "_ref"), validate="one_to_one")
    gap = float((both.rf - both.rf_ref).abs().max())
    row = dict(check="reproduce_purged_2023_seed42", rows=len(both), ref_rows=len(ref), max_abs_diff=gap,
               train_end=str(end.date()), train_rows=n, seconds=round(time.perf_counter() - start, 1),
               input_sha256=digest, utc=datetime.now(timezone.utc).isoformat())
    (OUT / "inner_oof").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT / "inner_oof/verify.csv", index=False)
    print(row)
    if len(both) != len(ref) or gap > 1e-12:
        raise SystemExit("Truncated inputs do not reproduce the existing purged 2023 RF; stop.")


def run():
    full, _, digest = load()
    days = sessions(full)
    CACHE.mkdir(parents=True, exist_ok=True)
    for label, cutoff, pred in blocks(days):
        for seed in E1_SEEDS:
            path = CACHE / f"{label}_seed{seed}.pkl"
            key = dict(cutoff=str(cutoff.date()), first=str(pred.min().date()), last=str(pred.max().date()),
                       n_days=len(pred), seed=seed, input_sha256=digest)
            if path.exists():
                if pd.read_pickle(path).attrs.get("key") != key:
                    raise SystemExit(f"Cache key mismatch for {path}; archive it before rerunning.")
                continue
            start = time.perf_counter()
            frame, n = fit_predict(full, cutoff, pred, seed)
            frame.attrs["key"] = key
            save(frame, path)
            log(dict(block=label, **key, train_rows=n, pred_rows=len(frame),
                     seconds=round(time.perf_counter() - start, 1), utc=datetime.now(timezone.utc).isoformat()))
            print(label, seed, f"{time.perf_counter() - start:.0f}s", flush=True)


def assemble():
    full, targets, digest = load()
    days = sessions(full)
    ends = outer_ends(days)
    attrs = full.assign(r=(full[CLOSE] - full[OPEN]) / full[OPEN])[KEYS + ["r"]]
    checks = []
    for year, end in ends.items():
        parts = []
        for label, cutoff, pred in blocks(days):
            if pred.min() > end:
                continue
            seeds = []
            for seed in E1_SEEDS:
                f = pd.read_pickle(CACHE / f"{label}_seed{seed}.pkl")
                if f.attrs["key"]["input_sha256"] != digest:
                    raise SystemExit(f"{label} seed {seed} built from different inputs")
                seeds.append(f.rename(columns={"rf": f"rf_{seed}"}).set_index(KEYS))
            block = pd.concat(seeds, axis=1).reset_index()
            block = block[block.date.le(end) & block.stock_id.isin(targets)].assign(block=label, train_end=cutoff)
            parts.append(block)
        panel = pd.concat(parts, ignore_index=True).merge(attrs, on=KEYS, validate="one_to_one")
        cols = [f"rf_{s}" for s in E1_SEEDS]
        panel["rf_mean"] = panel[cols].mean(axis=1)                 # deploy-first
        panel["rf_seed_sd"] = panel[cols].std(axis=1, ddof=0)
        panel["d0"] = np.where(panel.rf_mean > 0, 1, -1)
        panel["q"] = -2 * panel.d0 * panel.r
        assert panel.date.max() <= end < pd.Timestamp(f"{year}-01-01") and panel.train_end.lt(panel.date).all()
        gaps = [len(days[(days > c) & (days < d)]) for c, d in panel.groupby("train_end").date.min().items()]
        checks.append(dict(outer_year=year, outer_train_end=str(end.date()), rows=len(panel),
                           dates=panel.date.nunique(), first=str(panel.date.min().date()), last=str(panel.date.max().date()),
                           blocks=panel.block.nunique(), min_embargo_sessions=min(gaps),
                           stocks_per_day_min=int(panel.groupby("date").size().min()),
                           long_fraction=float(panel.d0.eq(1).mean()), rf_score=float((panel.d0 * panel.r).groupby(panel.date).mean().mean()),
                           finite=bool(np.isfinite(panel[cols + ["r"]]).all().all())))
        panel.to_pickle(OUT / f"inner_oof/panel_{year}.pkl")
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "inner_oof/checks.csv", index=False)
    print(checks.to_string(index=False))


if __name__ == "__main__":
    check_prereg()
    p = argparse.ArgumentParser(); p.add_argument("action", choices=["verify", "run", "assemble"])
    {"verify": verify, "run": run, "assemble": assemble}[p.parse_args().action]()
