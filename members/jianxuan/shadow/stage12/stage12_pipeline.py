"""Stage 12 CLI (PREREG_STAGE12_ALPHA_v2).

    P=members.jianxuan.shadow.stage12.stage12_pipeline
    .venv/bin/python -m $P fetch-ext                       # static US cache (<= 2025-12-31); fetches only missing tickers
    .venv/bin/python -m $P screen-ic                       # incremental IC on the 2021-2022 inner OOF
    .venv/bin/python -m $P run-block --block 12c           # RF ablation, 2023-2025, purged + original
Prefix with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1.
Every command takes --dry-run (checks and panels only: nothing is fitted, downloaded or written).
Outputs only under results/jianxuan_shadow/stage12/.
"""
import os

BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
ENV_AT_START = {v: os.environ.get(v) for v in BLAS_VARS}       # read before any import that would set them

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.model import RF_PARAMS, FinalPreprocessor, training_target
from members.jianxuan.shadow import abcd_inner as inner
from members.jianxuan.shadow import research_ab_pipeline as rab
from members.jianxuan.shadow.stage12 import eval_core as core
from members.jianxuan.shadow.stage12 import features_s12 as fs
from members.jianxuan.stage9.common9 import BASE
from members.jianxuan.stage11.common import KEYS, ROOT, save
from shared.splits import E1_SEEDS

OUT = fs.OUT
CACHE = OUT / "cache"
SCREEN = OUT / "screen"
PROTOCOLS = ("purged", "original")
PIT_DATES = ("2024-06-14", "2025-11-14")


def blas_check(allow=False, env=None):
    env = ENV_AT_START if env is None else env
    bad = {k: v for k, v in env.items() if v != "1"}
    if bad and not allow:
        raise SystemExit(f"BLAS/OpenMP not single-threaded: {bad}. Set all of {', '.join(BLAS_VARS)}=1 "
                         "or pass --allow-threads.")


def start(args):
    blas_check(args.allow_threads)
    print("prereg sha256 OK:", core.check_prereg()[:16], flush=True)


def load(need_ext):
    """(raw inputs, BASE feature table, target-stock table, targets, input digest), all cut at 2025-12-31."""
    full, table, targets, digest = rab.prepare()
    raw = fs.load_raw(need_ext=need_ext)
    fs.assert_cutoff(full.date, table.date, raw["market"].date, raw["margin"].date,
                     raw["sector"].us_date)
    if sorted(targets) != sorted(raw["targets"]):
        raise ValueError("Target lists differ")
    full = full.assign(stock_id=full.stock_id.astype(str), date=pd.to_datetime(full.date).astype("datetime64[ns]"))
    print(f"inputs: {len(full)} rows, max date {full.date.max().date()}, digest {digest[:10]}", flush=True)
    return raw, full, table, targets, digest


def normalise(table):
    return table.assign(stock_id=table.stock_id.astype(str), date=pd.to_datetime(table.date).astype("datetime64[ns]"))


def frame_digest(table):
    return hashlib.sha256(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes()).hexdigest()


def block_features(block, raw):
    began = time.perf_counter()
    f = normalise(fs.build_block(block, raw)).sort_values(["date", "stock_id"]).reset_index(drop=True)
    fs.assert_cutoff(f.date)
    print(f"{block}: features built, {len(f)} rows, {time.perf_counter() - began:.0f}s", flush=True)
    return f


def audit(block, raw):
    result = fs.pit_audit(block, raw, PIT_DATES)
    fs.pit_verdict(result)
    if not result.finite_on_T.gt(0).all():
        raise ValueError(f"{block}: a feature is entirely missing on an audit date:\n{result[result.finite_on_T.eq(0)]}")
    print(f"{block}: PIT perturbation passed ({len(result)} checks, 0 same-day changes)", flush=True)
    return result


def write_audit(result):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "pit_audit.csv"
    if path.exists():
        old = pd.read_csv(path)
        result = pd.concat([old[~old.block.isin(result.block.unique())], result.assign(
            test_date=result.test_date.astype(str), next_date=result.next_date.astype(str))])
    result.to_csv(path, index=False)


def coverage(block, f, targets):
    t = f[f.stock_id.isin(targets)]
    cols = list(fs.BLOCKS[block])
    return fs.scored_view(block, t).assign(year=t.date.dt.year.to_numpy()).groupby("year")[cols].agg(
        lambda s: round(float(s.notna().mean()), 4))


# ─────────────────────────────── fetch-ext ───────────────────────────────

def cmd_fetch(args):
    start(args)
    if args.dry_run:
        manifest = fs.EXT / "manifest.csv"
        have = set(pd.read_csv(manifest).ticker) if manifest.exists() else set()
        wanted = [t for t in fs.EXT_TICKERS if args.refetch or t not in have]
        if not wanted:
            fs.load_ext_cache()
        print(f"dry run: would fetch {wanted} [{fs.EXT_START}, {fs.EXT_END_EXCLUSIVE}) into {fs.EXT}")
        return
    print(fs.fetch_ext_us_cache(refetch=args.refetch).to_string(index=False))


# ─────────────────────────────── screen-ic ───────────────────────────────

def screen_panel(full, table, targets, digest):
    """2021-2022 inner OOF rows (target stocks), 5 seeds averaged."""
    days = inner.sessions(full)
    panel, end = rab.inner_panel(2023, "purged", days, digest, targets, table)
    if end != core.SCREEN_END:
        raise ValueError(f"Purged 2023 training end is {end.date()}, expected {core.SCREEN_END.date()}")
    panel = panel[panel.date.between(core.SCREEN_START, core.SCREEN_END)]
    if panel.train_end.max() > pd.Timestamp("2022-06-23"):
        raise ValueError("Screen uses an inner block outside the registered window")
    return panel


def cmd_screen(args):
    start(args)
    blocks = list(fs.BLOCKS) if args.block == "all" else [args.block]
    raw, full, table, targets, digest = load(need_ext="12b" in blocks)
    panel = screen_panel(full, table, targets, digest)
    print(f"screen panel: {len(panel)} rows, {panel.date.nunique()} dates {panel.date.min().date()}..{panel.date.max().date()}")
    for block in blocks:
        checked = audit(block, raw)
        f = block_features(block, raw)
        view = normalise(fs.scored_view(block, f[f.stock_id.isin(targets)]))
        joined = panel[KEYS].merge(view, on=KEYS, how="left", validate="one_to_one")
        cols = list(fs.BLOCKS[block])
        print(f"{block}: non-missing share on screen rows\n{joined[cols].notna().mean().round(4).to_string()}")
        if args.dry_run:
            continue
        write_audit(checked)
        result, daily = core.incremental_ic(panel, view, cols)
        SCREEN.mkdir(parents=True, exist_ok=True)
        result.assign(block=block, input_sha256=digest, feature_sha256=frame_digest(f),
                      utc=datetime.now(timezone.utc).isoformat()).to_csv(SCREEN / f"{block}.csv", index=False)
        daily.rename_axis("date").to_csv(SCREEN / f"{block}_daily_ic.csv")
        print(result.round(4).to_string(index=False))
        print(f"{block}: screen {'PASS' if result.passes.any() else 'FAIL'}", flush=True)


# ─────────────────────────────── run-block ───────────────────────────────

def train_test(full, block_table, block, cutoff, year, targets):
    """BASE table with the block attached; scored rows are the target stocks of the validation year."""
    cols = list(fs.BLOCKS[block]) if block else []
    train = full[full.date <= cutoff]
    test = full[full.date.dt.year.eq(year) & full.stock_id.isin(targets)]
    if block:
        a = train[KEYS].merge(block_table[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
        view = fs.scored_view(block, block_table[block_table.stock_id.isin(targets)])
        b = test[KEYS].merge(view, on=KEYS, how="left", validate="one_to_one")
        train = train.assign(**{c: a[c].to_numpy() for c in cols})
        test = test.assign(**{c: b[c].to_numpy() for c in cols})
    if test.date.min() <= cutoff:
        raise ValueError("Scored rows overlap the training window")
    return train, test, tuple(cols)


def fit_scores(train, test, cols, seed, n_jobs):
    """Same path as abcd_inner.fit_predict, with the block's columns appended after BASE's."""
    pre = FinalPreprocessor(BASE.extra + cols, BASE.drop).fit(train)
    y, _ = training_target(train, BASE)
    rf = RandomForestRegressor(**(RF_PARAMS | {"n_jobs": n_jobs}), random_state=seed)
    rf.fit(pre.transform(train).to_numpy(), y)
    return test[KEYS].assign(score=rf.predict(pre.transform(test).to_numpy()))


def cutoff_for(year, protocol, full):
    return rab.protocol_end(year, inner.sessions(full), protocol)


def reproduction_check(full, targets, n_jobs):
    """§2: an empty block on purged 2023 seed 42 must reproduce controls_42.pkl to 1e-12."""
    train, test, cols = train_test(full, None, None, cutoff_for(2023, "purged", full), 2023, targets)
    mine = fit_scores(train, test, cols, 42, n_jobs)
    ref = rab.outer_rf(2023, "purged", targets)[KEYS + ["rf_42"]]
    both = mine.merge(ref, on=KEYS, validate="one_to_one")
    gap = float((both.score - both.rf_42).abs().max())
    if len(both) != len(ref) or len(mine) != len(ref) or not gap <= 1e-12:
        raise SystemExit(f"Reproduction check failed: rows {len(both)}/{len(ref)}, max diff {gap}")
    print(f"reproduction check OK: {len(both)} rows, max diff {gap:.1e}", flush=True)
    return gap


def candidate_scores(full, f, block, protocol, year, targets, digest, fdigest, n_jobs):
    cutoff = cutoff_for(year, protocol, full)
    train, test, cols = train_test(full, f, block, cutoff, year, targets)
    wide = test[KEYS].copy()
    for seed in E1_SEEDS:
        path = CACHE / f"{block}_{protocol}_{year}_seed{seed}.pkl"
        key = dict(block=block, protocol=protocol, year=year, seed=seed, cutoff=str(cutoff.date()), columns=list(cols),
                   input_sha256=digest, feature_sha256=fdigest, train_rows=len(train), test_rows=len(test))
        if path.exists():
            part = pd.read_pickle(path)
            if part.attrs.get("key") != key:
                raise SystemExit(f"Cache key mismatch for {path}; archive it before rerunning.")
        else:
            began = time.perf_counter()
            part = fit_scores(train, test, cols, seed, n_jobs)
            part.attrs["key"] = key
            CACHE.mkdir(parents=True, exist_ok=True)
            save(part, path)
            print(f"  {protocol} {year} seed {seed}: {time.perf_counter() - began:.0f}s", flush=True)
        wide = wide.merge(part.rename(columns={"score": f"rf_{seed}"}), on=KEYS, validate="one_to_one")
    return wide


def screen_result(block, digest):
    path = SCREEN / f"{block}.csv"
    if not path.exists():
        raise SystemExit(f"No screen result for {block}: run `screen-ic` first.")
    s = pd.read_csv(path)
    if not s.input_sha256.eq(digest).all():
        raise SystemExit(f"{path} was built from different inputs; rerun screen-ic.")
    return bool(s.passes.any())


def trial_count(block):
    done = {b for b in fs.BLOCKS if (OUT / b / "purged/facts.json").exists()}
    return core.PRIOR_TRIALS + len(done | {block})


def cmd_run(args):
    start(args)
    block = args.block
    raw, full, table, targets, digest = load(need_ext=block == "12b")
    checked = audit(block, raw)
    f = block_features(block, raw)
    protocols = PROTOCOLS if args.protocol == "both" else (args.protocol,)
    print(f"{block}: non-missing share of scored rows by year\n{coverage(block, f, targets).to_string()}")
    controls = {}
    for protocol in protocols:
        for year in core.YEARS:
            cutoff = cutoff_for(year, protocol, full)
            train, test, cols = train_test(full, f, block, cutoff, year, targets)
            control = rab.attach(rab.outer_rf(year, protocol, targets), table)
            keys = test[KEYS].merge(control[KEYS], on=KEYS, validate="one_to_one")
            if not len(keys) == len(test) == len(control):
                raise ValueError(f"{protocol} {year}: candidate and RF control keys differ")
            pre = FinalPreprocessor(BASE.extra + cols, BASE.drop).fit(train)
            print(f"{protocol} {year}: train {len(train)} (<= {cutoff.date()}), scored {len(test)}, "
                  f"features {len(pre.feature_names_)}", flush=True)
            controls[protocol, year] = control
    if args.dry_run:
        try:
            print(f"screen result on file: {'PASS' if screen_result(block, digest) else 'FAIL'}")
        except SystemExit as why:
            print(why)
        print("dry run: nothing fitted or written")
        return
    passed = screen_result(block, digest)
    if not passed and not args.run_despite_screen:
        raise SystemExit(f"{block} failed the incremental IC screen; §4 sends only passing blocks to RF CV. "
                         "Pass --run-despite-screen to run it anyway (recorded; see §7 gate 5).")
    write_audit(checked)
    gap = reproduction_check(full, targets, args.n_jobs)
    fdigest = frame_digest(f)
    variance, trials = core.historical_sharpe_variance(), trial_count(block)
    for protocol in protocols:
        data = {}
        for year in core.YEARS:
            cand = candidate_scores(full, f, block, protocol, year, targets, digest, fdigest, args.n_jobs)
            control = controls[protocol, year]
            cand = control[KEYS].merge(cand, on=KEYS, validate="one_to_one")
            data[year] = (control[KEYS + ["r", "rank_atr", "bear"]], cand[core.SEED_COLS], control[core.SEED_COLS])
        res = core.evaluate(data, args.bootstrap_b, trials, variance)
        out = OUT / block / protocol
        out.mkdir(parents=True, exist_ok=True)
        res["daily"].to_csv(out / "daily.csv", index=False)
        res["ci"].to_csv(out / "ci.csv", index=False)
        res["diagnostics"].to_csv(out / "diagnostics.csv", index=False)
        facts = res["facts"] | dict(block=block, protocol=protocol, bootstrap_b=args.bootstrap_b, screen_pass=passed,
                                    run_despite_screen=bool(args.run_despite_screen and not passed),
                                    reproduction_max_diff=gap, input_sha256=digest, feature_sha256=fdigest,
                                    utc=datetime.now(timezone.utc).isoformat())
        ref = pd.read_csv(ROOT / "results/jianxuan_stage11_v1/summary.csv").query("model == 'rf' and protocol == @protocol")
        facts["rf_reference_cv"] = float(ref.ensemble_mean.iloc[0])
        if abs(facts["S_rf"] - facts["rf_reference_cv"]) > 1e-6:
            raise SystemExit(f"{protocol}: RF control CV {facts['S_rf']:.6f} != Stage 11 {facts['rf_reference_cv']:.6f}")
        (out / "facts.json").write_text(json.dumps(facts, indent=1))
        show = ("S_cand", "S_rf", "D_mean", "lo95", "lo_bonf", "market_diff", "selection_diff", "selection_lo95", "dsr")
        print(f"{block} {protocol}: " + ", ".join(f"{k}={facts[k]:.6g}" for k in show), flush=True)
    saved = {p: OUT / block / p / "facts.json" for p in PROTOCOLS}
    if saved["purged"].exists():
        facts = {p: json.loads(q.read_text()) if q.exists() else None for p, q in saved.items()}
        verdict = core.judge(facts["purged"], facts["original"], passed)
        pd.DataFrame([dict(block=block) | verdict]).to_csv(OUT / block / "judge.csv", index=False)
        print(f"{block}: {verdict['status']} [{verdict['codes']}]")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func in (("fetch-ext", cmd_fetch), ("screen-ic", cmd_screen), ("run-block", cmd_run)):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--allow-threads", action="store_true", help="skip the single-thread BLAS check")
        if name == "fetch-ext":
            s.add_argument("--refetch", action="store_true", help="download again; existing files are backed up first")
        if name == "screen-ic":
            s.add_argument("--block", choices=["all", *fs.BLOCKS], default="all")
        if name == "run-block":
            s.add_argument("--block", choices=list(fs.BLOCKS), required=True)
            s.add_argument("--protocol", choices=["both", *PROTOCOLS], default="both")
            s.add_argument("--n-jobs", type=int, default=4)
            s.add_argument("--bootstrap-b", type=int, default=10000)
            s.add_argument("--run-despite-screen", action="store_true")
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
