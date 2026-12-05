"""Linux-only Phase A/B orchestration. Both stages share identical score manifests."""
import fcntl
import hashlib
import json
import platform
import sys
from importlib.metadata import version

import pandas as pd

from shared.splits import E1_SEEDS
from members.jianxuan.stage11.literature import a0, live_views, run, stats, tables
from members.jianxuan.stage11.common import CLOSE, KEYS, OPEN, OUT, ROOT, inputs, save, windows

DEST = ROOT / "results/jianxuan_stage11_v1"
ATTRS = ["rf","r","alpha","bear","rank_atr"]


def schedule(days):
    periods = list(windows(days))
    sessions = pd.DatetimeIndex(sorted(days))
    return [(f"original_{k}", sessions[sessions<test.min()][-1], test) for k,_,test in periods[:3]] + [
        (f"purged_{k}" if k.isdigit() else k, end, test) for k,end,test in periods]


def phase_b():
    from members.jianxuan.stage11.remote_b import augment
    market, features, targets = inputs()
    full = features.merge(market[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one")
    full["r"] = (full[CLOSE]-full[OPEN])/full[OPEN]
    full["alpha"] = full.r-full.groupby("date").r.transform("mean")
    full["rank_atr"] = full.groupby("date").atr_normalized.rank(pct=True)
    idx = pd.read_csv(ROOT/"results/jianxuan_stage11_ema/index_features.csv",parse_dates=["date"])
    full["bear"] = full.date.map(idx.set_index("date").taiex_below_ema21)
    original = run.original_predictions()
    directory = DEST/"scores_B"
    directory.mkdir(exist_ok=True)
    for label,end,test in schedule(full.date.unique()):
        path = directory/f"{label}.pkl"
        if path.exists():
            continue
        valid = full[full.date.isin(test)&full.stock_id.isin(targets)]
        if label.startswith("original_"):
            panel = original.loc[original.date.isin(test),run.SEED_KEYS+["rf"]]
        else:
            parts = []
            for seed in E1_SEEDS:
                control = pd.read_pickle(OUT/"parts"/label.removeprefix("purged_")/f"controls_{seed}.pkl")
                parts.append(control.loc[control.stock_id.isin(targets),KEYS+["rf"]].assign(seed=seed))
            panel = pd.concat(parts)
        panel = panel.merge(valid[KEYS+ATTRS[1:]],on=KEYS,validate="many_to_one")
        save(augment(label,end,test,full,targets,panel),path)
        print("Phase B",label,flush=True)


def publish(phase):
    from members.jianxuan.stage11.report import calendar
    labels = [f"{kind}_{year}" for kind in ("original","purged") for year in ("2023","2024","2025")]
    labels += ["phase1",*calendar()["recent"].index]
    have = [part for part in ("A","B") if all((DEST/f"scores_{part}"/f"{label}.pkl").exists() for label in labels)]
    needed = ["A","B"] if phase=="all" else [phase]
    if not set(needed)<=set(have):
        raise ValueError("Requested stage has incomplete score manifests")
    combined = "all" if len(have)==2 else have[0]
    output = DEST/"scores"
    output.mkdir(exist_ok=True)
    for label in labels:
        parts = [pd.read_pickle(DEST/f"scores_{part}"/f"{label}.pkl").set_index(run.SEED_KEYS).sort_index() for part in have]
        panel = parts[0]
        if len(parts)==2:
            pd.testing.assert_frame_equal(panel[ATTRS],parts[1][ATTRS],check_exact=True)
            panel = panel.join(parts[1].drop(columns=ATTRS),validate="one_to_one")
        save(panel.reset_index(),output/f"{label}.pkl")
    stats.finish(DEST,combined)
    tables.render(DEST)


def check_inputs():
    path = ROOT/"upload.sha256.json"
    if not path.exists():
        raise FileNotFoundError("Upload the input manifest with remote.sh upload before running.")
    manifest = json.loads(path.read_text())
    for rel,meta in manifest.items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(f"Uploaded source changed: {rel}")
    runtime = {"upload_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"python":platform.python_version(),
               "packages":{k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","torch"]}}
    state = DEST/"run_signature.json"
    if state.exists() and json.loads(state.read_text())!=runtime:
        raise RuntimeError("Cached run belongs to different inputs or environment. Archive the previous output directory first.")
    state.write_text(json.dumps(runtime,indent=2)+"\n")


def main(phase,n_jobs):
    if not sys.platform.startswith("linux"):
        raise SystemExit("Full A/B runs require the Linux server. Local checks use unittest or compare_results.")
    if n_jobs<=0:
        raise ValueError("--n-jobs must be positive")
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_inputs()
        if phase in ("A","all"):
            a0.main(DEST,n_jobs)
            run.main(DEST,n_jobs,finalize=False)
            live_views.run(DEST,n_jobs)
        if phase in ("B","all"):
            phase_b()
        publish(phase)
