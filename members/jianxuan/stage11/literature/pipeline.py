"""Reproduce Phase A from local snapshots, validating cached fit inputs."""
import hashlib
import json
import platform
from importlib.metadata import version

from members.jianxuan.stage11.literature import a0, live_views, run, tables


def fingerprint():
    root, dest = run.ROOT, run.DEST
    files = [root/"sample_submission.csv",root/"data/info.json",
             root/"results/jianxuan_stage11_ema/index_features.csv",
             dest/"inputs/futures.csv"]
    for folder in ("data", "data_new"):
        files.extend((root/folder/"market").glob("*.csv"))
        files.append(root/folder/"global/global_data.csv")
    files.extend(root/"data_finmind"/name for name in ["daytrade.csv","margin.csv","futures.csv"])
    for name in ["base", "wyckoff", "futures"]:
        files.append(root/"results/jianxuan_stage9_cv_v1/preds"/f"{name}.csv.gz")
    for name in ["base","wyckoff"]:
        files.append(root/"results/jianxuan_stage9_live_v1/scores"/f"{name}.csv.gz")
    files.extend((run.OUT/"parts").glob("*/controls_*.pkl"))
    for rel in ["stage11/features_s11.py","stage11/ema/features.py","stage11/literature/run.py",
                "stage11/literature/PREREG.md","stage11/common.py","final/model.py","stage9/common9.py",
                "stage8/s8_c_wyckoff.py","stage8/s8_a_retail_flows.py","daily/daily_retrain.py"]:
        files.append(root/"members/jianxuan"/rel)
    state = dict(python=platform.python_version(), packages={k:version(k) for k in ["numpy","pandas","scikit-learn","scipy"]},
                 sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = dest/"fit_inputs.json"
    if path.exists() and state != json.loads(path.read_text()):
        raise ValueError("Source data or fit configuration differs from this run's manifest.")
    path.write_text(json.dumps(state,sort_keys=True,indent=2)+"\n")


def main():
    if not (run.DEST/"inputs/futures.csv").exists():
        a0.acquire()
    fingerprint()
    a0.main()
    run.main()
    live_views.run()
    tables.render()


if __name__ == "__main__":
    main()
