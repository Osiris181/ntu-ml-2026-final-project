"""Run the registered CV while the production download and prediction jobs are idle."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
# Match both module and direct script invocations.
PRODUCTION = r"(daily_retail|daily_retrain|fetch_finmind|update_finmind|shared[./]updated_features|final[./](save_model|predict))([.]py)?([[:space:]]|$)|daily_retail_wyckoff|fin_pred_data[.]zip"


def production_busy():
    result = subprocess.run(["pgrep", "-f", PRODUCTION], capture_output=True)
    if result.returncode not in (0, 1):
        raise RuntimeError("Process inventory unavailable; CV stopped")
    if result.returncode == 0:
        return True
    # A course ZIP downloaded in the browser may have no identifiable job name.
    downloads = Path.home() / "Downloads"
    for pattern in ("updated_data*.download", "updated_data*.crdownload",
                    "fin_pred_data*.download", "fin_pred_data*.crdownload"):
        if any(downloads.glob(pattern)):
            return True
    return (ROOT / "members/jianxuan/stage10/PAUSE_CV").exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("fit_cv", "eval_cv", "followup.run_cv", "diagnostics.tabular", "diagnostics.lstm", "diagnostics.top5", "diagnostics.november_replay"), default="fit_cv")
    stage = parser.parse_args().stage
    while production_busy():
        time.sleep(1)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    child = subprocess.Popen([sys.executable, "-u", "-m", f"members.jianxuan.stage10.{stage}"],
                             cwd=ROOT, env=env, start_new_session=True)
    paused = False
    try:
        while child.poll() is None:
            busy = production_busy()
            if busy != paused:
                os.killpg(child.pid, signal.SIGSTOP if busy else signal.SIGCONT)
                paused = busy
                print("CV paused" if busy else "CV resumed", flush=True)
            time.sleep(1)
        return child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


if __name__ == "__main__":
    sys.exit(main())
