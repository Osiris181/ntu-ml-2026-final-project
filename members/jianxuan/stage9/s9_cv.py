"""Stage 9 CV runs: fit each named spec on the 3 folds x 5 seeds and save the per-row validation scores.

    uv run --with lightgbm --with catboost python -m members.jianxuan.stage9.s9_cv --specs base vol ...
    -> results/jianxuan_stage9_cv_v1/preds/<spec>.csv.gz   (skips specs already saved)

Scores only; rules, ensembles and Keep/Drop are computed by s9_eval.py. The `base` spec must reproduce the
Stage 8-D base scores (checked here when both exist).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.stage9.common9 import SPECS, build_features, run_spec
from shared.data_loader import KEYS, load_global, load_market, load_metadata

OUTPUT = PROJECT_ROOT / "results/jianxuan_stage9_cv_v1/preds"


def check_base(path: Path) -> None:
    ref = pd.read_csv(PROJECT_ROOT / "results/jianxuan_stage8_d_v1/validation_predictions.csv.gz",
                      dtype={"stock_id": str, "fold": str}, parse_dates=["date"])
    ref = ref.loc[ref["config_id"] == "base__top_half", KEYS + ["fold", "seed", "score"]]
    new = pd.read_csv(path, dtype={"stock_id": str, "fold": str}, parse_dates=["date"])
    joined = new.merge(ref, on=KEYS + ["fold", "seed"], suffixes=("", "_8d"), validate="one_to_one")
    print(f"base vs Stage 8-D base: {len(joined)} rows, max |diff| {(joined['score'] - joined['score_8d']).abs().max():.3g}")


def main(names: list[str], data_dir: Path) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (OUTPUT / f"{n}.csv.gz").exists()]
    print("to run:", todo, flush=True)
    if todo:
        target_ids, _ = load_metadata(data_dir)
        market = load_market(data_dir)
        groups = {g for n in todo for g in SPECS[n].groups}
        features = build_features(market, load_global(data_dir), groups)
        for n in todo:
            preds = run_spec(n, SPECS[n], market, features, target_ids)
            preds.to_csv(OUTPUT / f"{n}.csv.gz", index=False)
    if "base" in names:
        check_base(OUTPUT / "base.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", nargs="+", default=list(SPECS))
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    unknown = set(args.specs) - set(SPECS)
    if unknown:
        parser.error(f"unknown specs: {sorted(unknown)}")
    main(args.specs, args.data_dir)
