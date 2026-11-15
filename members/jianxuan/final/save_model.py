"""Refit each frozen configuration once and save a deployment artifact.

    uv run python -m members.jianxuan.final.save_model                    # both configs, 2020-01-01..2025-12-31, seed 42

Default training window is the shared holdout training window (2020-01-01 to 2025-12-31, all 100
stocks), the same one used for the Phase 1 files. The deployment-refit window for Phase 2 is a
SHARED / OPEN team decision: pass `--train-end` only after the team agrees (labels exist up to
2026-08-31; using any 2026-01..05 labels means the holdout must already have been run).

One directory per configuration (never overwritten):
  forest.joblib       fitted RandomForestRegressor (load only files you produced yourself)
  preprocessor.json   fitted preprocessing state (medians, means, scales, categories, column order)
  manifest.json       config, window, seed, target clip, SHA-256 of every file and source, versions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, DECISION_RULE, RF_PARAMS, config_state, fit
from shared.data_loader import KEYS, load_metadata
from shared.preprocessing import F0_FEATURES
from shared.splits import E1_SEEDS, SEED

ARTIFACT_VERSION = 2
TRAIN_START = "2020-01-01"
DEFAULT_TRAIN_END = "2025-12-31"
LAST_LABEL_DATE = "2026-08-31"
SOURCES = ("shared/features.py", "shared/preprocessing.py", "shared/updated_features.py",
           "members/jianxuan/final/features.py", "members/jianxuan/final/model.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_rows(market: pd.DataFrame, all_ids: list[str], train_end: str) -> pd.DataFrame:
    if pd.Timestamp(train_end) > pd.Timestamp(LAST_LABEL_DATE):
        raise ValueError(f"No supplied labels after {LAST_LABEL_DATE}")
    rows = market.loc[market["date"].between(TRAIN_START, train_end)]
    if set(rows["stock_id"]) != set(all_ids):
        raise ValueError("Training window must contain all 100 supplied stocks")
    return rows.sort_values(["date", "stock_id"]).reset_index(drop=True)


def save(data_dir: Path, output_root: Path, configs: list[str], train_end: str, seed: int) -> list[Path]:
    targets = {c: output_root / c for c in configs}
    for path in targets.values():
        if path.exists():
            raise FileExistsError(f"Choose a new artifact directory: {path}")
    if seed not in E1_SEEDS:
        raise ValueError(f"Seed must be one of {E1_SEEDS}")
    _, all_ids = load_metadata(data_dir)
    market, features = training_features(data_dir)
    train = join_features(training_rows(market, all_ids, train_end), features, KEYS + ["etl:adj_open", "etl:adj_close"])

    for config_id, out in targets.items():
        start = time.perf_counter()
        model = fit(train, seed, config_id)
        seconds = time.perf_counter() - start
        out.mkdir(parents=True)
        joblib.dump(model.forest, out / "forest.joblib", compress=3)
        (out / "preprocessor.json").write_text(
            json.dumps(model.preprocessor.to_state(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        manifest = {
            "artifact_version": ARTIFACT_VERSION, "member": "龔建瑄", "model": "RandomForestRegressor",
            "config_id": config_id, "config": config_state(config_id), "rf_params": RF_PARAMS, "seed": seed,
            "train_start": TRAIN_START, "train_end": train_end, "training_rows": len(train),
            "training_stocks": int(train["stock_id"].nunique()), "target_info": model.target_info,
            "f0_feature_order": list(F0_FEATURES), "transformed_feature_order": model.preprocessor.feature_names_,
            "decision_rule": DECISION_RULE,
            "files_sha256": {n: sha256(out / n) for n in ("forest.joblib", "preprocessor.json")},
            "source_sha256": {s: sha256(PROJECT_ROOT / s) for s in SOURCES},
            "train_seconds": seconds,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{config_id}: saved to {out} ({len(train)} rows, {seconds:.0f}s)")
    return list(targets.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_final_artifact_v3")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    save(args.data_dir, args.output_root, args.configs, args.train_end, args.seed)
