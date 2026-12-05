"""ONE-TIME evaluation of the frozen artifacts on the Jan-May 2026 holdout (protocol: run once, never retune).

    uv run python -m members.jianxuan.final.holdout --i-confirm-this-is-the-only-run

Evaluates every configuration in one go so neither can be picked or changed after seeing the
other's result. Requires artifacts trained with train_end 2025-12-31 (the save_model default).
The result directory is a permanent record; the script refuses to run if it already exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS
from members.jianxuan.final.predict import load_artifact
from shared.data_loader import KEYS, load_metadata
from shared.evaluation import evaluate_predictions
from shared.splits import HOLDOUT, split_market


def run(artifact_root: Path, data_dir: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Holdout already evaluated: {output_dir}. The protocol allows one run.")
    models = {}
    for config_id in CONFIGS:
        model, manifest = load_artifact(artifact_root / config_id)
        if manifest["train_end"] != HOLDOUT.train_end:
            raise ValueError(f"{config_id} must be trained through {HOLDOUT.train_end}, not {manifest['train_end']}")
        models[config_id] = (model, manifest)
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    _, test_rows = split_market(market, target_ids, HOLDOUT)
    test = join_features(test_rows, features, KEYS)                           # features only
    record = {"period": [HOLDOUT.eval_start, HOLDOUT.eval_end], "n_dates": int(test["date"].nunique()),
              "all_zero_official_score": evaluate_predictions(test_rows, test[KEYS].assign(predicted_y=0))["official_score"],
              "evaluated_at": pd.Timestamp.now(tz="Asia/Taipei").isoformat(), "results": {}}
    output_dir.mkdir(parents=True)
    for config_id, (model, manifest) in models.items():
        predicted = model.predict(test)
        test[KEYS].assign(predicted_y=predicted).to_csv(output_dir / f"{config_id}_predictions.csv", index=False)
        record["results"][config_id] = {**evaluate_predictions(test_rows, test[KEYS].assign(predicted_y=predicted)),
                                        "cv": CONFIGS[config_id].cv, "artifact_sha256": manifest["files_sha256"]}
    (output_dir / "holdout_result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i-confirm-this-is-the-only-run", action="store_true", required=True)
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_final_artifact_v3")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_final_holdout_once")
    args = parser.parse_args()
    run(args.artifact_root, args.data_dir, args.output_dir)
