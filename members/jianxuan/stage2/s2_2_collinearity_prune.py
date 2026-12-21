"""Stage 2-2: drop highly collinear fields (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage2.s2_2_collinearity_prune    # about 12 min -> results/jianxuan_stage2_2_v1/

Hypothesis: near-duplicate fields dilute the forest's random feature sampling; keeping one per
group improves the ranking. Label-free, so it avoids the noise that broke Stage 2-1.
Procedure, on each fold's TRAINING rows only (no returns used):
  Spearman correlation between the config's numeric fields (pairwise-complete rows); walk the
  fields in the config's fixed order and drop a field if |rho| > THRESHOLD with a field already kept.
Spearman is used because trees depend only on the order of a feature's values.
Everything else equals the config's previous best (results/jianxuan_rf_final_cv_v2/<config>).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS, Config
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import BEST_ROOT, fields, fit_scores
from shared.data_loader import load_metadata

THRESHOLD = 0.9
CATEGORICAL = ("stock_id", "day_of_week")


def collinear_fields(train: pd.DataFrame, config: Config) -> tuple[tuple[str, ...], pd.DataFrame]:
    """(fields to drop, pairs above the threshold) from training-row feature values only."""
    numeric = [f for f in fields(config) if f not in CATEGORICAL]
    values = train.loc[:, numeric].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
    rho = values.corr(method="spearman")
    kept, dropped, pairs = [], [], []
    for field in numeric:
        partner = next((k for k in kept if abs(rho.loc[field, k]) > THRESHOLD), None)
        if partner is None:
            kept.append(field)
        else:
            dropped.append(field)
            pairs.append({"dropped": field, "kept": partner, "rho": float(rho.loc[field, partner])})
    return tuple(dropped), pd.DataFrame(pairs, columns=["dropped", "kept", "rho"])


def main(data_dir: Path, output: Path, configs: list[str]) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    all_pairs, cache = [], {}

    def variant(config_id: str):
        config = CONFIGS[config_id]

        def run(train, valid, seed):
            key = (config_id, train["date"].max())
            if key not in cache:
                cache[key], pairs = collinear_fields(train, config)
                fold = str(train["date"].max().year + 1)
                all_pairs.append(pairs.assign(config_id=config_id, fold=fold))
                print(f"  {config_id} fold {fold}: drop {len(cache[key])}:\n{pairs.round(3).to_string(index=False)}", flush=True)
            return {"top_half": fit_scores(train, valid, seed, config, cache[key])(valid)}
        return run

    names = {c: f"decorrelate_{c.split('__')[0]}" for c in configs}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in configs})
    rows, info = [], {}
    for c in configs:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (previous best)", best, "previous best"), (f"{c} + collinearity pruning", m, decision)]
    table = standard_table(rows, base)
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    pd.concat(all_pairs, ignore_index=True).to_csv(output / "collinear_pairs.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"threshold": THRESHOLD, "method": "spearman", "rf_params": RF_PARAMS,
         "dropped": {f"{k[0]}|{k[1].year + 1}": list(v) for k, v in cache.items()},
         "paired_vs_previous_best": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs previous best:", json.dumps(info, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage2_2_v1")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    main(args.data_dir, args.output, args.configs)
