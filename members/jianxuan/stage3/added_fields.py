"""Run "add these fields to each frozen config" as one CV experiment with the fixed Keep/Drop rule."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import BEST_ROOT, fit_scores
from shared.data_loader import KEYS, load_global, load_metadata


def run_added_fields(data_dir: Path, output: Path, tag: str, label: str, new_fields: tuple[str, ...], build, extra_summary=None) -> None:
    """`build(market, global_data, features)` returns a frame with KEYS + new_fields (one row per stock/date)."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    added = build(market, load_global(data_dir), features)
    features = features.merge(added[KEYS + list(new_fields)], on=KEYS, how="left", validate="one_to_one")
    features = features.sort_values(["date", "stock_id"]).reset_index(drop=True)

    def variant(config_id: str):
        config = replace(CONFIGS[config_id], extra=CONFIGS[config_id].extra + tuple(new_fields))
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    names = {c: f"{tag}_{c.split('__')[0]}" for c in CONFIGS}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in CONFIGS})
    rows, info = [], {}
    for c in CONFIGS:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (previous best)", best, "previous best"), (f"{c} + {label}", m, decision)]
    table = standard_table(rows, base)
    summary = {"new_fields": list(new_fields), "rf_params": RF_PARAMS,
               "missing_share": features[list(new_fields)].isna().mean().to_dict(), "paired_vs_previous_best": info}
    if extra_summary is not None:
        summary.update(extra_summary(market, features))
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print_table(table)
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "rf_params"}, indent=1, default=float))
