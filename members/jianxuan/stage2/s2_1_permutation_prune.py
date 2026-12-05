"""Stage 2-1: prune features by permutation importance (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage2.s2_1_permutation_prune     # about 20 min -> results/jianxuan_stage2_1_v1/

Hypothesis: some input fields add only noise; removing them improves the out-of-sample ranking.
Procedure, inside each fold's TRAINING rows only (the validation year is never used to select):
  1. inner split: fit on all training years but the last, score on the last training year
     (50 target stocks, official score with the same `top_half` rule), forest seed 42;
  2. permute one logical field at a time (all one-hot columns of a field together; rows shuffled
     across the whole inner year), N_REPEATS times; importance = base score - mean permuted score;
  3. drop every field whose importance <= 0.
Then refit on the full training rows without those fields, 5 seeds, and score the validation year.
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
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import (CONFIGS, RF_PARAMS, Config, FinalPreprocessor, intraday_returns,
                                          top_half_by_day, training_target)
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from shared.data_loader import load_metadata
from shared.preprocessing import F0_FEATURES

N_REPEATS, IMPORTANCE_SEED = 10, 42
BEST_ROOT = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2"


def fit_scores(train: pd.DataFrame, rows: pd.DataFrame, seed: int, config: Config, pruned: tuple[str, ...] = ()):
    """Return a function frame -> scores from a forest fitted on `train` without `pruned` fields."""
    target, _ = training_target(train, config)
    preprocessor = FinalPreprocessor(config.extra, config.drop + tuple(pruned)).fit(train)
    forest = RandomForestRegressor(**RF_PARAMS, random_state=seed).fit(preprocessor.transform(train).to_numpy(), target)
    return lambda frame: forest.predict(preprocessor.transform(frame).to_numpy())


def fields(config: Config) -> list[str]:
    return [f for f in (*F0_FEATURES, *config.extra) if f not in config.drop]


def top_half_score(dates, scores, returns) -> float:
    return float(((2 * top_half_by_day(dates, scores) - 1) * returns).mean())


def permutation_importance(train: pd.DataFrame, config: Config, target_ids: list[str]) -> pd.DataFrame:
    year = train["date"].dt.year
    inner_train = train.loc[year < year.max()].reset_index(drop=True)
    inner_valid = train.loc[(year == year.max()) & train["stock_id"].isin(target_ids)].reset_index(drop=True)
    returns = intraday_returns(inner_valid)
    score = fit_scores(inner_train, inner_valid, IMPORTANCE_SEED, config)
    base = top_half_score(inner_valid["date"], score(inner_valid), returns)
    rng = np.random.default_rng(IMPORTANCE_SEED)
    out = []
    for field in fields(config):
        permuted = []
        for _ in range(N_REPEATS):
            shuffled = inner_valid.copy()
            shuffled[field] = inner_valid[field].to_numpy()[rng.permutation(len(inner_valid))]
            permuted.append(top_half_score(inner_valid["date"], score(shuffled), returns))
        out.append({"field": field, "importance": base - np.mean(permuted), "std": np.std(permuted),
                    "inner_year": int(year.max()), "inner_base_score": base})
    return pd.DataFrame(out)


def main(data_dir: Path, output: Path, configs: list[str]) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    importances, cache = [], {}

    def variant(config_id: str):
        config = CONFIGS[config_id]

        def run(train, valid, seed):
            key = (config_id, train["date"].max())
            if key not in cache:
                imp = permutation_importance(train, config, target_ids).assign(config_id=config_id,
                                                                               fold=str(train["date"].max().year + 1))
                importances.append(imp)
                cache[key] = tuple(imp.loc[imp["importance"] <= 0, "field"])
                print(f"  {config_id} fold {imp['fold'][0]}: drop {len(cache[key])}/{len(imp)}: {list(cache[key])}", flush=True)
            return {"top_half": fit_scores(train, valid, seed, config, cache[key])(valid)}
        return run

    names = {c: f"prune_{c.split('__')[0]}" for c in configs}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in configs})
    rows, info = [], {}
    for c in configs:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (previous best)", best, "previous best"), (f"{c} + permutation pruning", m, decision)]
    table = standard_table(rows, base)
    imp = pd.concat(importances, ignore_index=True)
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    imp.to_csv(output / "permutation_importance.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"n_repeats": N_REPEATS, "importance_seed": IMPORTANCE_SEED, "rf_params": RF_PARAMS,
         "dropped": {f"{k[0]}|{k[1].year + 1}": list(v) for k, v in cache.items()},
         "paired_vs_previous_best": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs previous best:", json.dumps(info, indent=1))
    for c in configs:
        wide = imp.loc[imp["config_id"] == c].pivot(index="field", columns="fold", values="importance")
        print(f"\n{c}: permutation importance x 1e6 (inner year = fold year - 1)\n",
              (wide * 1e6).round(0).sort_values(wide.columns[-1], ascending=False).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage2_1_v1")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    main(args.data_dir, args.output, args.configs)
