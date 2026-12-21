"""Shared helpers for the staged experiments: CV loop, All-0/All-1 baselines, the standard table.

Every experiment changes ONE thing against a named previous best and is judged by a rule fixed
before running (see `decide`). Validation prices are used only for scoring and diagnostics.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.model import intraday_returns
from shared.data_loader import KEYS
from shared.evaluation import evaluate_predictions
from shared.splits import E1_SEEDS, FOLDS, split_market

YEARS = [f.name for f in FOLDS]
MIN_PAIRED_WINS = 10          # of 15 seed x fold scores
MAX_YEAR_DROP = 0.00005       # a year may not fall more than this below the previous best


def run_cv(market, features, target_ids, variants: dict[str, Callable]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """variants: name -> fn(train, valid, seed) returning {rule_name: scores per valid row}.

    Returns (fold metrics, per-row validation predictions, All-0/All-1 baselines per year).
    """
    from members.jianxuan.final.model import top_half_by_day
    metrics, predictions, base = [], [], []
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        train = join_features(train_rows, features, KEYS + ["etl:adj_open", "etl:adj_close"])
        valid = join_features(valid_rows, features, KEYS)                       # no prices or labels
        realized = valid[KEYS].merge(valid_rows.assign(r=intraday_returns(valid_rows))[KEYS + ["r"]], on=KEYS)["r"]
        base.append({"fold": fold.name, "all_1": realized.mean(), "all_0": -realized.mean()})
        for name, fn in variants.items():
            for seed in E1_SEEDS:
                start = time.perf_counter()
                for rule, scores in fn(train, valid, seed).items():
                    pred = top_half_by_day(valid["date"], scores)
                    result = evaluate_predictions(valid_rows, valid[KEYS].assign(predicted_y=pred))
                    config_id = f"{name}__{rule}"
                    metrics.append({"config_id": config_id, "fold": fold.name, "seed": seed, **result,
                                    "pred1_ratio": pred.mean(), "seconds": time.perf_counter() - start})
                    predictions.append(valid[KEYS].assign(config_id=config_id, fold=fold.name, seed=seed,
                                                          score=scores, predicted_y=pred))
                    print(f"{fold.name} {config_id:40s} seed {seed:3d}: {result['official_score']:+.6f}", flush=True)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), pd.DataFrame(base)


def decide(candidate: pd.DataFrame, best: pd.DataFrame) -> tuple[str, dict]:
    """Keep only if: higher 3-year mean, >= MIN_PAIRED_WINS of 15, and no year down > MAX_YEAR_DROP."""
    c = candidate.set_index(["fold", "seed"])["official_score"]
    b = best.astype({"fold": str}).set_index(["fold", "seed"])["official_score"].reindex(c.index)
    diff = c - b
    year = diff.groupby("fold").mean()
    info = {"mean_diff": float(year.mean()), "wins": int((diff > 0).sum()), "n": len(diff),
            "worst_year_diff": float(year.min())}
    keep = info["mean_diff"] > 0 and info["wins"] >= MIN_PAIRED_WINS and info["worst_year_diff"] >= -MAX_YEAR_DROP
    return ("Keep" if keep else "Drop"), info


def standard_table(rows: list[tuple[str, pd.DataFrame, str]], base: pd.DataFrame) -> pd.DataFrame:
    """[實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策]; rows = (name, metrics, decision)."""
    out = []
    for name, column, ratio in (("All-0", "all_0", 0.0), ("All-1", "all_1", 1.0)):
        y = base.set_index("fold")[column]
        out.append([name, *y[YEARS], y.mean(), y.std(ddof=0), ratio, "baseline"])
    for name, metrics, decision in rows:
        y = metrics.astype({"fold": str}).groupby("fold")["official_score"].mean()[YEARS]
        ratio = metrics["pred1_ratio"].mean() if "pred1_ratio" in metrics else 0.5
        out.append([name, *y, y.mean(), y.std(ddof=0), ratio, decision])
    return pd.DataFrame(out, columns=["實驗名稱", *YEARS, "3-Yr Mean", "3-Yr Std", "Pred=1 Ratio", "決策"])


def print_table(table: pd.DataFrame) -> None:
    shown = table.copy()
    for column in (*YEARS, "3-Yr Mean", "3-Yr Std"):
        shown[column] = shown[column].map("{:+.6f}".format)
    shown["Pred=1 Ratio"] = shown["Pred=1 Ratio"].map("{:.3f}".format)
    print(shown.to_string(index=False))
