"""Stage 4-1: equal-weight rank average of the two frozen forests (ONE change; no training).

    uv run python -m members.jianxuan.stage4.s4_1_rank_blend            # seconds -> results/jianxuan_stage4_1_v1/

Hypothesis: `regressor__top_half` and `alpha__top_half` agree on only ~77% of picks and are strong
in different years; averaging their within-day ranks keeps the shared signal and averages out
part of each model's own noise.
Change: per (fold, seed, date), rank the 50 target stocks by each model's score (1 = lowest),
average the two ranks with equal weight, then apply the same `top_half` rule. Both models use the
same seed, so the blend has the usual 15 seed x fold scores.
Input: the saved validation scores of E4 (results/jianxuan_rf_e4_v1/scores.csv.gz), which
`final/cv.py` reproduces exactly. The weight is fixed at 0.5/0.5; it is not tuned.
Previous best: alpha__top_half (0.000812). The comparison with regressor__top_half is also printed.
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

from members.jianxuan.final.model import intraday_returns, top_half_by_day
from members.jianxuan.stage1.common import decide, print_table, standard_table
from shared.data_loader import KEYS, load_market

SCORES = PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz"
BEST_ROOT = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2"
MODELS = ("regressor", "alpha")


def rank_blend(scores: pd.DataFrame, columns=MODELS) -> np.ndarray:
    """Mean within-date rank of the given score columns (rows of one fold and seed)."""
    return sum(scores.groupby("date")[c].rank(method="average") for c in columns).to_numpy() / len(columns)


def metrics_for(scores: pd.DataFrame, value: str, name: str) -> pd.DataFrame:
    rows = []
    for (fold, seed), part in scores.groupby(["fold", "seed"], sort=False):
        pred = top_half_by_day(part["date"], part[value])
        rows.append({"config_id": name, "fold": str(fold), "seed": seed, "pred1_ratio": pred.mean(),
                     "official_score": float(((2 * pred - 1) * part["r"]).mean())})
    return pd.DataFrame(rows)


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    scores = pd.read_csv(SCORES, dtype={"stock_id": str}, parse_dates=["date"])
    market = load_market(data_dir)
    market = market.assign(r=intraday_returns(market))[KEYS + ["r"]]
    scores = scores.merge(market, on=KEYS, how="left", validate="many_to_one")
    scores = scores.sort_values(["fold", "seed", "date", "stock_id"]).reset_index(drop=True)
    if scores["r"].isna().any():
        raise ValueError("Missing realized returns for saved validation rows")
    scores["blend"] = np.concatenate([rank_blend(p) for _, p in scores.groupby(["fold", "seed"], sort=False)])

    best = {m: pd.read_csv(BEST_ROOT / f"{m}__top_half/fold_metrics.csv").astype({"fold": str}) for m in MODELS}
    for m in MODELS:                                  # the saved scores must reproduce the recorded CV exactly
        again = metrics_for(scores, m, m).set_index(["fold", "seed"])["official_score"]
        saved = best[m].set_index(["fold", "seed"])["official_score"].reindex(again.index)
        if not np.allclose(again, saved, atol=1e-12):
            raise ValueError(f"Saved scores do not reproduce {m}__top_half")
    blend = metrics_for(scores, "blend", "rank_blend__top_half")
    decision, vs_alpha = decide(blend, best["alpha"])
    _, vs_regressor = decide(blend, best["regressor"])

    one = scores.loc[scores["seed"] == 42]
    base = one.groupby("fold")["r"].mean().rename("all_1").reset_index().astype({"fold": str})
    base["all_0"] = -base["all_1"]
    table = standard_table([("regressor__top_half", best["regressor"], "member"),
                            ("alpha__top_half (previous best)", best["alpha"], "previous best"),
                            ("rank blend of the two (0.5/0.5)", blend, decision)], base)
    picks = {m: np.concatenate([top_half_by_day(p["date"], p[m]) for _, p in scores.groupby(["fold", "seed"], sort=False)])
             for m in (*MODELS, "blend")}
    daily = {m: pd.Series((2 * picks[m] - 1) * scores["r"].to_numpy()).groupby(
        [scores["seed"].to_numpy(), scores["date"].to_numpy()]).mean() for m in picks}
    diag = {"agreement_regressor_alpha": float((picks["regressor"] == picks["alpha"]).mean()),
            "agreement_blend_regressor": float((picks["blend"] == picks["regressor"]).mean()),
            "agreement_blend_alpha": float((picks["blend"] == picks["alpha"]).mean()),
            "daily_score_corr_regressor_alpha": float(daily["regressor"].corr(daily["alpha"])),
            "daily_score_std": {m: float(daily[m].std()) for m in daily},
            "share_positive_days": {m: float((daily[m] > 0).mean()) for m in daily}}
    output.mkdir(parents=True)
    blend.to_csv(output / "fold_metrics.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"weights": [0.5, 0.5], "decision": decision, "paired_vs_alpha": vs_alpha,
         "paired_vs_regressor": vs_regressor, "diagnostics": diag}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs alpha (previous best):", json.dumps(vs_alpha))
    print("paired vs regressor:", json.dumps(vs_regressor))
    print("diagnostics:", json.dumps(diag, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_1_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
