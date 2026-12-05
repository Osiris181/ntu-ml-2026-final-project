"""Stage 4-3: equal-weight rank blend of the alpha forest and Ridge (ONE change; no training).

    uv run python -m members.jianxuan.stage4.s4_3_ridge_forest_blend    # seconds -> results/jianxuan_stage4_3_v1/

Hypothesis: Ridge is weaker alone (0.000609) but its picks differ from the forest's (73% agreement),
so the rank average of the two may beat the forest alone.
Change: per (fold, seed, date), average the within-day ranks of the `alpha__top_half` forest score
and the Stage 4-2 Ridge score with fixed weights 0.5/0.5, then `top_half`.
Inputs: results/jianxuan_rf_e4_v1/scores.csv.gz (forest, 5 seeds) and
results/jianxuan_stage4_2_v1/validation_predictions.csv.gz (Ridge; deterministic, one copy).
Previous best: alpha__top_half (0.000812).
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
from members.jianxuan.stage4.s4_1_rank_blend import metrics_for, rank_blend
from shared.data_loader import KEYS, load_market

FOREST = PROJECT_ROOT / "results/jianxuan_rf_e4_v1/scores.csv.gz"
RIDGE = PROJECT_ROOT / "results/jianxuan_stage4_2_v1/validation_predictions.csv.gz"
BEST = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2/alpha__top_half/fold_metrics.csv"
RIDGE_METRICS = PROJECT_ROOT / "results/jianxuan_stage4_2_v1/fold_metrics.csv"


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    scores = pd.read_csv(FOREST, dtype={"stock_id": str}, parse_dates=["date"])
    ridge = pd.read_csv(RIDGE, dtype={"stock_id": str}, parse_dates=["date"])[KEYS + ["score"]].rename(columns={"score": "ridge"})
    market = load_market(data_dir)
    scores = scores.merge(ridge, on=KEYS, how="left", validate="many_to_one")
    scores = scores.merge(market.assign(r=intraday_returns(market))[KEYS + ["r"]], on=KEYS, how="left", validate="many_to_one")
    if scores[["ridge", "r"]].isna().any().any():
        raise ValueError("Missing Ridge scores or realized returns")
    scores = scores.sort_values(["fold", "seed", "date", "stock_id"]).reset_index(drop=True)
    groups = lambda: scores.groupby(["fold", "seed"], sort=False)
    scores["blend"] = np.concatenate([rank_blend(p, ("alpha", "ridge")) for _, p in groups()])

    best = pd.read_csv(BEST).astype({"fold": str})
    again = metrics_for(scores, "alpha", "alpha").set_index(["fold", "seed"])["official_score"]
    if not np.allclose(again, best.set_index(["fold", "seed"])["official_score"].reindex(again.index), atol=1e-12):
        raise ValueError("Saved scores do not reproduce alpha__top_half")
    blend = metrics_for(scores, "blend", "alpha_ridge_rank_blend__top_half")
    decision, info = decide(blend, best)
    one = scores.loc[scores["seed"] == 42]
    base = one.groupby("fold")["r"].mean().rename("all_1").reset_index().astype({"fold": str})
    base["all_0"] = -base["all_1"]
    table = standard_table([("Ridge (Stage 4-2)", pd.read_csv(RIDGE_METRICS), "member"),
                            ("alpha__top_half (previous best)", best, "previous best"),
                            ("rank blend alpha forest + Ridge (0.5/0.5)", blend, decision)], base)
    picks = {m: np.concatenate([top_half_by_day(p["date"], p[m]) for _, p in groups()]) for m in ("alpha", "ridge", "blend")}
    daily = {m: pd.Series((2 * picks[m] - 1) * scores["r"].to_numpy()).groupby(
        [scores["seed"].to_numpy(), scores["date"].to_numpy()]).mean() for m in picks}
    diag = {"agreement_blend_alpha": float((picks["blend"] == picks["alpha"]).mean()),
            "daily_score_std": {m: float(daily[m].std()) for m in daily},
            "share_positive_days": {m: float((daily[m] > 0).mean()) for m in daily},
            "worst_day": {m: float(daily[m].min()) for m in daily}}
    output.mkdir(parents=True)
    blend.to_csv(output / "fold_metrics.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"weights": [0.5, 0.5], "decision": decision, "paired_vs_alpha": info, "diagnostics": diag}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs alpha (previous best):", json.dumps(info))
    print("diagnostics:", json.dumps(diag, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_3_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
