"""Stage 4-5: rank blend across model families, with 鄭振慈's XGBoost and LSTM (ONE hypothesis; no training).

    uv run python -m members.jianxuan.stage4.s4_5_cross_family_blend    # seconds -> results/jianxuan_stage4_5_v1/

Hypothesis: models of different families make different errors (Stage 4-4), so an equal-weight
rank blend of the alpha forest, XGBoost and the LSTM beats the alpha forest alone.
Inputs (validation years only, same 50-stock keys):
  alpha forest  results/jianxuan_rf_e4_v1/scores.csv.gz                       (5 seeds)
  XGBoost       `p_up`   in members/zhenci/e12/outputs/validation_predictions.csv
                (鄭振慈's archived out-of-sample E1 probabilities, seed 42)
  LSTM          `p_lstm` in the same file (E12, seed 42)
Primary (pre-registered) candidate: equal-weight rank average of the three, then `top_half`.
Each forest seed is blended with the same teammate scores, giving the usual 15 paired scores
(the teammate side does not vary across seeds). Weights are fixed at 1/3 each, not tuned.
Diagnostics only: each teammate model under `top_half`, and the two pairwise blends.
The teammates' own decision rules (p > 0.5, E3 regime rule) are shown for reference.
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
TEAMMATE = PROJECT_ROOT / "members/zhenci/e12/outputs/validation_predictions.csv"
BEST = PROJECT_ROOT / "results/jianxuan_rf_final_cv_v2/alpha__top_half/fold_metrics.csv"
BLENDS = {"blend3": ("alpha", "xgb", "lstm"), "blend_forest_lstm": ("alpha", "lstm"), "blend_forest_xgb": ("alpha", "xgb")}
PRIMARY = "blend3"


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    s = pd.read_csv(FOREST, dtype={"stock_id": str}, parse_dates=["date"])
    t = pd.read_csv(TEAMMATE, dtype={"stock_id": str}, parse_dates=["date"])
    t = t.rename(columns={"p_up": "xgb", "p_lstm": "lstm"})
    s = s.merge(t[KEYS + ["xgb", "lstm", "e1", "e3", "e12", "realized_return"]], on=KEYS, how="left", validate="many_to_one")
    market = load_market(data_dir)
    s = s.merge(market.assign(r=intraday_returns(market))[KEYS + ["r"]], on=KEYS, how="left", validate="many_to_one")
    if s[["xgb", "lstm", "r"]].isna().any().any():
        raise ValueError("Teammate predictions do not cover every validation key")
    if not np.allclose(s["r"], s["realized_return"], atol=1e-12):
        raise ValueError("Realized returns differ between the two sources")
    s = s.sort_values(["fold", "seed", "date", "stock_id"]).reset_index(drop=True)
    groups = lambda: s.groupby(["fold", "seed"], sort=False)
    for name, members in BLENDS.items():
        s[name] = np.concatenate([rank_blend(p, members) for _, p in groups()])

    best = pd.read_csv(BEST).astype({"fold": str})
    m = {c: metrics_for(s, c, c) for c in ("alpha", "xgb", "lstm", *BLENDS)}
    if not np.allclose(m["alpha"].set_index(["fold", "seed"])["official_score"],
                       best.set_index(["fold", "seed"])["official_score"].reindex(m["alpha"].set_index(["fold", "seed"]).index), atol=1e-12):
        raise ValueError("Saved scores do not reproduce alpha__top_half")
    info = {c: decide(m[c], best) for c in m if c != "alpha"}

    def own_rule(column: str) -> pd.DataFrame:                # the teammates' own binary decisions
        one = s.loc[s["seed"] == 42]
        g = ((2 * one[column] - 1) * one["r"]).groupby(one["fold"]).mean()
        ratio = one.groupby("fold")[column].mean()
        return pd.DataFrame({"fold": g.index.astype(str), "seed": 42, "official_score": g.to_numpy(), "pred1_ratio": ratio.to_numpy()})

    one = s.loc[s["seed"] == 42]
    base = one.groupby("fold")["r"].mean().rename("all_1").reset_index().astype({"fold": str})
    base["all_0"] = -base["all_1"]
    table = standard_table([
        ("XGBoost E1, own rule p>0.5 (鄭振慈)", own_rule("e1"), "reference"),
        ("XGBoost E3 regime rule (鄭振慈)", own_rule("e3"), "reference"),
        ("LSTM E12, own rule p>0.5 (鄭振慈)", own_rule("e12"), "reference"),
        ("XGBoost p_up with top_half", m["xgb"], "diagnostic"),
        ("LSTM p_lstm with top_half", m["lstm"], "diagnostic"),
        ("alpha__top_half (previous best)", best, "previous best"),
        ("blend forest + XGBoost", m["blend_forest_xgb"], f"diagnostic ({info['blend_forest_xgb'][0]})"),
        ("blend forest + LSTM", m["blend_forest_lstm"], f"diagnostic ({info['blend_forest_lstm'][0]})"),
        ("blend forest + XGBoost + LSTM (1/3 each)", m[PRIMARY], info[PRIMARY][0]),
    ], base)
    picks = {c: np.concatenate([top_half_by_day(p["date"], p[c]) for _, p in groups()]) for c in ("alpha", "xgb", "lstm", PRIMARY)}
    daily = pd.DataFrame({c: pd.Series((2 * picks[c] - 1) * s["r"].to_numpy()).groupby(
        [s["seed"].to_numpy(), s["date"].to_numpy()]).mean() for c in picks})
    diag = {"daily_score_corr": daily.corr().round(3).to_dict(),
            "daily_score_std": daily.std().round(6).to_dict(),
            "share_positive_days": (daily > 0).mean().round(4).to_dict(),
            "worst_day": daily.min().round(5).to_dict(),
            "pick_agreement_with_forest": {c: float((picks[c] == picks["alpha"]).mean()) for c in ("xgb", "lstm", PRIMARY)}}
    output.mkdir(parents=True)
    pd.concat(m.values()).to_csv(output / "fold_metrics.csv", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"primary": PRIMARY, "weights": "equal", "decision": info[PRIMARY][0],
         "paired_vs_alpha": {c: v[1] for c, v in info.items()}, "diagnostics": diag}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs alpha forest:\n", json.dumps({c: v[1] for c, v in info.items()}, indent=1))
    print("diagnostics:", json.dumps(diag, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage4_5_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
