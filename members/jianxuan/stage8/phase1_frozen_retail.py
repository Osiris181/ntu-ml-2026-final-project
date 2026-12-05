"""Phase 1 with the FROZEN alpha__top_half setup, with and without Stage 8-A margin/day-trade features.

    uv run python -m members.jianxuan.stage8.phase1_frozen_retail            # about 10 min

Same as final/save_model.py + final/predict.py for alpha__top_half: train once on 2020-01-01..2025-12-31
(original data, 100 stocks, institutional t-2 as in F0), top_half per date. Seed 42 is the frozen one;
all five E1 seeds are also run to show seed sensitivity. Only variant `retail` adds MARGIN + DAYTRADE (t-1).
Writes submissions/jianxuan_rf_final_alpha_retail_phase1.csv (seed 42, retail).
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import prediction_features, training_features
from members.jianxuan.final.model import CONFIGS, intraday_returns, top_half_by_day
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS
from shared.submission import load_submission_template, write_submission

DATA, UPDATE, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new", PROJECT_ROOT / "data_finmind"
TEMPLATE = PROJECT_ROOT / "sample_submission.csv"
OUTPUT = PROJECT_ROOT / "submissions/jianxuan_rf_final_alpha_retail_phase1.csv"
BASE = CONFIGS["alpha__top_half"]
VARIANTS = {"frozen": BASE, "retail": replace(BASE, extra=BASE.extra + MARGIN + DAYTRADE)}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    market, train_features = training_features(DATA)
    live_market, _, target_ids = load_inputs(DATA, UPDATE)
    train_features = train_features.merge(retail_features(market, FINMIND), on=KEYS, how="left", validate="one_to_one")
    pred_features = prediction_features(DATA, UPDATE, TEMPLATE).merge(
        retail_features(live_market, FINMIND), on=KEYS, how="left", validate="one_to_one")
    ids, dates = load_submission_template(TEMPLATE, target_ids)
    keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    rows = join_features(keys, pred_features, KEYS)
    train_rows = market.loc[market["date"].between("2020-01-01", "2025-12-31")]
    train = join_features(train_rows, train_features, KEYS + ["etl:adj_open", "etl:adj_close"])
    r = rows[KEYS].merge(live_market.assign(r=intraday_returns(live_market))[KEYS + ["r"]], on=KEYS)["r"].to_numpy()

    results = {}
    for name, config in VARIANTS.items():
        for seed in E1_SEEDS:
            pred = top_half_by_day(rows["date"], fit_scores(train, rows, seed, config)(rows))
            results[(name, seed)] = ((2 * pred - 1) * r).mean()
            print(f"{name:7s} seed {seed:3d}: Phase 1 {results[(name, seed)]:+.6f}", flush=True)
            if name == "retail" and seed == 42:
                write_submission(rows[KEYS].assign(predicted_y=pred), TEMPLATE, OUTPUT, target_ids)
    for name in VARIANTS:
        s = pd.Series([results[(name, seed)] for seed in E1_SEEDS])
        print(f"{name:7s} seed 42 {results[(name, 42)]:+.6f} | 5-seed mean {s.mean():+.6f} (min {s.min():+.6f}, max {s.max():+.6f})")
    print(f"-> {OUTPUT}")


if __name__ == "__main__":
    main()
