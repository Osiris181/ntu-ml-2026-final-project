"""Stage 8 variants on the Stage 7 v2 live period: train through 2026-08-31, score 2026-09-01..11-18 (52 sessions).

    uv run python -m members.jianxuan.stage8.live_period_stage8     # about 35 min -> results/jianxuan_stage8_live_v1/

Same setup as stage7/live_period.py run with --update-dir data_new (results/jianxuan_stage7_v2): same split,
seeds 42/64/128/256/512, natural (score > 0) and top_half rules, totals = sum of daily scores. Only the NEW
Stage 8 variants are trained; the 40 Stage 7 v2 rows are read from its table and merged into one ranking.
A seed-42 rerun of "5-D 法人 t-1 [α]" must reproduce the stored Stage 7 v2 scores exactly (pipeline check).
New variants (alpha forest, alpha target):
  [α t-2]  + 8-A, + 8-A + sbl, + 8-A + Wyckoff, + 8-A + sbl + Wyckoff, + Wyckoff only
  [α t-1]  + 8-A, + 8-A + sbl, + 8-A + Wyckoff, + 8-A + sbl + Wyckoff   (5-D institutional t-1 base)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.features import add_alpha_features
from members.jianxuan.final.model import CONFIGS, top_half_by_day
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage5.s5_d_institutional_t1 import features_with_lag
from members.jianxuan.stage7.live_period import intraday_returns, load_inputs, split, summarize
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from members.jianxuan.stage8.s8_b_twse_groups import GROUPS, twse_features
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS
from shared.features import build_f0_dataset
from shared.splits import E1_SEEDS

DATA, UPDATE, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new", PROJECT_ROOT / "data_finmind"
STAGE7 = PROJECT_ROOT / "results/jianxuan_stage7_v2"
OUTPUT = PROJECT_ROOT / "results/jianxuan_stage8_live_v1"
ALPHA, SBL, RETAIL = CONFIGS["alpha__top_half"], GROUPS["sbl"], MARGIN + DAYTRADE
EXTRA = {"+ 融資融券/當沖": RETAIL, "+ 融資融券/當沖 + 借券": RETAIL + SBL, "+ 融資融券/當沖 + 威科夫": RETAIL + WYCKOFF,
         "+ 融資融券/當沖 + 借券 + 威科夫": RETAIL + SBL + WYCKOFF}


def add_new(features: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    return (features.merge(retail_features(market, FINMIND), on=KEYS, how="left", validate="one_to_one")
            .merge(twse_features(market, FINMIND)[KEYS + list(SBL)], on=KEYS, how="left", validate="one_to_one")
            .merge(wyckoff_features(market), on=KEYS, how="left", validate="one_to_one")
            .sort_values(["date", "stock_id"]).reset_index(drop=True))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    market, global_data, target_ids = load_inputs(DATA, UPDATE)
    t2 = add_new(add_alpha_features(build_f0_dataset(market, global_data), market), market)
    t1 = add_new(features_with_lag(market, global_data, 1), market)
    train2, test2 = split(market, t2, target_ids)
    train1, test1 = split(market, t1, target_ids)
    print(f"test {test1['date'].nunique()} sessions {test1['date'].min().date()}..{test1['date'].max().date()}", flush=True)

    stored = pd.read_csv(STAGE7 / "scores.csv.gz", dtype={"stock_id": str}, parse_dates=["date"])
    stored = stored.loc[(stored["name"] == "5-D 法人 t-1 (不符協議) [α]") & (stored["seed"] == 42)]
    check = test1[KEYS].assign(s=fit_scores(train1, test1, 42, ALPHA)(test1)).merge(stored, on=KEYS)
    diff = float(np.abs(check["s"] - check["score"]).max())
    print(f"pipeline check vs Stage 7 v2 (5-D α seed 42): {len(check)} rows, max |diff| {diff:.2e}", flush=True)
    if len(check) != len(test1) or diff > 1e-12:
        raise ValueError("Does not reproduce Stage 7 v2; stop before comparing")

    variants = {f"8 {k} [α 法人 t-2]": (replace(ALPHA, extra=ALPHA.extra + v), False) for k, v in EXTRA.items()}
    variants["8 + 威科夫 [α 法人 t-2]"] = (replace(ALPHA, extra=ALPHA.extra + WYCKOFF), False)
    variants |= {f"8 {k} [α 法人 t-1]": (replace(ALPHA, extra=ALPHA.extra + v), True) for k, v in EXTRA.items()}

    preds, scores, start = [], [], time.perf_counter()
    for name, (config, lag1) in variants.items():
        train, test = (train1, test1) if lag1 else (train2, test2)
        r = intraday_returns(test)
        for seed in E1_SEEDS:
            s = fit_scores(train, test, seed, config)(test)
            scores.append(test[KEYS].assign(name=name, seed=seed, score=s))
            for rule, pred in (("自然", (s > 0).astype(int)), ("切一半", top_half_by_day(test["date"], s))):
                preds.append(test[KEYS].assign(r=r, name=name, rule=rule, seed=seed, predicted_y=pred))
            print(f"{name:36s} seed {seed:3d} ({time.perf_counter() - start:.0f}s)", flush=True)

    new = summarize(pd.concat(preds, ignore_index=True))
    old = pd.read_csv(STAGE7 / "live_period_table.csv")
    table = pd.concat([new, old], ignore_index=True).sort_values("總分", ascending=False).reset_index(drop=True)
    table.insert(0, "名次", range(1, len(table) + 1))
    table.insert(1, "來源", np.where(table["模型/實驗"].str.startswith("8 "), "新訓練", "Stage 7 v2"))
    OUTPUT.mkdir(parents=True)
    pd.concat(scores, ignore_index=True).to_csv(OUTPUT / "scores.csv.gz", index=False)
    table.to_csv(OUTPUT / "live_period_table_merged.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps({"pipeline_check_max_abs_diff": diff, "variants": list(variants),
                                                     "sessions": int(test1["date"].nunique())}, indent=2) + "\n")
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:+.5f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
