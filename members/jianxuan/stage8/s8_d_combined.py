"""Stage 8-D: everything kept so far together: deployed daily inputs (8-A) + sbl (8-B) + Wyckoff (8-C).

    uv run python -m members.jianxuan.stage8.s8_d_combined     # about 15 min -> results/jianxuan_stage8_d_v1/

Checks whether the separately kept groups add up. Base = alpha + institutional t-1 + MARGIN + DAYTRADE
(reproduces 8-B/8-C base). Fixed stage-1 rule under the natural rule (score > 0) and top_half.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from members.jianxuan.daily.daily_retrain import CONFIG as DAILY, features_t1
from members.jianxuan.final.model import RF_PARAMS
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, natural_metrics, retail_features
from members.jianxuan.stage8.s8_b_twse_groups import GROUPS, twse_features
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from shared.data_loader import KEYS, load_global, load_market, load_metadata

DATA, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_finmind"
OUTPUT = PROJECT_ROOT / "results/jianxuan_stage8_d_v1"
SBL = GROUPS["sbl"]
BASE = replace(DAILY, extra=DAILY.extra + MARGIN + DAYTRADE)
ALL = replace(BASE, extra=BASE.extra + SBL + WYCKOFF)


def combined_features(market, global_data, finmind_dir=FINMIND):
    twse = twse_features(market, finmind_dir)[KEYS + list(SBL)]
    return (features_t1(market, global_data)
            .merge(retail_features(market, finmind_dir), on=KEYS, how="left", validate="one_to_one")
            .merge(twse, on=KEYS, how="left", validate="one_to_one")
            .merge(wyckoff_features(market), on=KEYS, how="left", validate="one_to_one")
            .sort_values(["date", "stock_id"]).reset_index(drop=True))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    target_ids, _ = load_metadata(DATA)
    market = load_market(DATA)
    features = combined_features(market, load_global(DATA))

    def variant(config):
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    metrics, predictions, base_line = run_cv(market, features, target_ids, {"base": variant(BASE), "all": variant(ALL)})
    natural = natural_metrics(predictions, market)
    rows, info = [], {}
    for rule, tm in (("natural", natural), ("top_half", metrics)):
        b, a = (tm.loc[tm["config_id"] == f"{n}__top_half"] for n in ("base", "all"))
        decision, info[rule] = decide(a, b)
        rows += [(f"[{rule}] deployed daily inputs (8-A)", b, "base"), (f"[{rule}] + sbl + Wyckoff", a, decision)]
    table = standard_table(rows, base_line)
    OUTPUT.mkdir(parents=True)
    metrics.to_csv(OUTPUT / "fold_metrics_top_half.csv", index=False)
    natural.to_csv(OUTPUT / "fold_metrics_natural.csv", index=False)
    predictions.to_csv(OUTPUT / "validation_predictions.csv.gz", index=False)
    table.to_csv(OUTPUT / "standard_table.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps({"extra_over_base": list(SBL + WYCKOFF), "rf_params": RF_PARAMS,
                                                     "paired_vs_base": info}, indent=2, default=float) + "\n")
    print_table(table)
    print("\npaired vs base:", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
