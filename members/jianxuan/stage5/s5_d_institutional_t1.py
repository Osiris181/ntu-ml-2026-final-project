"""Stage 5-D: WHAT-IF, institutional fields at lag t-1 instead of the locked t-2.

    uv run python -m members.jianxuan.stage5.s5_d_institutional_t1      # about 13 min -> results/jianxuan_stage5_d_v1/

*** NOT PROTOCOL-COMPLIANT. The team protocol locks institutional values at t-2. This run is
evidence for a team decision; it changes no frozen model and must not be deployed unless the team
changes the protocol AND confirms that session t-1's institutional data is published before
09:00 on t. ***
Hypothesis (Stage 0 / 3-1): foreign net buying has a stable relation with the next intraday
return at lag t-1 (rank IC -0.030 in 2020-22, -0.021 in 2023-25) but not at t-2 (-0.027, +0.005).
Change: `foreign_ownership`, `foreign_net_buy_ratio`, `trust_net_buy_ratio` use session t-1
(ratio denominators = volume[t-1]); alpha's `rank_foreign_net_buy_ratio` is recomputed from the
t-1 value. Field names, counts, preprocessing, models and the decision rule are unchanged.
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

from members.jianxuan.final.features import add_alpha_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import BEST_ROOT, fit_scores
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.features import build_f0_dataset

VOLUME = "price:成交股數"
OWNERSHIP = "foreign_investors_shareholding:全體外資及陸資持股比率"
FOREIGN = "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)"
TRUST = "institutional_investors_trading_summary:投信買賣超股數"
FIELDS = ("foreign_ownership", "foreign_net_buy_ratio", "trust_net_buy_ratio")


def institutional_at_lag(market: pd.DataFrame, lag: int) -> pd.DataFrame:
    """KEYS + FIELDS computed from session t-lag of the same stock (lag=2 reproduces F0)."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m.groupby("stock_id", sort=False)
    volume = by[VOLUME].shift(lag)
    out = m[KEYS].copy()
    out["foreign_ownership"] = by[OWNERSHIP].shift(lag) / 100
    out["foreign_net_buy_ratio"] = by[FOREIGN].shift(lag) / volume.where(volume != 0)
    out["trust_net_buy_ratio"] = by[TRUST].shift(lag) / volume.where(volume != 0)
    out[list(FIELDS)] = out[list(FIELDS)].replace([np.inf, -np.inf], np.nan)
    return out


def features_with_lag(market: pd.DataFrame, global_data: pd.DataFrame, lag: int) -> pd.DataFrame:
    f0 = build_f0_dataset(market, global_data)
    new = institutional_at_lag(market, lag)
    f0 = f0.drop(columns=list(FIELDS)).merge(new, on=KEYS, how="left", validate="one_to_one")[f0.columns]
    return add_alpha_features(f0, market)


def main(data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, global_data = load_market(data_dir), load_global(data_dir)
    check = features_with_lag(market, global_data, 2)
    f0 = build_f0_dataset(market, global_data).sort_values(["date", "stock_id"]).reset_index(drop=True)
    for field in FIELDS:                                   # lag 2 must reproduce the shared F0 exactly
        if not np.allclose(check[field].to_numpy(float), f0[field].to_numpy(float), equal_nan=True, rtol=0, atol=1e-12):
            raise ValueError(f"lag-2 reconstruction differs from F0 for {field}")
    features = features_with_lag(market, global_data, 1)

    def variant(config_id: str):
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, CONFIGS[config_id])(valid)}

    names = {c: f"inst_t1_{c.split('__')[0]}" for c in CONFIGS}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in CONFIGS})
    rows, info = [], {}
    for c in CONFIGS:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (t-2, protocol)", best, "previous best"),
                 (f"{c} with institutional t-1 (what-if)", m, f"{decision} by the rule; not deployable")]
    table = standard_table(rows, base)
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"protocol_compliant": False, "institutional_lag": 1, "fields": FIELDS, "rf_params": RF_PARAMS,
         "paired_vs_t2": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs t-2:", json.dumps(info, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage5_d_v1")
    args = parser.parse_args()
    main(args.data_dir, args.output)
