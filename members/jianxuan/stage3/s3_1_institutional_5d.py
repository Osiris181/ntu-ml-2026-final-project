"""Stage 3-1: five-session cumulative institutional flow (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage3.s3_1_institutional_5d      # about 13 min -> results/jianxuan_stage3_1_v1/

Hypothesis: one day of institutional net buying is noisy; the direction accumulated over a week
carries more information about the next intraday return.
Change: add two fields, both under the locked t-2 institutional lag (sessions t-6 .. t-2 of the stock):
  foreign_net_buy_ratio_5d = sum(foreign net-buy shares) / sum(volume)
  trust_net_buy_ratio_5d   = sum(trust net-buy shares)   / sum(volume)
All five sessions must be present; a zero volume sum gives missing. The new fields get the same
training-row median imputation and standardization as the other extra fields.
Everything else equals the config's previous best (results/jianxuan_rf_final_cv_v2/<config>).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from members.jianxuan.final.features import training_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS
from members.jianxuan.stage1.common import decide, print_table, run_cv, standard_table
from members.jianxuan.stage2.s2_1_permutation_prune import BEST_ROOT, fit_scores
from shared.data_loader import KEYS, load_metadata

VOLUME = "price:成交股數"
SOURCES = {
    "foreign_net_buy_ratio_5d": "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
    "trust_net_buy_ratio_5d": "institutional_investors_trading_summary:投信買賣超股數",
}
NEW_FIELDS = tuple(SOURCES)
LAG, WINDOW = 2, 5


def institutional_5d(market: pd.DataFrame) -> pd.DataFrame:
    """KEYS + NEW_FIELDS; the value for date t uses sessions t-6 .. t-2 of the same stock only."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    by = m["stock_id"]

    def window_sum(column: str) -> pd.Series:
        lagged = m.groupby("stock_id", sort=False)[column].shift(LAG)
        return lagged.groupby(by, sort=False).transform(lambda s: s.rolling(WINDOW, min_periods=WINDOW).sum())

    volume = window_sum(VOLUME)
    out = m[KEYS].copy()
    for name, column in SOURCES.items():
        out[name] = (window_sum(column) / volume.where(volume > 0)).replace([np.inf, -np.inf], np.nan)
    return out


def main(data_dir: Path, output: Path, configs: list[str]) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    features = features.merge(institutional_5d(market), on=KEYS, how="left", validate="one_to_one")
    features = features.sort_values(["date", "stock_id"]).reset_index(drop=True)

    def variant(config_id: str):
        config = replace(CONFIGS[config_id], extra=CONFIGS[config_id].extra + NEW_FIELDS)
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    names = {c: f"inst5d_{c.split('__')[0]}" for c in configs}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in configs})
    rows, info = [], {}
    for c in configs:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (previous best)", best, "previous best"), (f"{c} + institutional 5d", m, decision)]
    table = standard_table(rows, base)
    # Label-free description plus the training-period signal check (2020-2022 only, fold-1 training rows).
    early = features.loc[features["date"] < "2023-01-01", KEYS + list(NEW_FIELDS) + ["foreign_net_buy_ratio", "trust_net_buy_ratio"]]
    r = market.assign(r=market["etl:adj_close"] / market["etl:adj_open"] - 1)[KEYS + ["r"]]
    early = early.merge(r, on=KEYS)
    ic = {c: float(early.groupby("date").apply(lambda d: d[c].corr(d["r"], method="spearman"), include_groups=False).mean())
          for c in early.columns if c not in (*KEYS, "r")}
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"new_fields": NEW_FIELDS, "lag": LAG, "window": WINDOW, "rf_params": RF_PARAMS,
         "missing_share": features[list(NEW_FIELDS)].isna().mean().to_dict(),
         "mean_daily_rank_ic_2020_2022": ic, "paired_vs_previous_best": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs previous best:", json.dumps(info, indent=1))
    print("\nmean daily rank IC with r, 2020-2022 (100 stocks):", json.dumps(ic, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage3_1_v1")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    main(args.data_dir, args.output, args.configs)
