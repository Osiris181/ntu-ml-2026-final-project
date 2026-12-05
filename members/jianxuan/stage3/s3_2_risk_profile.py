"""Stage 3-2: a richer risk profile of each stock (ONE change, applied to each frozen config).

    uv run python -m members.jianxuan.stage3.s3_2_risk_profile          # about 13 min -> results/jianxuan_stage3_2_v1/

Hypothesis (from Stage 0): volatility (`atr_normalized`) is the one stable signal; describing a
stock's risk from several angles lets the forest rank "quiet vs lottery-like" stocks more sharply.
Change: add four fields. For date t each uses only sessions t-1 and earlier of the stock; the
market return of a past date is the equal-weight mean close-to-close return of all stocks that day.
  beta_60d          cov(stock, market) / var(market) of close-to-close returns, sessions t-60..t-1
                    (betting-against-beta, Frazzini & Pedersen 2014)
  idio_vol_20d      std of (stock - market) close-to-close return, t-20..t-1
                    (idiosyncratic-volatility effect, Ang et al. 2006)
  max_return_20d    largest close-to-close return in t-20..t-1 (lottery/MAX effect, Bali et al. 2011)
  intraday_vol_20d  std of the intraday return close/open - 1, t-20..t-1 (the target's own volatility)
Full windows are required, otherwise missing. Same training-row median imputation and
standardization as the other extra fields. Everything else equals the config's previous best.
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

OPEN, CLOSE = "etl:adj_open", "etl:adj_close"
NEW_FIELDS = ("beta_60d", "idio_vol_20d", "max_return_20d", "intraday_vol_20d")


def risk_profile(market: pd.DataFrame) -> pd.DataFrame:
    """KEYS + NEW_FIELDS; the value for date t uses sessions t-1 and earlier only."""
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    m["ret"] = m.groupby("stock_id", sort=False)[CLOSE].pct_change(fill_method=None)
    m["mkt"] = m.groupby("date")["ret"].transform("mean")
    m["intra"] = m[CLOSE] / m[OPEN] - 1
    parts = []
    for _, s in m.groupby("stock_id", sort=False):
        out = s[KEYS].copy()
        out["beta_60d"] = s["ret"].rolling(60, min_periods=60).cov(s["mkt"]) / s["mkt"].rolling(60, min_periods=60).var()
        out["idio_vol_20d"] = (s["ret"] - s["mkt"]).rolling(20, min_periods=20).std()
        out["max_return_20d"] = s["ret"].rolling(20, min_periods=20).max()
        out["intraday_vol_20d"] = s["intra"].rolling(20, min_periods=20).std()
        out[list(NEW_FIELDS)] = out[list(NEW_FIELDS)].shift(1)                 # through session t-1
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    out[list(NEW_FIELDS)] = out[list(NEW_FIELDS)].replace([np.inf, -np.inf], np.nan)
    return out


def main(data_dir: Path, output: Path, configs: list[str]) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target_ids, _ = load_metadata(data_dir)
    market, features = training_features(data_dir)
    features = features.merge(risk_profile(market), on=KEYS, how="left", validate="one_to_one")
    features = features.sort_values(["date", "stock_id"]).reset_index(drop=True)

    def variant(config_id: str):
        config = replace(CONFIGS[config_id], extra=CONFIGS[config_id].extra + NEW_FIELDS)
        return lambda train, valid, seed: {"top_half": fit_scores(train, valid, seed, config)(valid)}

    names = {c: f"risk_{c.split('__')[0]}" for c in configs}
    metrics, predictions, base = run_cv(market, features, target_ids, {names[c]: variant(c) for c in configs})
    rows, info = [], {}
    for c in configs:
        best = pd.read_csv(BEST_ROOT / c / "fold_metrics.csv")
        m = metrics.loc[metrics["config_id"] == f"{names[c]}__top_half"]
        decision, info[c] = decide(m, best)
        rows += [(f"{c} (previous best)", best, "previous best"), (f"{c} + risk profile", m, decision)]
    table = standard_table(rows, base)
    train_period = features.loc[features["date"] < "2023-01-01", ["atr_normalized", *NEW_FIELDS]]   # fold-1 training rows, no returns
    rho = train_period.corr(method="spearman")["atr_normalized"].round(3).to_dict()
    output.mkdir(parents=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv.gz", index=False)
    table.to_csv(output / "standard_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps(
        {"new_fields": NEW_FIELDS, "rf_params": RF_PARAMS,
         "missing_share": features[list(NEW_FIELDS)].isna().mean().to_dict(),
         "spearman_with_atr_normalized_2020_2022": rho, "paired_vs_previous_best": info}, indent=2) + "\n")
    print_table(table)
    print("\npaired vs previous best:", json.dumps(info, indent=1))
    print("\nSpearman with atr_normalized, 2020-2022:", rho)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage3_2_v1")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    main(args.data_dir, args.output, args.configs)
