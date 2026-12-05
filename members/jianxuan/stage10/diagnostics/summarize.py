"""Validate all eight CV diagnostics and write equal-year permutation importance tables."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/jianxuan_stage10_pi"
BASE_GROUPS = {"institutional", "price_activity", "candle_volume", "margin", "daytrade"}
EXPECTED = {model: BASE_GROUPS for model in ("base", "market_offset", "sign_classifier",
                                             "weighted_classifier", "lgbm_a")}
EXPECTED.update(equal_wyckoff=BASE_GROUPS | {"wyckoff"},
                ridge_alpha={"institutional", "price_activity", "candle_volume"},
                lstm_e12={"institutional", "price_activity", "global"})


def main():
    combined = pd.concat([pd.read_csv(OUT / f"{name}.csv") for name in ("tabular", "lstm")], ignore_index=True)
    key = ["model", "fold", "group", "repeat"]
    expected = {(model, year, group, rep) for model, groups in EXPECTED.items() for group in groups
                for year in (2023, 2024, 2025) for rep in range(1,11)}
    if combined.duplicated(key).any() or set(combined[key].itertuples(index=False,name=None)) != expected:
        raise ValueError("Incomplete model/fold/group/repeat grid")
    np.testing.assert_allclose(combined.importance, combined.original_score - combined.permuted_score,
                               atol=5e-15,rtol=0)
    if combined.groupby(["model","fold"]).original_score.nunique().ne(1).any():
        raise ValueError("A group's unperturbed score changed")
    prior = pd.read_csv(ROOT / "results/jianxuan_stage10_followup/group_permutations.csv")
    ix = ["fold","repeat","group"]
    base = combined.loc[combined.model.eq("base")].set_index(ix).sort_index()
    prev = prior.set_index(ix).sort_index()
    assert base.index.equals(prev.index)
    np.testing.assert_allclose(base.importance,prev.importance,atol=5e-15,rtol=0)
    p = pd.read_csv(OUT / "tabular_parity.csv")
    q = pd.read_csv(OUT / "lstm_parity.csv")
    if p.decision_mismatches.ne(0).any() or not (q.probability_parity & q.decision_parity).all():
        raise ValueError("Baseline parity failure")
    parity_grid = set(zip(p.model,p.fold)) | set(zip(q.model,q.fold))
    if len(p)+len(q)!=24 or parity_grid != {(m,y) for m in EXPECTED for y in (2023,2024,2025)}:
        raise ValueError("Missing parity record")
    means = combined.groupby(["model","group","fold"]).importance.mean().unstack("fold")
    means["mean"] = means.mean(axis=1)
    means.to_csv(OUT / "group_importance.csv")
    wide = means["mean"].unstack("group")
    wide.to_csv(OUT / "comparison.csv")
    print(f"{len(expected)} verified permutations; 24 parity checks; RF matches all 150 prior draws")
    print(wide.to_string(float_format=lambda x:f"{x:+.7f}"))


if __name__ == "__main__":
    main()
