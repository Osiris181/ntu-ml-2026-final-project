"""Rank saved Phase 2 candidates that passed Keep against retail/natural on the same CV folds."""
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.stage1.common import decide
from members.jianxuan.stage9.s9_eval import ENSEMBLES
from members.jianxuan.stage10.eval_cv import E1_SEEDS, ROOT, YEARS

KEY = ["fold", "date", "stock_id"]
RESULTS = ROOT / "results"
S9 = RESULTS / "jianxuan_stage9_cv_v1"
S10 = RESULTS / "jianxuan_stage10_cv"


def read_saved(path: Path):
    return pd.read_csv(path, dtype={k: str for k in KEY})


def average(frame, expected):
    matrix = frame.pivot(index=KEY, columns="seed", values="score")
    if (set(matrix.columns) != set(E1_SEEDS) or not matrix.index.equals(expected)
            or not np.isfinite(matrix.to_numpy()).all()):
        raise ValueError("Five complete seeds on identical evaluation rows are required")
    return matrix.mean(axis=1)


def main():
    ref = pd.concat([read_saved(S10 / "parts" / f"{year}_42.csv.gz") for year in YEARS])
    returns = ref.set_index(KEY, verify_integrity=True).r.sort_index()
    assert np.isfinite(returns).all()
    rows = []

    def record(spec, rule, scores, win_count, source):
        threshold = float(rule.removeprefix("thr_")) if rule.startswith("thr_") else 0
        if rule != "natural" and not rule.startswith("thr_"):
            raise ValueError(rule)
        pnl = (2 * (scores > threshold).astype(int) - 1) * returns
        yearly = pnl.groupby(level="fold").mean()
        rows.append(dict(method=spec, rule=rule, deployment_cv=yearly.mean(), **yearly.to_dict(),
                         wins_vs_retail=win_count, gate_source=source))

    summary = read_saved(S9 / "cv_table.csv")
    keep = summary[summary.decision_vs_natural.eq("Keep") & ~summary.spec.isin(["revenue", "ens_features_all"])]
    cache = {}
    for row in keep.itertuples():
        members = ENSEMBLES.get(row.spec, [row.spec])
        for name in members:
            if name not in cache:
                cache[name] = average(read_saved(S9 / "preds" / f"{name}.csv.gz"), returns.index)
        score = sum(cache[name] for name in members) / len(members)
        record(row.spec, row.rule, score, row.wins, "jianxuan_stage9_cv_v1/cv_table.csv")
    record("base", "natural", cache["base"], None, "reference")

    # Stage 8 B saved the same continuous score under a config ID ending in top_half.
    # Use the natural-rule metrics and gate explicitly.
    stage8 = RESULTS / "jianxuan_stage8_b_v1"
    metrics = read_saved(stage8 / "fold_metrics_natural.csv")
    decision, info = decide(metrics[metrics.config_id.eq("sbl__top_half")],
                            metrics[metrics.config_id.eq("base__top_half")])
    if decision == "Keep":
        chunks = pd.read_csv(stage8 / "validation_predictions.csv.gz", dtype={k: str for k in KEY}, chunksize=100000)
        data = pd.concat(chunk[chunk.config_id.eq("sbl__top_half")] for chunk in chunks)
        record("sbl", "natural", average(data, returns.index), info["wins"], "jianxuan_stage8_b_v1/fold_metrics_natural.csv")

    for arm in read_saved(S10 / "cv_table.csv").itertuples():
        if arm.arm in ("base", "equal_wyckoff"):
            name = "base" if arm.arm == "base" else "ens_base_wyckoff"
            old = next(r for r in rows if r["method"] == name and r["rule"] == "natural")
            assert np.isclose(old["deployment_cv"], arm.deployment_cv_score, rtol=0, atol=1e-14)
        elif arm.decision == "Keep":
            rows.append(dict(method=arm.arm, rule="natural", deployment_cv=arm.deployment_cv_score,
                             **{y: getattr(arm, f"deployment_score_{y}") for y in YEARS},
                             wins_vs_retail=int(arm.wins), gate_source="jianxuan_stage10_cv/cv_table.csv"))
    ranked = pd.DataFrame(rows).sort_values("deployment_cv", ascending=False)
    out = RESULTS / "jianxuan_stage10_phase2_ranking"
    out.mkdir(exist_ok=True)
    ranked.to_csv(out / "ranking.csv", index=False)
    print(ranked.to_string(index=False))


if __name__ == "__main__":
    main()
