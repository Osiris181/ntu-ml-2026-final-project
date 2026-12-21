"""Evaluate preregistered Stage 10 saved CV scores without fitting models.

All score columns, including classifier probabilities shifted by -0.5, use >0.
Run as ``python -m members.jianxuan.stage10.eval_cv`` after all 15 parts exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.data_loader import load_market, load_metadata, validate_keys
from shared.splits import E1_SEEDS, FOLDS, evaluation_keys, split_market

ROOT = Path(__file__).resolve().parents[3]
ARMS = ("base", "equal_wyckoff", "market_offset", "sign_classifier", "weighted_classifier")
YEARS = tuple(fold.name for fold in FOLDS)
BOOTSTRAPS = 10_000
BLOCK_LENGTH = 5


def load_parts(parts: Path, data_dir: Path) -> pd.DataFrame:
    """Require exact raw-data target manifests and identical returns for all seeds."""
    target, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    frames = []
    for fold in FOLDS:
        _, evaluate = split_market(market, target, fold)
        expected = evaluation_keys(evaluate)
        prices = evaluate.set_index(["date", "stock_id"]).reindex(
            pd.MultiIndex.from_frame(expected[["date", "stock_id"]])
        )
        opening = prices["etl:adj_open"].to_numpy(dtype=float)
        closing = prices["etl:adj_close"].to_numpy(dtype=float)
        if not np.isfinite(opening).all() or not np.isfinite(closing).all() or (opening <= 0).any():
            raise ValueError(f"Invalid evaluation prices for {fold.name}")
        expected_r = (closing - opening) / opening
        first_seed_r = None
        for seed in E1_SEEDS:
            path = parts / f"{fold.name}_{seed}.csv.gz"
            frame = pd.read_csv(path, dtype={"stock_id": str, "fold": str})
            required = ["date", "stock_id", "fold", "seed", "r", *ARMS]
            if not set(required).issubset(frame.columns):
                raise ValueError(f"Missing required columns in {path}: {set(required) - set(frame.columns)}")
            frame = frame[required].copy()
            frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
            validate_keys(frame)
            if not frame["fold"].eq(fold.name).all() or not frame["seed"].eq(seed).all():
                raise ValueError(f"Incorrect fold or seed in {path}")
            frame = frame.sort_values(["date", "stock_id"]).reset_index(drop=True)
            if not frame[expected.columns].equals(expected):
                raise ValueError(f"Evaluation keys differ from shared target manifest in {path}")
            values = frame[["r", *ARMS]].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Missing or nonfinite returns/scores in {path}")
            if not np.allclose(frame["r"], expected_r, rtol=1e-12, atol=1e-14):
                raise ValueError(f"Returns differ from raw evaluation prices in {path}")
            if first_seed_r is None:
                first_seed_r = frame["r"].to_numpy().copy()
            elif not np.array_equal(frame["r"].to_numpy(), first_seed_r):
                raise ValueError(f"Returns differ across seeds in {path}")
            for arm in ("sign_classifier", "weighted_classifier"):
                if not frame[arm].between(-0.5, 0.5).all():
                    raise ValueError(f"Expected probability minus 0.5 in {path}: {arm}")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def metrics(frame: pd.DataFrame, groups: list[str], arms=ARMS) -> pd.DataFrame:
    rows = []
    for key, part in frame.groupby(groups, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for arm in arms:
            prediction = part[arm].to_numpy() > 0
            realized = part["r"].to_numpy()
            rows.append(dict(zip(groups, key)) | {
                "arm": arm,
                "official_score": float(np.mean((2 * prediction.astype(int) - 1) * realized)),
                "accuracy": float(np.mean(prediction == (realized > 0))),
                "n_eval": len(part),
            })
    return pd.DataFrame(rows)


def bootstrap_pairs(frame: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict:
    """Circular date resampling within years; rows and seeds stay synchronized."""
    rng = np.random.default_rng(42)
    sampled = np.zeros((BOOTSTRAPS, len(pairs)))
    observed = np.zeros(len(pairs))
    for year in YEARS:
        part = frame.loc[frame["fold"].eq(year)]
        r = part["r"].to_numpy()
        contributions = {
            arm: (2 * (part[arm].to_numpy() > 0).astype(int) - 1) * r
            for arm in dict.fromkeys(arm for pair in pairs for arm in pair)
        }
        differences = pd.DataFrame({
            str(i): contributions[arm] - contributions[reference]
            for i, (arm, reference) in enumerate(pairs)
        })
        differences["date"] = part["date"].to_numpy()
        daily = differences.groupby("date", sort=True)
        sums = daily.sum().to_numpy()
        counts = daily.size().to_numpy()
        year_mean = sums.sum(axis=0) / counts.sum()
        observed += year_mean / len(YEARS)
        n_dates = len(counts)
        n_blocks = (n_dates + BLOCK_LENGTH - 1) // BLOCK_LENGTH
        for start in range(0, BOOTSTRAPS, 250):
            stop = min(start + 250, BOOTSTRAPS)
            starts = rng.integers(n_dates, size=(stop - start, n_blocks))
            indices = (starts[..., None] + np.arange(BLOCK_LENGTH)) % n_dates
            indices = indices.reshape(stop - start, -1)[:, :n_dates]
            resampled = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
            sampled[start:stop] += (resampled - year_mean) / len(YEARS)
    return {
        pair: {
            "bootstrap_p_one_sided": float((1 + np.count_nonzero(sampled[:, i] >= observed[i])) / (BOOTSTRAPS + 1)),
            "bootstrap_observed_diff": float(observed[i]),
            "bootstrap_B": BOOTSTRAPS,
            "bootstrap_block_days": BLOCK_LENGTH,
            "bootstrap_seed": 42,
        }
        for i, pair in enumerate(pairs)
    }


def paired_gate(fold_metrics: pd.DataFrame, arm: str, reference: str) -> dict:
    scores = fold_metrics.pivot(index=["fold", "seed"], columns="arm", values="official_score")
    diff = scores[arm] - scores[reference]
    yearly = diff.groupby(level="fold").mean().reindex(YEARS)
    mean_diff = float(yearly.mean())
    wins = int((diff > 0).sum())
    worst_year_diff = float(yearly.min())
    result = {
        "reference": reference,
        "mean_diff": mean_diff,
        "wins": wins,
        "worst_year_diff": worst_year_diff,
        "gate_positive_mean": mean_diff > 0,
        "gate_ten_wins": wins >= 10,
        "gate_year_floor": worst_year_diff >= -0.00005,
        "decision": "Keep" if mean_diff > 0 and wins >= 10 and worst_year_diff >= -0.00005 else "Reject",
    }
    result.update({f"diff_{year}": float(yearly.loc[year]) for year in YEARS})
    return result


def evaluate(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    fold_metrics = metrics(frame, ["fold", "seed"])
    seed_cv = fold_metrics.groupby(["arm", "seed"], as_index=False).agg(
        cv_score=("official_score", "mean"), cv_accuracy=("accuracy", "mean"), n_eval=("n_eval", "sum")
    )
    deployment = frame.groupby(["fold", "date", "stock_id"], as_index=False)[list(ARMS)].mean()
    returns = frame.drop_duplicates(["fold", "date", "stock_id"])[["fold", "date", "stock_id", "r"]]
    deployment = deployment.merge(returns, on=["fold", "date", "stock_id"], validate="one_to_one")
    deployment_metrics = metrics(deployment, ["fold"])
    pairs = [(arm, "base") for arm in ARMS if arm != "base"]
    pairs.append(("weighted_classifier", "sign_classifier"))
    bootstrap = bootstrap_pairs(frame, pairs)
    rows = []
    for arm in ARMS:
        cv = seed_cv.loc[seed_cv["arm"].eq(arm)]
        deployed = deployment_metrics.loc[deployment_metrics["arm"].eq(arm)]
        row = {
            "arm": arm, "selection_score": float(cv["cv_score"].mean()),
            "cv_score_sample_std": float(cv["cv_score"].std(ddof=1)),
            "cv_accuracy": float(cv["cv_accuracy"].mean()),
            "deployment_cv_score": float(deployed["official_score"].mean()),
            "deployment_cv_accuracy": float(deployed["accuracy"].mean()),
        }
        row.update({f"cv_seed_{int(v.seed)}": float(v.cv_score) for v in cv.itertuples()})
        row.update({f"deployment_score_{v.fold}": float(v.official_score) for v in deployed.itertuples()})
        if arm != "base":
            row.update(paired_gate(fold_metrics, arm, "base"))
            row.update(bootstrap[(arm, "base")])
        rows.append(row)
    ancillary = paired_gate(fold_metrics, "weighted_classifier", "sign_classifier")
    ancillary.update(bootstrap[("weighted_classifier", "sign_classifier")])
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(output / "fold_seed_metrics.csv", index=False)
    seed_cv.to_csv(output / "seed_cv.csv", index=False)
    deployment_metrics.to_csv(output / "deployment_fold_metrics.csv", index=False)
    table.to_csv(output / "cv_table.csv", index=False)
    summary = {
        "preregistration": "members/jianxuan/stage10/PREREG.md",
        "threshold": "stored score > 0; classifier stored score = p_up - 0.5",
        "bootstrap": "year-stratified circular 5-trading-date blocks, all stocks/seeds synchronous; centered one-sided plus-one p; unadjusted descriptive only",
        "weighted_vs_sign_ancillary": ancillary,
        "rows_per_seed": int(len(frame) // len(E1_SEEDS)),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/jianxuan_stage10_cv")
    args = parser.parse_args()
    frame = load_parts(args.output / "parts", args.data_dir)
    table = evaluate(frame, args.output)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
