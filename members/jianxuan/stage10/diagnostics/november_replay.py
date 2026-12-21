"""Produce frozen-origin predictions, then score the sealed file in a separate invocation."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import add_all_stock_keys
from members.jianxuan.final.model import OPEN, CLOSE, FinalPreprocessor, training_target
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage9.common9 import BASE, SPECS, _model, build_features
from members.jianxuan.stage10.eval_cv import ROOT
from shared.data_loader import KEYS, load_metadata
from shared.evaluation import evaluate_predictions
from shared.splits import E1_SEEDS

OUT = ROOT / "results/jianxuan_stage10_backtest_1116_1124"
MARKET = ROOT / "data_new"
FIN = ROOT / "data_finmind"
CUTOFF = "2026-11-13"
DAYS = ["2026-11-" + s for s in ("16", "17", "18", "19", "20", "23", "24")]
ARMS = ["lgbm_b", "ens_base_lgbm_a", "retail_thr_0005", "lgbm_a", "sbl_wyckoff"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_through(src, dst, cutoff):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8-sig", newline="") as source, dst.open("w", newline="") as sink:
        reader, writer = csv.reader(source), csv.writer(sink)
        header = next(reader)
        writer.writerow(header)
        ix = header.index("date")
        for row in reader:
            if row[ix] <= cutoff:
                writer.writerow(row)


def prepare(directory):
    target, ids = load_metadata(ROOT / "data")
    files = [Path("market") / f"{stock}.csv" for stock in ids] + [Path("global/global_data.csv")]
    for path in files:
        copy_through(MARKET / path, directory / path, CUTOFF)
    fin = directory / "finmind"
    for name in ("daytrade", "margin", "sbl", "per", "dividend"):
        copy_through(FIN / f"{name}.csv", fin / f"{name}.csv", CUTOFF)
    market, global_data, _ = load_inputs(ROOT / "data", directory)
    last = pd.Timestamp(CUTOFF)
    if market.date.max() != last or global_data.date.max() > last or market[market.date.eq(last)].stock_id.nunique() != 100:
        raise ValueError("Invalid history at forecast origin")
    source_hashes = {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*.csv"))}
    extended = add_all_stock_keys(market, DAYS[:1], ids)
    features = build_features(extended, global_data, {"sbl", "wyckoff"}, fin)
    train = join_features(market, features, KEYS + [OPEN, CLOSE])
    test = features.loc[features.date.eq(DAYS[0]) & features.stock_id.isin(target)].sort_values("stock_id")
    if sorted(test.stock_id) != sorted(target) or train.date.max() != last:
        raise ValueError("Incomplete target universe or ineligible training dates")
    return train, test, source_hashes


def forecast():
    OUT.mkdir(exist_ok=True)
    if (OUT / "manifest.json").exists():
        raise FileExistsError("Predictions already sealed")
    with tempfile.TemporaryDirectory() as tmp:
        train, test, source_hashes = prepare(Path(tmp))
    target, _ = training_target(train, BASE)
    mean_scores = {}
    seed_rows = []
    for spec_name in ("lgbm_b", "lgbm_a", "base", "sbl_wyckoff"):
        spec = SPECS[spec_name]
        pre = FinalPreprocessor(BASE.extra + spec.extra(), BASE.drop).fit(train)
        x, xt = pre.transform(train).to_numpy(), pre.transform(test).to_numpy()
        scores = []
        for seed in E1_SEEDS:
            model = _model(spec, seed).set_params(n_jobs=7)
            model.fit(x, target)
            scores.append(model.predict(xt))
            print(f"{spec_name} seed {seed} complete", flush=True)
            seed_rows.append(test[["stock_id"]].assign(spec=spec_name, seed=seed, score=scores[-1]))
        mean_scores[spec_name] = np.mean(scores, axis=0)
    score = pd.DataFrame(mean_scores, index=test.stock_id)
    score["ens_base_lgbm_a"] = (score.base + score.lgbm_a) / 2
    score["retail_thr_0005"] = score.base
    if not np.isfinite(score.to_numpy()).all():
        raise ValueError("Nonfinite scores")
    parts = []
    for method in ARMS:
        threshold = .0005 if method == "retail_thr_0005" else 0.
        decisions = score[method].rename("score").reset_index()
        decisions["predicted_y"] = (decisions.score > threshold).astype(int)
        parts.extend(decisions.assign(date=day, method=method) for day in DAYS)
    pd.concat(seed_rows).to_csv(OUT / "seed_scores.csv", index=False)
    path = OUT / "predictions.csv"
    pd.concat(parts).to_csv(path, index=False)
    metadata = dict(prediction_sha256=digest(path), train_end=CUTOFF, train_rows=len(train),
                    train_start=str(train.date.min().date()), seeds=list(E1_SEEDS),
                    mode="freeze_model_and_all_observations", eligible_snapshot_sha256=source_hashes)
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def evaluate():
    path = OUT / "predictions.csv"
    if digest(path) != json.loads((OUT / "manifest.json").read_text())["prediction_sha256"]:
        raise ValueError("Prediction seal mismatch")
    preds = pd.read_csv(path, dtype={"stock_id": str})
    target, _ = load_metadata(ROOT / "data")
    prices = []
    for stock in target:
        frame = pd.read_csv(MARKET / "market" / f"{stock}.csv", usecols=["date", OPEN, CLOSE])
        section = frame[frame.date.between(DAYS[0], DAYS[-1])]
        if sorted(section.date) != DAYS or (section[[OPEN, CLOSE]] <= 0).any().any():
            raise ValueError(f"Incomplete actuals for {stock}")
        prices.append(section.assign(stock_id=stock))
    truth = pd.concat(prices)
    expected = pd.MultiIndex.from_product([ARMS, DAYS, target], names=["method", "date", "stock_id"])
    actual = pd.MultiIndex.from_frame(preds[expected.names])
    if not actual.is_unique or len(actual)!=len(expected) or len(expected.difference(actual)):
        raise ValueError("Incomplete prediction grid")
    rows = []
    for (method, day), group in preds.groupby(["method", "date"], sort=False):
        metrics = evaluate_predictions(truth[truth.date.eq(day)], group)
        rows.append(dict(method=method, date=day, n_up=int(group.predicted_y.sum()), **metrics))
    daily = pd.DataFrame(rows)
    daily.to_csv(OUT / "daily_scores.csv", index=False)
    table = daily.pivot(index="date", columns="method", values="official_score")[ARMS]
    table.loc["total"] = table.sum()
    table.to_csv(OUT / "scores_by_day.csv")
    print(table.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        evaluate()
    else:
        forecast()
