"""Registered 2022–2025 monthly MLP feature comparison and Ridge benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from members.zhenci.mlp.experiment import BASE, BASELINE, CONFIG, TARGET_SCALE, decode, digest, write_json
from members.zhenci.mlp.sentiment_experiment import COUNTS, MATRIX, MIDNIGHT
from members.jianxuan.final.model import FinalPreprocessor, intraday_returns, training_target
from members.zhenci.ridge_regression.l3.train_l3 import DELTA_MULTIPLIER, PARAMS, taiex_thresholds
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import OPEN, CLOSE, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import E1_SEEDS

TRAIN_START = "2020-03-01"
MONTHS = tuple(pd.period_range("2022-01", "2025-12", freq="M").astype(str))
VALID_DAYS = 120
MAX_EPOCHS = 20
PATIENCE = 5
SEEDS = E1_SEEDS
ARMS = {"MLP-baseline": (), "MLP-counts": COUNTS}
RIDGE = "W4-4-B-monthly"
F0 = BASE / "processed/f0.csv"
COUNTS_FILE = MATRIX / "n1_features.csv"
PROTOCOL = HERE / "WALK_FORWARD_PROTOCOL.md"
_DATA = None
_IDS = None


def registration():
    source = json.loads((MIDNIGHT / "combined/local/training/manifest.json").read_text())
    assert digest(COUNTS_FILE) == source["mops_features"]["N1-MOPS"]
    return {"protocol_sha256": digest(PROTOCOL), "training_start": TRAIN_START, "months": list(MONTHS),
            "validation_trading_days": VALID_DAYS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "seeds": list(SEEDS), "mlp_params": decode(BASELINE), "arms": {key: list(value) for key, value in ARMS.items()},
            "ridge": {"params": PARAMS, "half_life_years": .25, "delta_multiplier": DELTA_MULTIPLIER},
            "bootstrap": {"draws": 10000, "block_sizes": [5, 20, 60], "seed": 42},
            "minimum_gain": .0003, "family": ["MLP-counts vs MLP-baseline", "MLP-counts vs W4-4-B-monthly"],
            "f0_sha256": digest(F0), "counts_sha256": digest(COUNTS_FILE), "metadata_sha256": digest(BASE / "info.json"),
            "scikit_learn": sklearn.__version__}


def initialize():
    global _DATA, _IDS
    _IDS, _ = load_metadata(BASE)
    market = load_market(BASE).loc[lambda x: x.date.between(TRAIN_START, "2025-12-31"), KEYS + [OPEN, CLOSE]]
    f0 = load_f0_dataset(F0)
    counts = pd.read_csv(COUNTS_FILE, dtype={"stock_id": str}, parse_dates=["date"])
    _DATA = market.merge(f0, on=KEYS, validate="one_to_one").merge(counts, on=KEYS, validate="one_to_one")
    assert len(_DATA) == len(market) and _DATA[[OPEN, CLOSE]].gt(0).all().all()
    _DATA = _DATA.sort_values(["date", "stock_id"]).reset_index(drop=True)


def neural_fit(train, val, test, seed):
    """Use explicit chronological validation and retain the best epoch's weights."""
    params = decode(BASELINE)
    # A RandomState object preserves the random stream across partial_fit calls.
    model = MLPRegressor(**params, random_state=np.random.RandomState(seed))
    best_loss, best_epoch, snapshot = np.inf, 0, None
    trace = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, MAX_EPOCHS + 1):
            model.partial_fit(train[0], train[1])
            loss = float(np.square(model.predict(val[0]) - val[1]).mean())
            if not np.isfinite(loss):
                raise ValueError("Nonfinite chronological validation MSE")
            trace.append(loss)
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                snapshot = ([w.copy() for w in model.coefs_], [b.copy() for b in model.intercepts_])
            if epoch - best_epoch >= PATIENCE:
                break
    model.coefs_, model.intercepts_ = snapshot
    prediction = model.predict(test) / TARGET_SCALE
    assert np.isfinite(prediction).all() and best_epoch > 0
    return prediction, best_epoch, trace


def run_month(month, output):
    start = time.perf_counter()
    folder = output / "months" / month
    folder.mkdir(parents=True, exist_ok=True)
    first = pd.Period(month, freq="M").start_time
    next_month = (pd.Period(month, freq="M") + 1).start_time
    frame = _DATA
    target = frame.stock_id.isin(_IDS)
    earlier = frame.loc[frame.date.lt(first)]
    earlier_dates = pd.DatetimeIndex(earlier.loc[earlier.stock_id.isin(_IDS), "date"].unique())
    if len(earlier_dates) <= VALID_DAYS:
        raise ValueError(f"Insufficient preceding target trading dates for {month}")
    validation_dates = earlier_dates[-VALID_DAYS:]
    train = earlier.loc[earlier.date.lt(validation_dates[0])].reset_index(drop=True)
    valid = earlier.loc[earlier.date.isin(validation_dates) & earlier.stock_id.isin(_IDS)].reset_index(drop=True)
    test = frame.loc[frame.date.ge(first) & frame.date.lt(next_month) & target].reset_index(drop=True)
    assert train.date.max() < valid.date.min() <= valid.date.max() < test.date.min()
    assert valid.date.nunique() == VALID_DAYS and set(test.stock_id) == set(_IDS)
    quotes = test[KEYS + [OPEN, CLOSE]]
    training_y, clip = training_target(train, CONFIG)
    validation_y = np.clip(intraday_returns(valid), clip["clip_low"], clip["clip_high"])
    y, yv = training_y * TARGET_SCALE, validation_y * TARGET_SCALE
    rows, metrics, traces = [], [], []
    baseline_matrices = None
    with threadpool_limits(limits=1):
        for arm, extras in ARMS.items():
            pre = FinalPreprocessor(extras, CONFIG.drop).fit(train)
            x, xv, xt = (np.ascontiguousarray(pre.transform(i).to_numpy()) for i in (train, valid, test))
            if baseline_matrices is None:
                baseline_matrices = (x, xv, xt)
            else:
                for base, augmented in zip(baseline_matrices, (x, xv, xt), strict=True):
                    np.testing.assert_array_equal(base, augmented[:, :base.shape[1]])
            for seed in SEEDS:
                clock = time.perf_counter()
                prediction, best_epoch, trace = neural_fit((x, y), (xv, yv), xt, seed)
                calls = test[KEYS].assign(predicted_y=(prediction > 0).astype(int))
                result = evaluate_predictions(quotes, calls)
                metrics.append({"month": month, "arm": arm, "seed": seed, "best_epoch": best_epoch,
                    "epochs_run": len(trace), "validation_mse": trace[best_epoch-1], "seconds": time.perf_counter()-clock, **result})
                rows.append(calls.assign(arm=arm, seed=seed, month=month, predicted_return=prediction))
                traces.extend({"month": month, "arm": arm, "seed": seed, "epoch": i+1, "validation_mse": loss}
                              for i, loss in enumerate(trace))
            del x, xv, xt
        del baseline_matrices

        # Ridge has no early-stopping stage. Its policy uses every preceding session.
        ridge_pre = FinalPreprocessor((), CONFIG.drop).fit(earlier)
        r = intraday_returns(earlier)
        cutoff = first - pd.Timedelta(days=1)
        age = (cutoff-earlier.date).dt.days.to_numpy(dtype=float)
        weights = np.exp2(-age/(365.25*.25))
        weights /= weights.mean()
        model = Ridge(**PARAMS).fit(ridge_pre.transform(earlier), r, sample_weight=weights)
        prediction = model.predict(ridge_pre.transform(test))
        limits = taiex_thresholds(test.taiex_return.to_numpy(), float(DELTA_MULTIPLIER*np.abs(r).mean()))
        calls = test[KEYS].assign(predicted_y=(prediction > limits).astype(int))
        metrics.append({"month": month, "arm": RIDGE, "seed": 42, **evaluate_predictions(quotes, calls)})
        rows.append(calls.assign(arm=RIDGE, seed=42, month=month, predicted_return=prediction))

    predictions = pd.concat(rows, ignore_index=True)
    assert len(predictions) == len(test)*(2*len(SEEDS)+1)
    assert predictions.groupby(["arm", "seed"]).size().eq(len(test)).all()
    outputs = {"predictions.csv.gz": predictions, "metrics.csv": pd.DataFrame(metrics), "epoch_trace.csv": pd.DataFrame(traces)}
    for name, table in outputs.items():
        table.to_csv(folder / name, index=False)
    write_json(folder / "manifest.json", {"month": month, "fit_start": train.date.min().date().isoformat(),
        "fit_end": train.date.max().date().isoformat(), "validation_start": valid.date.min().date().isoformat(),
        "validation_end": valid.date.max().date().isoformat(), "validation_days": valid.date.nunique(),
        "fit_rows": len(train), "validation_rows": len(valid), "evaluation_rows": len(test), "ridge_fit_rows": len(earlier),
        "ridge_fit_end": earlier.date.max().date().isoformat(), "clip": clip,
        "seconds": time.perf_counter()-start, "output_sha256": {name: digest(folder/name) for name in outputs}})
    means = pd.DataFrame(metrics).groupby("arm").official_score.mean()*1e4
    return month, len(test), float(time.perf_counter()-start), {name: float(value) for name, value in means.items()}


def complete_month(output, month):
    folder = output / "months" / month
    path = folder / "manifest.json"
    if not path.exists():
        return False
    state = json.loads(path.read_text())
    assert state["month"] == month and state["validation_days"] == VALID_DAYS
    for name, expected in state["output_sha256"].items():
        assert digest(folder / name) == expected
    return True


def report(output):
    months = output / "months"
    assert all(complete_month(output, month) for month in MONTHS)
    pred = pd.concat([pd.read_csv(months/month/"predictions.csv.gz", dtype={"stock_id": str}, parse_dates=["date"]) for month in MONTHS], ignore_index=True)
    metrics = pd.concat([pd.read_csv(months/month/"metrics.csv") for month in MONTHS], ignore_index=True)
    quotes = load_market(BASE)
    actual = quotes[KEYS].assign(r=intraday_returns(quotes))
    rows = pred.merge(actual, on=KEYS, validate="many_to_one")
    assert len(rows)==len(pred)
    rows["score"] = (2*rows.predicted_y-1)*rows.r
    daily_seed = rows.groupby(["month", "date", "arm", "seed"]).agg(official_score=("score", "mean"), n_eval=("score", "size")).reset_index()
    daily = daily_seed.groupby(["month", "date", "arm"]).agg(official_score=("official_score", "mean"), n_eval=("n_eval", "first")).reset_index()
    panel = daily.pivot(index="date", columns="arm", values="official_score")
    assert panel.notna().all().all() and len(panel) > 900
    assert daily_seed.loc[daily_seed.arm.isin(ARMS)].groupby(["date", "arm"]).size().eq(len(SEEDS)).all()
    monthly = daily.groupby(["month", "arm"]).official_score.mean().unstack("arm")
    periods = {"full_2022_2025": panel, "2022_2024_retrospective": panel.loc[panel.index.year <= 2024],
               "2025_retrospective": panel.loc[panel.index.year == 2025]}
    summaries = []
    for scope, frame in periods.items():
        for name in frame:
            values = frame[name]
            month_values = values.groupby(values.index.to_period("M")).mean()
            summaries.append({"scope": scope, "arm": name, "sessions": len(values), "mean_score": values.mean(),
                 "daily_std": values.std(), "worst_month": month_values.min(), "positive_months": int(month_values.gt(0).sum()),
                 "months": len(month_values)})
    rng = np.random.default_rng(42)
    comparisons = []
    n = len(panel)
    for block in (5,20,60):
        starts = rng.integers(n, size=(10000,(n+block-1)//block))
        indices = ((starts[..., None]+np.arange(block)) % n).reshape(len(starts),-1)[:,:n]
        for reference in ("MLP-baseline",RIDGE):
            delta = panel["MLP-counts"].sub(panel[reference]).to_numpy()
            estimate = float(delta.mean())
            boot = delta[indices].mean(axis=1)
            low,high = np.quantile(boot,[.025,.975])
            p = (1+int((np.abs(boot-estimate)>=abs(estimate)).sum()))/(len(boot)+1)
            wins = int(monthly["MLP-counts"].gt(monthly[reference]).sum())
            comparisons.append({"candidate":"MLP-counts","reference":reference,"block_days":block,"mean_delta":estimate,
                                "lower_95":low,"upper_95":high,"p_two_sided":p,"positive_months":wins,"months":len(monthly)})
    paired = pd.DataFrame(comparisons)
    primary = paired.loc[paired.block_days.eq(20)].sort_values("p_two_sided")
    adjusted = np.minimum(1,np.maximum.accumulate(primary.p_two_sided.to_numpy()*np.arange(len(primary),0,-1)))
    paired.loc[primary.index,"holm_p"] = adjusted
    paired["qualifies"] = (paired.block_days.eq(20)&paired.mean_delta.ge(.0003)&paired.lower_95.gt(0)&
                            paired.positive_months.gt(paired.months/2)&paired.holm_p.lt(.05))
    summary = pd.DataFrame(summaries)
    monthly.reset_index().to_csv(output/"monthly_scores.csv",index=False)
    daily.to_csv(output/"daily_scores.csv",index=False)
    metrics.to_csv(output/"fit_metrics.csv",index=False)
    summary.to_csv(output/"summary.csv",index=False)
    paired.to_csv(output/"paired_tests.csv",index=False)
    write_json(output/"manifest.json",{"registration_sha256":digest(output/"registration.json"),
        "source_code_sha256":digest(Path(__file__)), "months":len(MONTHS), "sessions":n,"mlp_fits":len(MONTHS)*len(SEEDS)*2,
        "ridge_fits":len(MONTHS),"month_manifests":{m:digest(months/m/"manifest.json") for m in MONTHS},
        "output_sha256":{name:digest(output/name) for name in ("monthly_scores.csv","daily_scores.csv","fit_metrics.csv","summary.csv","paired_tests.csv")}})
    print(summary.to_string(index=False),flush=True)
    print(paired.to_string(index=False),flush=True)


def main(output, workers, resume):
    state = json.loads(json.dumps(registration()))
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        if json.loads((output/"registration.json").read_text()) != state:
            raise ValueError("Registered design or data changed")
    else:
        output.mkdir(parents=True)
        write_json(output/"registration.json",state)
    pending = [month for month in MONTHS if not complete_month(output,month)]
    print(f"Registered {len(MONTHS)} months, {len(MONTHS)*len(SEEDS)*2} MLP fits and {len(MONTHS)} Ridge fits; {len(pending)} months pending",flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
            tasks={pool.submit(run_month,month,output):month for month in pending}
            for i, future in enumerate(as_completed(tasks), len(MONTHS)-len(pending)+1):
                month,keys,seconds,scores=future.result()
                print(f"{i}/{len(MONTHS)} {month}: {keys} keys, {seconds:.1f}s, " + ", ".join(f"{a} {s:+.2f} bp" for a,s in scores.items()),flush=True)
    report(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"local/walk_forward_v1")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    main(args.output.resolve(),args.workers,args.resume)
