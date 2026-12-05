"""Manually authorized, guarded, one-shot RF holdout batch. Never resume this run."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
ONCE = ROOT / 'results/jianxuan_stage10_holdout_once'
MODELS = ('base', 'equal_wyckoff', 'market_offset', 'sign_classifier', 'weighted_classifier')
SEEDS = (42, 64, 128, 256, 512)
CONSENT = '團隊核可 RF 首次一次性評估並知悉 E7 已評、此期間無團隊全盲性；已統整 RF 固定批次且不採全隊共用一次口徑'


def save_json(name, data):
    with (ONCE / name).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def existing_holdouts():
    matches = []
    for path in (ROOT / 'results').rglob('*'):
        if ONCE == path or ONCE in path.parents:
            continue
        name = path.name.lower()
        if 'jianxuan' in str(path.relative_to(ROOT)).lower() and (
                'holdout' in name or name.startswith(('test_metrics', 'test_predictions'))):
            matches.append(str(path.relative_to(ROOT)))
    return sorted(matches)


def worker():
    import platform
    import numpy as np
    import pandas as pd
    import sklearn
    from threadpoolctl import threadpool_limits
    from members.jianxuan.stage10.fit_cv import (
        BASE, WYCKOFF, PARAMS, build_features, classifier, frame_hash,
        intraday_returns, join_features, matrices, regression, training_target,
    )
    from shared.data_loader import KEYS, load_global, load_market, load_metadata
    from shared.evaluation import evaluate_predictions
    from shared.splits import E1_SEEDS, HOLDOUT, split_market

    if tuple(E1_SEEDS) != SEEDS or PARAMS['n_jobs'] != 7:
        raise RuntimeError('Frozen seed/worker contract changed')
    if existing_holdouts():
        raise RuntimeError('Another holdout artifact appeared after reservation')
    with threadpool_limits(limits=1):
        market = load_market(ROOT / 'data').drop(columns=['y'], errors='ignore')
        market = market.loc[market['date'].between('2020-01-01', HOLDOUT.eval_end)].copy()
        global_data = load_global(ROOT / 'data')
        global_data = global_data.loc[global_data['date'] <= HOLDOUT.eval_end].copy()
        target_ids, _ = load_metadata(ROOT / 'data')
        train_rows, test_rows = split_market(market, target_ids, HOLDOUT)
        if train_rows['date'].max() > pd.Timestamp('2025-12-31'):
            raise RuntimeError('Training extends beyond 2025')
        # Replay the same FinMind vintage as the registered CV even after daily updates.
        archive = ROOT / 'results/jianxuan_stage10_inputs'
        with (archive / 'sha256.csv').open() as handle:
            hashes = {row['path']: row['sha256'] for row in csv.DictReader(handle)}
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('margin.csv', 'daytrade.csv'):
                data = gzip.decompress((archive / (name + '.gz')).read_bytes())
                if hashlib.sha256(data).hexdigest() != hashes['data_finmind/' + name]:
                    raise ValueError('Snapshot hash mismatch: ' + name)
                (Path(tmp) / name).write_bytes(data)
            features = build_features(market, global_data, {'wyckoff'}, finmind_dir=Path(tmp))
        train = join_features(train_rows, features, KEYS + ['etl:adj_open', 'etl:adj_close'])
        test = join_features(test_rows, features, KEYS)
        target, target_info = training_target(train, BASE)
        offset = float(pd.Series(intraday_returns(train)).groupby(train['date'].reset_index(drop=True)).mean().mean())
        x, xt, pre = matrices(train, test, BASE.extra)
        xw, xwt, pre_w = matrices(train, test, BASE.extra + WYCKOFF)
        manifest = {'models': MODELS, 'seeds': SEEDS, 'params': PARAMS,
                    'decision': 'mean continuous scores across five seeds, then score > 0; ties are 0',
                    'classifier_score': 'p_up minus 0.5', 'market_offset': offset,
                    'target': target_info, 'train_end': str(train_rows['date'].max()),
                    'eval_start': HOLDOUT.eval_start, 'eval_end': HOLDOUT.eval_end,
                    'n_train': len(train), 'n_eval': len(test),
                    'hashes': {'market': frame_hash(market), 'global': frame_hash(global_data),
                               'features': frame_hash(features), 'train_keys': frame_hash(train[KEYS]),
                               'test_keys': frame_hash(test[KEYS]),
                               'target': hashlib.sha256(target.tobytes()).hexdigest()},
                    'preprocessing': {'base': pre, 'wyckoff': pre_w},
                    'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                 'pandas': pd.__version__, 'sklearn': sklearn.__version__}}
        save_json('frozen_before_fitting.json', manifest)
        scores, times = [], {}
        for seed in SEEDS:
            base, tb = regression(x, target, xt, seed)
            wy, tw = regression(xw, target, xwt, seed)
            sign, ts = classifier(x, target, xt, seed, False)
            weighted, tweight = classifier(x, target, xt, seed, True)
            result = test[KEYS].assign(seed=seed, base=base,
                equal_wyckoff=(base + wy) / 2, market_offset=base + offset,
                sign_classifier=sign, weighted_classifier=weighted)
            if not np.isfinite(result[list(MODELS)].to_numpy()).all():
                raise ValueError('Nonfinite frozen prediction')
            scores.append(result)
            times[str(seed)] = dict(base=tb, wyckoff=tw, sign_classifier=ts, weighted_classifier=tweight)
            print(f'finished frozen seed {seed}', flush=True)
        per_seed = pd.concat(scores, ignore_index=True)
        ensemble = per_seed.groupby(KEYS, as_index=False, sort=True)[list(MODELS)].mean()
        predictions = []
        for name in MODELS:
            predictions.append(ensemble[KEYS].assign(model=name, predicted_y=(ensemble[name] > 0).astype(int)))
        predictions = pd.concat(predictions, ignore_index=True)
        paths = []
        for name, frame in [('seed_scores.csv.gz', per_seed), ('ensemble_scores.csv.gz', ensemble),
                            ('predictions.csv.gz', predictions)]:
            path = ONCE / name
            with path.open('xb') as handle:
                frame.to_csv(handle, index=False, compression='gzip')
            paths.append(path)
        save_json('predictions_committed.json', {'sha256': {p.name: digest(p) for p in paths}, 'times': times})
        # Consume the sole scoring gate only after every model's predictions are durable.
        save_json('SCORING_STARTED.json', {'models': MODELS, 'time': time.time()})
        persisted = pd.read_csv(ONCE / 'predictions.csv.gz', dtype={'stock_id': str}, parse_dates=['date'])
        metrics = []
        for name in MODELS:
            pred = persisted.loc[persisted['model'] == name, KEYS + ['predicted_y']]
            metrics.append({'model': name, **evaluate_predictions(test_rows, pred)})
        save_json('metrics.json', {'frozen_batch': metrics, 'selection_or_retuning_allowed': False})
        save_json('COMPLETED.json', {'metrics_sha256': digest(ONCE / 'metrics.json')})
        print('Completed the sole frozen holdout batch; results are descriptive and cannot select a model.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-rf-only-run', action='store_true', help=CONSENT)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.confirm_rf_only_run:
        parser.error('Separate approval is required before using --confirm-rf-only-run.')
    if args.worker:
        if os.environ.get('STAGE10_ONCE_PARENT') != str(os.getppid()) or not (ONCE / 'RESERVED.json').is_file():
            raise RuntimeError('Worker requires its live authorized guard parent')
        worker()
        return
    prior = existing_holdouts()
    if prior:
        raise RuntimeError('Existing holdout artifacts require consolidation before any run: ' + ', '.join(prior))
    from members.jianxuan.stage10.guard_cv import production_busy
    if production_busy():
        raise RuntimeError('Production or PAUSE_CV is active; no once directory reserved')
    ONCE.mkdir(exist_ok=False)
    save_json('RESERVED.json', {'consent': CONSENT, 'models': MODELS, 'seeds': SEEDS,
                              'time': time.time(), 'source_sha256': digest(Path(__file__)),
                              'team_blinding': 'E7 already evaluated this period; no team-wide blindness remains',
                              'scope': 'RF first-use only; invalid under a team-wide single-use policy',
                              'policy': 'No retry, resume, overwrite, second batch, or post-test selection'})
    env = os.environ.copy()
    env['STAGE10_ONCE_PARENT'] = str(os.getpid())
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    child = None
    try:
        child = subprocess.Popen([sys.executable, '-u', '-m', 'members.jianxuan.stage10.run_holdout_once',
                                  '--confirm-rf-only-run', '--worker'], cwd=ROOT, env=env, start_new_session=True)
        paused = False
        while child.poll() is None:
            busy = production_busy()
            if busy != paused:
                os.killpg(child.pid, signal.SIGSTOP if busy else signal.SIGCONT)
                paused = busy
                print('Holdout paused' if busy else 'Holdout resumed', flush=True)
            time.sleep(1)
        if child.returncode:
            raise RuntimeError(f'Holdout worker failed ({child.returncode}); reservation remains consumed; no automatic retry')
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


if __name__ == '__main__':
    main()
