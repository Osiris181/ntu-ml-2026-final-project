"""Registered Stage 10 CV; launch through guard_cv, never through production workflows."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from threadpoolctl import threadpool_limits

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.model import FinalPreprocessor, RF_PARAMS, intraday_returns, training_target
from members.jianxuan.stage9.common9 import BASE, WYCKOFF, build_features
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.splits import E1_SEEDS, FOLDS, split_market

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/jianxuan_stage10_cv'
SAVED = ROOT / 'results/jianxuan_stage9_cv_v1/preds'
JOIN = ['date', 'stock_id', 'fold', 'seed']
SCORES = ['base', 'equal_wyckoff', 'market_offset', 'sign_classifier', 'weighted_classifier']
PARAMS = {**RF_PARAMS, 'n_jobs': 7}


def frame_hash(frame):
    digest = hashlib.sha256()
    digest.update(json.dumps(list(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def saved_scores(name, expected):
    frame = pd.read_csv(SAVED / f'{name}.csv.gz', dtype={'stock_id': str, 'fold': str}, parse_dates=['date'])
    if frame[JOIN].isna().any().any() or frame.duplicated(JOIN).any():
        raise ValueError(f'{name}: invalid saved keys')
    joined = expected.merge(frame[JOIN + ['score']], on=JOIN, how='outer', indicator=True, validate='one_to_one')
    if not joined['_merge'].eq('both').all() or not np.isfinite(joined['score']).all():
        raise ValueError(f'{name}: saved predictions differ from complete expected CV keys')
    return joined.drop(columns='_merge')


def matrices(train, valid, extra):
    start = time.perf_counter()
    pre = FinalPreprocessor(extra, BASE.drop).fit(train)
    x, xv = pre.transform(train), pre.transform(valid)
    return x.to_numpy(), xv.to_numpy(), {
        'preprocess_seconds': time.perf_counter() - start,
        'preprocessor': pre.to_state(), 'train_input_hash': frame_hash(x),
        'valid_input_hash': frame_hash(xv), 'columns': list(x.columns),
    }


def regression(x, target, xv, seed):
    start = time.perf_counter()
    model = RandomForestRegressor(**PARAMS, random_state=seed).fit(x, target)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    scores = model.predict(xv)
    return scores, {'train_seconds': fit_seconds, 'predict_seconds': time.perf_counter() - start}


def classifier(x, target, xv, seed, weighted):
    start = time.perf_counter()
    model = RandomForestClassifier(**PARAMS, random_state=seed, class_weight=None)
    model.fit(x, (target > 0).astype(int), sample_weight=np.abs(target) if weighted else None)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    probabilities = model.predict_proba(xv)
    matches = np.flatnonzero(model.classes_ == 1)
    p_up = probabilities[:, matches[0]] if len(matches) else np.zeros(len(xv))
    return p_up - .5, {'train_seconds': fit_seconds, 'predict_seconds': time.perf_counter() - start}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = OUT / 'parts'
    parts.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        market = load_market(ROOT / 'data')
        market = market.loc[market['date'].between('2020-01-01', '2025-12-31')].copy()
        global_data = load_global(ROOT / 'data')
        global_data = global_data.loc[global_data['date'] <= '2025-12-31'].copy()
        target_ids, _ = load_metadata(ROOT / 'data')
        features = build_features(market, global_data, {'wyckoff'})
        units, expected = {}, []
        for fold in FOLDS:
            tr, va = split_market(market, target_ids, fold)
            train = join_features(tr, features, KEYS + ['etl:adj_open', 'etl:adj_close'])
            valid = join_features(va, features, KEYS)
            units[fold.name] = train, valid, intraday_returns(va)
            for seed in E1_SEEDS:
                expected.append(valid[KEYS].assign(fold=fold.name, seed=seed))
        expected = pd.concat(expected, ignore_index=True)[JOIN]
        saved = {name: saved_scores(name, expected) for name in ('base', 'wyckoff')}
        inputs = {'market': frame_hash(market), 'global': frame_hash(global_data),
                  'features': frame_hash(features), 'expected_keys': frame_hash(expected),
                  'saved_scores': {name: frame_hash(frame) for name, frame in saved.items()}}
        versions = {'python': platform.python_version(), 'numpy': np.__version__,
                    'pandas': pd.__version__, 'sklearn': sklearn.__version__}
        train, valid, _ = units[FOLDS[0].name]
        target, _ = training_target(train, BASE)
        x, xv, parity_inputs = matrices(train, valid, BASE.extra)
        parity_score, parity_times = regression(x, target, xv, E1_SEEDS[0])
        ref = valid[KEYS].merge(saved['base'].loc[(saved['base']['fold'] == FOLDS[0].name)
                               & (saved['base']['seed'] == E1_SEEDS[0])], on=KEYS, validate='one_to_one')['score'].to_numpy()
        max_diff = float(np.max(np.abs(parity_score - ref)))
        reuse = bool(np.allclose(parity_score, ref, rtol=1e-10, atol=1e-12))
        parity = {'fold': FOLDS[0].name, 'seed': E1_SEEDS[0], 'max_abs_diff': max_diff,
                  'reuse_saved_controls': reuse, 'inputs': parity_inputs, 'times': parity_times}
        write_json(OUT / 'preflight.json', {'inputs': inputs, 'versions': versions, 'parity': parity, 'params': PARAMS})
        print(f'base parity max difference {max_diff:.12g}; reuse saved controls={reuse}', flush=True)
        for fold in FOLDS:
            train, valid, returns = units[fold.name]
            target, _ = training_target(train, BASE)
            offset = float(pd.Series(intraday_returns(train)).groupby(train['date'].reset_index(drop=True)).mean().mean())
            x, xv, pre_info = matrices(train, valid, BASE.extra)
            xw = xwv = wy_info = None
            if not reuse:
                xw, xwv, wy_info = matrices(train, valid, BASE.extra + WYCKOFF)
            for seed in E1_SEEDS:
                path = parts / f'{fold.name}_{seed}.csv.gz'
                meta_path = parts / f'{fold.name}_{seed}.json'
                identity = {'inputs': inputs, 'versions': versions, 'fold': fold.name, 'seed': seed,
                            'reuse_saved_controls': reuse, 'params': PARAMS}
                if path.exists() and meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    old = pd.read_csv(path, dtype={'stock_id': str, 'fold': str}, parse_dates=['date'])
                    if meta.get('identity') != identity or frame_hash(old) != meta.get('output_hash'):
                        raise ValueError(f'Stale or altered completed part: {path}')
                    print(f'skip complete {fold.name}/{seed}', flush=True)
                    continue
                times = {}
                controls = {}
                for name in ('base', 'wyckoff'):
                    if reuse:
                        rows = saved[name].loc[(saved[name]['fold'] == fold.name) & (saved[name]['seed'] == seed)]
                        controls[name] = valid[KEYS].merge(rows, on=KEYS, validate='one_to_one')['score'].to_numpy()
                    elif name == 'base' and fold == FOLDS[0] and seed == E1_SEEDS[0]:
                        controls[name], times[name] = parity_score, parity_times
                    else:
                        controls[name], times[name] = regression(x if name == 'base' else xw, target,
                                                               xv if name == 'base' else xwv, seed)
                result = valid[KEYS].assign(fold=fold.name, seed=seed, r=returns, base=controls['base'],
                    equal_wyckoff=(controls['base'] + controls['wyckoff']) / 2,
                    market_offset=controls['base'] + offset)
                for name, weighted in [('sign_classifier', False), ('weighted_classifier', True)]:
                    result[name], times[name] = classifier(x, target, xv, seed, weighted)
                result = result[['date', 'stock_id', 'fold', 'seed', 'r'] + SCORES]
                if not np.isfinite(result[['r'] + SCORES].to_numpy()).all():
                    raise ValueError('Nonfinite output')
                temp = path.with_name(path.name + '.tmp')
                result.to_csv(temp, index=False, compression='gzip')
                os.replace(temp, path)
                persisted = pd.read_csv(path, dtype={'stock_id': str, 'fold': str}, parse_dates=['date'])
                write_json(meta_path, {'identity': identity, 'market_offset': offset, 'times': times,
                    'base_preprocessing': pre_info, 'wyckoff_preprocessing': wy_info,
                    'target_hash': hashlib.sha256(target.tobytes()).hexdigest(), 'parity': parity,
                    'output_hash': frame_hash(persisted), 'n_train': len(train), 'n_eval': len(valid)})
                print(f'completed {fold.name}/{seed}: {times}', flush=True)


if __name__ == '__main__':
    main()
