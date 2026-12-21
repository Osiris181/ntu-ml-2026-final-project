"""Validation-only permutation diagnostics for the saved E12 fold models; no fitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from members.zhenci.e12.sequences import sequence_batch
from members.zhenci.e12.train_e12 import StockLSTM, _probabilities
from shared.data_loader import KEYS, validate_keys
from shared.features import load_f0_dataset
from shared.preprocessing import BaselinePreprocessor, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parents[4]
ARTIFACTS = ROOT / 'members/zhenci/e12/outputs'
OUTPUT = ROOT / 'results/jianxuan_stage10_pi'
INSTITUTIONAL = ('foreign_ownership', 'foreign_net_buy_ratio', 'trust_net_buy_ratio')
GLOBALS = ('vix_normalized', 'nasdaq_return', 'sp500_return', 'taiex_return')
PRICE_ACTIVITY = tuple(c for c in NUMERIC_FEATURES if c not in INSTITUTIONAL + GLOBALS)
GROUPS = {'institutional': INSTITUTIONAL, 'price_activity': PRICE_ACTIVITY}


def score(probability, returns):
    if not np.isfinite(probability).all() or not np.isfinite(returns).all():
        raise ValueError('Nonfinite probabilities or realized returns')
    return float(np.mean((2 * (probability > .5).astype(int) - 1) * returns))


def aligned_reference(reference, keys, fold):
    subset = reference.loc[reference['fold'] == fold, KEYS + ['p_lstm']]
    validate_keys(subset)
    joined = keys.merge(subset, on=KEYS, how='outer', validate='one_to_one', indicator=True)
    if not joined['_merge'].eq('both').all() or len(joined) != len(keys):
        raise ValueError(f'{fold}: saved E12 keys differ from Stage10 keys')
    return keys.merge(subset, on=KEYS, how='left', validate='one_to_one')['p_lstm'].to_numpy()


def global_permutation(f0, days, rng):
    blocks = [days[start:start + 5] for start in range(0, len(days), 5)]
    source_days = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    daily = f0.loc[f0['date'].isin(days), ['date', *GLOBALS]]
    if (daily.groupby('date')[list(GLOBALS)].nunique(dropna=False) > 1).any().any():
        raise ValueError('F0 global values must be common to all stocks on each day')
    daily = daily.drop_duplicates('date').set_index('date').reindex(days)
    if not set(days).issubset(set(f0['date'])):
        raise ValueError('Missing global source dates')
    remapped = daily.loc[source_days].copy()
    remapped.index = pd.DatetimeIndex(days)
    changed = f0.copy()
    selected = changed['date'].isin(days)
    changed.loc[selected, list(GLOBALS)] = remapped.reindex(changed.loc[selected, 'date']).to_numpy()
    return changed


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result_path, parity_path = OUTPUT / 'lstm.csv', OUTPUT / 'lstm_parity.csv'
    if result_path.exists():
        raise FileExistsError('LSTM diagnostic output already exists')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    f0 = load_f0_dataset(ROOT / 'data/processed/f0.csv')
    f0 = f0.loc[f0['date'].between('2020-01-01', '2025-12-31')].copy()
    validate_keys(f0)
    reference = pd.read_csv(ARTIFACTS / 'validation_predictions.csv',
                            dtype={'stock_id': str, 'fold': str}, parse_dates=['date'])
    if reference[['fold', *KEYS]].isna().any().any() or reference.duplicated(['fold', *KEYS]).any():
        raise ValueError('Missing or duplicate saved E12 keys')
    if set(reference['fold']) != {'2023', '2024', '2025'}:
        raise ValueError('Unexpected saved E12 folds')
    if len(INSTITUTIONAL) != 3 or len(PRICE_ACTIVITY) != 12:
        raise ValueError('Unexpected F0 grouping')
    ready, parity = [], []
    for fold in ('2023', '2024', '2025'):
        part = pd.read_csv(ROOT / f'results/jianxuan_stage10_cv/parts/{fold}_42.csv.gz',
                           dtype={'stock_id': str, 'fold': str}, parse_dates=['date'])
        validate_keys(part)
        if not part['fold'].eq(fold).all() or not part['seed'].eq(42).all():
            raise ValueError(f'{fold}: unexpected Stage10 fold or seed')
        part = part.sort_values(['date', 'stock_id']).reset_index(drop=True)
        if not part['date'].dt.year.eq(int(fold)).all() or not np.isfinite(part['r']).all():
            raise ValueError(f'{fold}: invalid validation dates or returns')
        keys = part[KEYS]
        state = json.loads((ARTIFACTS / f'preprocessor_{fold}.json').read_text())
        pre = BaselinePreprocessor.from_state(state['state'])
        batch, context_names = sequence_batch(f0.loc[f0['date'].dt.year <= int(fold)], keys, pre)
        if context_names != state['context_names'] or not batch['keys'].equals(keys):
            raise ValueError(f'{fold}: changed context or sequence keys')
        model = StockLSTM(len(context_names))
        model.load_state_dict(torch.load(ARTIFACTS / f'model_{fold}.pt', map_location='cpu', weights_only=True), strict=True)
        model.eval()
        probability = _probabilities(model, batch)
        saved = aligned_reference(reference, keys, fold)
        difference = float(np.max(np.abs(probability - saved)))
        close = bool(np.allclose(probability, saved, atol=2e-6, rtol=0))
        decisions = bool(np.array_equal(probability > .5, saved > .5))
        parity.append({'model': 'lstm_e12', 'fold': fold, 'n_eval': len(keys),
                       'max_abs_difference': difference, 'probability_parity': close,
                       'decision_parity': decisions})
        if not close or not decisions:
            pd.DataFrame(parity).to_csv(parity_path, index=False)
            raise ValueError(f'{fold}: E12 parity failed; permutation stopped')
        ready.append((fold, part, pre, batch, model, probability))
    pd.DataFrame(parity).to_csv(parity_path, index=False)
    rows = []
    for fold, part, pre, batch, model, probability in ready:
        returns = part['r'].to_numpy()
        original = score(probability, returns)
        days = pd.DatetimeIndex(part['date'].drop_duplicates().sort_values())
        positions = [np.flatnonzero(part['date'].eq(day).to_numpy()) for day in days]
        stock_rng, global_rng = np.random.default_rng(42), np.random.default_rng(42)
        history = f0.loc[f0['date'].dt.year <= int(fold)]
        for repeat in range(1, 11):
            permutation = np.arange(len(part))
            for selected in positions:
                permutation[selected] = stock_rng.permutation(selected)
            for group, fields in GROUPS.items():
                columns = [NUMERIC_FEATURES.index(field) for field in fields]
                sequences = batch['sequences'].copy()
                sequences[:, :, columns] = batch['sequences'][permutation][:, :, columns]
                perturbed = {**batch, 'sequences': sequences}
                permuted = score(_probabilities(model, perturbed), returns)
                rows.append(dict(model='lstm_e12', fold=fold, repeat=repeat, group=group,
                    original_score=original, permuted_score=permuted, importance=original - permuted))
            changed = global_permutation(history, days, global_rng)
            global_batch, context_names = sequence_batch(changed, part[KEYS], pre)
            if not np.array_equal(global_batch['context'], batch['context']):
                raise ValueError('Global permutation changed categorical context')
            permuted = score(_probabilities(model, global_batch), returns)
            rows.append(dict(model='lstm_e12', fold=fold, repeat=repeat, group='global',
                original_score=original, permuted_score=permuted, importance=original - permuted))
            print(f'LSTM {fold} repeat {repeat}/10 complete', flush=True)
    temporary = result_path.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(result_path)


if __name__ == '__main__':
    main()
