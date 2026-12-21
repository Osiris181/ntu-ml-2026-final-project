# Stage 2: feature pruning (started 2026-11-15)

Same rules as [`../stage1/README.md`](../stage1/README.md): one change, the fixed Keep/Drop rule in `stage1/common.py`, holdout never read.

## 2-1. Permutation-importance pruning: **Drop** (both configurations)

[`s2_1_permutation_prune.py`](s2_1_permutation_prune.py) → `results/jianxuan_stage2_1_v1/` (about 20 min).

- **Hypothesis:** some fields add only noise; removing them improves the ranking.
- **Procedure (inside each fold's training rows only):**
  1. Fit on all training years but the last (seed 42); score the last training year with the official score and `top_half`.
  2. Shuffle one logical field at a time, 10 repeats. Importance = base score − mean shuffled score.
  3. Drop every field with importance ≤ 0, refit on the full training rows, 5 seeds.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + pruning | +0.000503 | +0.000992 | +0.000629 | +0.000708 | 0.000207 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + pruning | +0.000320 | +0.001136 | +0.000632 | +0.000696 | 0.000336 | 0.500 | **Drop** |

- **Paired vs previous best:** regressor −0.000077, 4/15 wins; α −0.000116, 0/15 wins.
- **Fields dropped (fold 2023 / 2024 / 2025):** regressor 12 / 0 / 7 of 21; α 0 / 24 / 12 of 31.

**Reading:**
- The selection is unstable: the sign of most importances flips between inner years (for α, 2023 is positive for every field, while 2022 is negative for most).
- Only `atr_normalized` is clearly important in every year (regressor: 130 / 226 / 458 ×1e−6; α: 343 / 38 / 323). `nasdaq_return` is also stable for the regressor (180–190).
- One year of the official score is too noisy to rank the other fields, so "importance ≤ 0" removes useful fields (2025 fell 0.00029 for the regressor after dropping 7).
- The forest (`max_features="sqrt"`, leaf 100) already tolerates weak fields; pruning them by a noisy criterion only hurts.

Per-field importances are in `permutation_importance.csv`.

## 2-2. Collinearity pruning: **Drop** (both configurations; no difference)

[`s2_2_collinearity_prune.py`](s2_2_collinearity_prune.py) → `results/jianxuan_stage2_2_v1/` (about 12 min).

- **Hypothesis:** near-duplicate fields dilute the forest's random feature sampling.
- **Procedure (each fold's training rows, no returns used):** Spearman correlation between numeric fields; walking the fields in their fixed order, drop a field if |ρ| > 0.9 with a field already kept.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + collinearity pruning | +0.000443 | +0.001006 | +0.000910 | +0.000786 | 0.000246 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + collinearity pruning | +0.000303 | +0.001362 | +0.000779 | +0.000815 | 0.000433 | 0.500 | **Drop** |

All-0 / All-1 as in 2-1.

- **Paired vs previous best:** regressor +0.000001, 6/15 wins; α +0.000003, 8/15 wins. Both fail the 10-win rule.
- **Fields dropped (identical in all three folds):**

| Dropped | Kept | ρ |
|---|---|---:|
| `relative_amount_20d` | `relative_volume_20d` | 0.99 |
| `sma_distance` | `rsi_normalized` | 0.94 |
| `sp500_return` (regressor only; α has no globals) | `nasdaq_return` | 0.93 |
| `signed_body_ratio` (α) | `intraday_return_1d` | 0.95 |
| `vol_marubozu_thrust` (α) | `intraday_return_1d` | 0.99 |
| `rank_foreign_net_buy_ratio` (α) | `foreign_net_buy_ratio` | 0.92 |

**Reading:** the redundant fields are real and stable, but removing them changes nothing. The forest is insensitive to duplicates. The pruned sets (18 and 26 fields) are an equally good, simpler description, but by the rule the frozen models stay as they are.

## Stage 2 conclusion

No pruning or regularization change is adopted. Depth / leaf-size / `max_features` were already searched in E2 (flat except `sqrt`). The models are limited by signal, not by excess features.
