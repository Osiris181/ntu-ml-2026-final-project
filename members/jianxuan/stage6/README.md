# Stage 6: the same models and feature sets without the `top_half` rule (2026-11-16)

[`no_top_half.py`](no_top_half.py) → `results/jianxuan_stage6_v1/` (about 15 min). TSFM scores come from [`../stage4/s4_6_tsfm_scores.py`](../stage4/s4_6_tsfm_scores.py) → `results/jianxuan_stage4_6_v1/`.

**Why:** every Stage 1–5 comparison used `top_half`, which forces 25 ones a day and removes each model's view of market direction. Here each model decides alone: **1 if the predicted (excess) return > 0; classifiers `p > 0.5`.** This is a re-reading of finished experiments; nothing is selected from it.

New fits: Ridge and the MLP on exactly the `regressor__top_half` inputs and target (F0; plain return clipped at the training 1st/99th percentiles). Everything else is read from saved validation scores. All scores are official scores, mean of 5 seeds (deterministic models repeat).

## A. Model families

| Model | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | Same scores under `top_half` |
|---|---:|---:|---:|---:|---:|---:|---:|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | — |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | — |
| RF classifier E1 (F0, `p > 0.5`) | −0.000021 | +0.000198 | +0.000809 | +0.000329 | 0.000351 | — | — |
| RF regressor (F0, plain return) | +0.000436 | +0.000566 | +0.000747 | +0.000583 | 0.000128 | 0.460 | +0.000785 |
| Ridge (F0, plain return) | +0.000083 | +0.000809 | +0.000775 | +0.000556 | 0.000335 | 0.586 | +0.000462 |
| MLP (F0, plain return) | +0.000486 | +0.000667 | +0.000699 | +0.000617 | 0.000094 | 0.557 | +0.000428 |
| RF α (α inputs, excess return) | +0.000540 | +0.001221 | +0.000581 | **+0.000781** | 0.000312 | 0.595 | **+0.000812** |
| Ridge α | +0.000542 | +0.000617 | +0.000516 | +0.000558 | 0.000043 | 0.662 | +0.000609 |
| MLP α | +0.000572 | +0.000624 | +0.000451 | +0.000549 | 0.000073 | 0.559 | +0.000551 |
| XGBoost E1 classifier (鄭振慈, `p > 0.5`) | +0.000634 | +0.000211 | +0.000900 | +0.000581 | 0.000284 | 0.369 | +0.000366 |
| XGBoost E3 regime rule (鄭振慈) | +0.000611 | +0.000391 | +0.000919 | +0.000640 | 0.000216 | 0.386 | (binary) |
| LSTM E12 classifier (鄭振慈, `p > 0.5`) | +0.000211 | +0.000704 | +0.001050 | +0.000655 | 0.000344 | 0.167 | +0.000540 |
| TSFM Chronos-Bolt tiny, zero-shot | +0.000393 | +0.000498 | +0.000347 | +0.000413 | 0.000063 | 0.465 | +0.000486 |

**Reading:**
- On the same inputs and target, the three learners are close under their own rule: MLP 0.000617, RF 0.000583, Ridge 0.000556. The MLP is the steadiest across years.
- `top_half` helps the forests (+0.0002 for the regressor) but **hurts** the other F0 models (MLP −0.00019, Ridge −0.00009, XGBoost −0.00022, LSTM −0.00011). Earlier comparisons under `top_half` therefore understated them as standalone models. It does not change which configuration is best.
- The α forest is the best row under either rule (0.000781 / 0.000812). Its advantage comes from the target (excess over the day's mean) and inputs, not from the forest as such: Ridge and the MLP on the same task reach 0.00055–0.00056.
- The LSTM predicts "up" for only 17% of stocks, so much of its score is the All-0 drift (All-0 alone: 0.000247).
- The zero-shot TSFM, which sees only each stock's own past intraday returns, scores 0.000413: above All-0, below every trained model.

## B. Feature experiments under the natural rule (forests; paired against the same-rule baseline)

| Experiment | Config | 3-Yr Mean | vs baseline | Wins /15 | Under `top_half` (vs baseline) |
|---|---|---:|---:|---:|---:|
| Baseline | regressor | +0.000583 | — | — | +0.000785 |
| Baseline | α | +0.000781 | — | — | +0.000812 |
| 1-1 volatility-scaled target | regressor | +0.000579 | −0.000004 | 9 | −0.000001 |
| 2-1 permutation pruning | regressor | +0.000406 | −0.000177 | 0 | −0.000077 |
| 2-1 permutation pruning | α | +0.000664 | −0.000117 | 0 | −0.000116 |
| 2-2 collinearity pruning | regressor | +0.000621 | +0.000038 | 8 | +0.000001 |
| 2-2 collinearity pruning | α | +0.000742 | −0.000039 | 7 | +0.000003 |
| 3-1 institutional 5-day | regressor | +0.000589 | +0.000005 | 7 | −0.000023 |
| 3-1 institutional 5-day | α | +0.000764 | −0.000017 | 6 | +0.000012 |
| 3-2 risk profile | regressor | +0.000600 | +0.000017 | 9 | −0.000072 |
| 3-2 risk profile | α | +0.000733 | −0.000048 | 6 | −0.000003 |
| 3-3 dealer flows | regressor | +0.000577 | −0.000006 | 8 | −0.000036 |
| 3-3 dealer flows | α | +0.000692 | −0.000089 | 3 | −0.000030 |
| 3-4 TX_OI + KOSPI | regressor | +0.000593 | +0.000010 | 7 | −0.000027 |
| 3-4 TX_OI + KOSPI | α | +0.000674 | −0.000106 | 5 | +0.000015 |
| **5-D institutional t−1 (not protocol-compliant)** | regressor | **+0.000741** | **+0.000158** | **15** | −0.000007 |
| **5-D institutional t−1 (not protocol-compliant)** | α | **+0.000840** | **+0.000060** | **12** | +0.000059 |

**Reading:**
- The verdicts on the added features do not depend on the decision rule: none of the protocol-compliant feature sets reaches 10 wins under either rule.
- Institutional data at t−1 is the exception, and it is stronger here: the regressor gains 0.000158 with 15/15 wins. Under `top_half` that gain was hidden, which suggests fresher foreign-flow data helps mostly with the overall up/down lean of a day rather than with ordering stocks.
- Per-year numbers for every row are in `features_natural_rule.csv`.
