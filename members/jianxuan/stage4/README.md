# Stage 4: model diversity and blending (started 2026-11-15)

Same rules as [`../stage1/README.md`](../stage1/README.md): one change, the fixed Keep/Drop rule in `stage1/common.py`, holdout never read.

## 4-1. Equal-weight rank blend of the two frozen forests: **Drop**

[`s4_1_rank_blend.py`](s4_1_rank_blend.py) → `results/jianxuan_stage4_1_v1/` (seconds; no training).

- **Hypothesis:** the two forests disagree on part of their picks and are strong in different years, so averaging their within-day ranks removes part of each model's noise.
- **Change:** per fold, seed and date, average the two models' ranks over the 50 target stocks (weights 0.5/0.5, not tuned), then `top_half`.
- **Input:** the saved E4 validation scores. The script first checks that they reproduce both recorded CV tables exactly.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | member |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| Rank blend (0.5/0.5) | +0.000359 | +0.001176 | +0.000896 | +0.000810 | 0.000339 | 0.500 | **Drop** |

- **Paired vs α:** −0.000001, 9/15 wins, worst year −0.000124 (2024). **Paired vs regressor:** +0.000025, 7/15 wins.
- **Diagnostics (validation rows, all seeds):**
  - Pick agreement between the two forests: 81.6%. (The 76.9% in `final/README.md` is on the Phase 1 dates.)
  - Correlation of their daily scores: 0.87.
  - Std of the daily score: regressor 0.00429, α 0.00429, blend 0.00437. Share of positive days: 57.6% / 57.8% / 57.8%.

**Reading:** the blend lands between its two members in every year and is no less volatile day to day. The two forests make the same bets (the low-volatility tilt), so there is little independent noise to average out. Real diversification needs a different model family or different information, not a second forest.

## 4-2. Ridge regression on the α inputs and target: **Drop** as a standalone model

[`s4_2_ridge.py`](s4_2_ridge.py) → `results/jianxuan_stage4_2_v1/` (about 1 min).

- **Hypothesis:** a linear model reads the same inputs differently from trees, so its errors differ and it may diversify a blend.
- **Change:** `Ridge(alpha=1.0)` (not tuned) replaces the forest. Inputs, preprocessing, target and `top_half` are those of `alpha__top_half`. Ridge is deterministic, so all five seeds are identical.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| Ridge on the α inputs/target | +0.000339 | +0.000723 | +0.000764 | +0.000609 | 0.000192 | 0.500 | **Drop** |

All-0 / All-1 as in 4-1.

- **Paired vs α forest:** −0.000203, 6/15 wins, worst year −0.000577 (2024).
- **Diversity versus the α forest:** pick agreement 73.1%; within-day rank correlation of scores 0.60; correlation of daily scores 0.83 (forest vs forest: 0.87).
- **Daily score std:** Ridge 0.00387, α forest 0.00429. Positive days: 57.2% vs 57.8%.
- **Largest standardized coefficients (stable sign in all folds):** negative for `sma_distance`, `atr_normalized`, `intraday_return_1d`, `momentum_5d`; positive for `dist_20d_low`, `rsi_normalized`. `relative_volume_20d` and `relative_amount_20d` get large opposite coefficients (ρ = 0.99, Stage 2-2), a collinearity artifact.

**Reading:** Ridge is a real but weaker model (0.000609, about the level of the no-ML low-ATR rule, 0.000627), and steadier across years. Its picks differ more from the forest's than a second forest's do, but its daily scores are still 0.83 correlated: it also earns mainly from the low-volatility and short-term-reversal tilt. Whether it helps in a blend is a separate experiment (4-3).

## 4-3. Equal-weight rank blend of the α forest and Ridge: **Drop**

[`s4_3_ridge_forest_blend.py`](s4_3_ridge_forest_blend.py) → `results/jianxuan_stage4_3_v1/` (seconds; no training).

- **Hypothesis:** Ridge is weaker alone, but its picks differ from the forest's, so the rank average may beat the forest.
- **Change:** average the within-day ranks of the α forest score and the 4-2 Ridge score (0.5/0.5, not tuned), then `top_half`.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| Ridge (4-2) | +0.000339 | +0.000723 | +0.000764 | +0.000609 | 0.000192 | 0.500 | member |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| Rank blend α forest + Ridge | +0.000367 | +0.000987 | +0.000918 | +0.000757 | 0.000277 | 0.500 | **Drop** |

All-0 / All-1 as in 4-1.

- **Paired vs α forest:** −0.000054, 9/15 wins, worst year −0.000314 (2024).
- **Daily score std:** α 0.00429, Ridge 0.00387, blend 0.00424. Worst day: −0.0180 / −0.0154 / −0.0160. Positive days: 57.8% / 57.2% / 57.3%.

**Reading:** the blend is better than the forest in 2023 and 2025 (+0.00005, +0.00010) but gives up a third of the forest's 2024 edge, so the mean falls. Day-to-day risk barely changes. Ridge does not add enough independent signal to pay for being weaker.

## Stage 4 conclusion

No blend is adopted. The three models tried (two forests, Ridge) earn from the same tilts, with daily-score correlations of 0.83–0.87. Blending only helps when members are both comparably strong and differently wrong; neither holds here. A different model family with different information (for example the teammates' XGBoost or LSTM outputs) is the remaining route, and that is a team-level experiment.

## 4-4. Small MLP and its rank blend with the α forest: **Drop** by the rule, but the first member that diversifies

[`s4_4_mlp_blend.py`](s4_4_mlp_blend.py) → `results/jianxuan_stage4_4_v1/` (about 20 min).

- **Hypothesis (course-slide tip "start with linear / MLP"):** a neural network's errors differ from the forest's more than Ridge's did, so an equal-weight rank blend beats the forest alone.
- **Change:** scikit-learn `MLPRegressor`, hidden layers (64, 32), ReLU, Adam (lr 1e−3), L2 1e−3, batch 512, exactly 20 epochs, no early stopping; α inputs, preprocessing and target; 5 seeds. Settings fixed before running. Pre-registered candidate: rank blend α forest + MLP, 0.5/0.5.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| MLP on the α inputs/target | +0.000478 | +0.000717 | +0.000458 | +0.000551 | 0.000118 | 0.500 | member |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| Rank blend α forest + MLP | +0.000465 | +0.001171 | +0.000843 | +0.000826 | 0.000288 | 0.500 | **Drop** |

All-0 / All-1 as in 4-1.

- **Paired vs α forest:** +0.000015, 9/15 wins, worst year −0.000130 (2024). It fails two of the three conditions (10 wins; no year down more than 0.00005).
- **Diversity:** pick agreement MLP vs forest 64.6%; correlation of daily scores **0.56** (Ridge 0.83, second forest 0.87).

| | α forest | MLP | Blend |
|---|---:|---:|---:|
| Std of daily score | 0.00429 | 0.00306 | 0.00375 |
| Share of positive days | 57.8% | 57.9% | 59.7% |
| Worst day | −0.0180 | −0.0134 | −0.0165 |
| Mean / daily std | 0.189 | 0.180 | 0.220 |

**Reading:**
- The MLP alone is weaker (0.000551) but much steadier across years, and it is genuinely different from the forest.
- The blend keeps the forest's mean (+0.000015, within noise) with 12% less day-to-day volatility and a lower spread between years. It trades part of the forest's 2024 edge for a better 2023.
- By the rule fixed in advance this is a Drop: the competition ranks by total score, and the mean did not improve reliably. The rule is not relaxed after seeing the result.
- What it does show: model families differ enough for blending to reduce risk. That supports testing a blend with the teammates' XGBoost / LSTM / other models at team level.

## 4-5. Cross-family rank blend with 鄭振慈's XGBoost and LSTM: **Drop** by the rule (steadier, not higher)

[`s4_5_cross_family_blend.py`](s4_5_cross_family_blend.py) → `results/jianxuan_stage4_5_v1/` (seconds; no training).

- **Hypothesis:** an equal-weight rank blend of the α forest, XGBoost and the LSTM beats the α forest alone.
- **Inputs:** the α forest's saved validation scores (5 seeds), and `p_up` (XGBoost E1 out-of-sample probability) and `p_lstm` (E12) from `members/zhenci/e12/outputs/validation_predictions.csv` (seed 42, same 36,189 validation keys). The teammate's own scores are reproduced exactly (0.000581 / 0.000640 / 0.000655).
- **Pre-registered candidate:** the three-way blend, weights 1/3 each, `top_half`. Other rows are diagnostics.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| XGBoost E1, own rule `p > 0.5` | +0.000634 | +0.000211 | +0.000900 | +0.000581 | 0.000284 | 0.370 | reference |
| XGBoost E3 regime rule | +0.000611 | +0.000391 | +0.000919 | +0.000640 | 0.000216 | 0.387 | reference |
| LSTM E12, own rule `p > 0.5` | +0.000211 | +0.000704 | +0.001050 | +0.000655 | 0.000344 | 0.167 | reference |
| XGBoost `p_up` with `top_half` | +0.000310 | +0.000322 | +0.000465 | +0.000366 | 0.000071 | 0.500 | diagnostic |
| LSTM `p_lstm` with `top_half` | +0.000535 | +0.000569 | +0.000515 | +0.000540 | 0.000023 | 0.500 | diagnostic |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| Blend forest + XGBoost | +0.000586 | +0.000900 | +0.000844 | +0.000777 | 0.000137 | 0.500 | diagnostic |
| Blend forest + LSTM | +0.000555 | +0.001024 | +0.000910 | +0.000830 | 0.000200 | 0.500 | diagnostic |
| **Blend forest + XGBoost + LSTM** | +0.000550 | +0.000900 | +0.000948 | +0.000799 | 0.000178 | 0.500 | **Drop** |

- **Three-way blend vs α forest:** −0.000012, 10/15 wins, but 2024 is 0.000400 lower. It fails "higher mean" and "no year down more than 0.00005".
- **Risk (validation rows, daily score):**

| | α forest | XGBoost | LSTM | Three-way blend |
|---|---:|---:|---:|---:|
| Correlation with the α forest | 1.00 | 0.46 | 0.59 | 0.86 |
| Std | 0.00429 | 0.00278 | 0.00323 | 0.00362 |
| Share of positive days | 57.8% | 55.5% | 57.2% | 59.1% |
| Worst day | −0.0180 | −0.0102 | −0.0095 | −0.0152 |

**Reading:**
- The α forest has the highest mean CV of all the team's models seen so far.
- The teammate's models are genuinely different (daily-score correlation 0.46 and 0.59). Their own rules predict "up" for only 17–39% of stocks, so part of their score is the All-0 drift; under `top_half` they score 0.00037 and 0.00054.
- The blend is better in 2023 (+0.00023) and 2025 (+0.00013) and gives up 0.00040 of the forest's exceptional 2024. Year-to-year spread halves and daily volatility falls 15%, at an unchanged mean (within noise).
- Same pattern as 4-4: blending across families buys stability, not a higher expected score. Whether the team prefers that trade for Phase 2 is a team decision; by this workspace's rule it is not adopted.
- Caveat: the teammate side has one seed, so the 15 paired scores are less independent than usual.
