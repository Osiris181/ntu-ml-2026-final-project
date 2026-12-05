# E3: ensembles, new candlestick/VSA and choppiness features, target clipping, tempered weights, and beta–alpha decomposition

E1 and E2 code is untouched. E3 imports E2's preprocessor and row join, and keeps the same protocol:
- Three expanding folds and five seeds (42, 64, 128, 256, 512).
- Training on 100 stocks, evaluation on the 50 `Top50@Y` stocks with the shared official scorer.

Every fitted quantity comes from the fold's **training rows only**: medians, scales, clip bounds, thresholds, ensemble scales and daily market means. The Jan–May 2026 holdout and Phase 1 feedback are never read.

| File | Use |
|---|---|
| [`features_e3.py`](features_e3.py) | Candlestick/VSA features, choppiness/volume dry-up features, daily market features for the beta model |
| [`train_e3.py`](train_e3.py) | Runs the six families below; writes `results/jianxuan_rf_e3_v1/` |
| [`../../../tests/test_jianxuan_e3.py`](../../../tests/test_jianxuan_e3.py) | Future-mutation leakage tests, formula checks, strict-prior global timing, beta–alpha isolation, weight normalization |

```text
uv run python -m unittest tests.test_jianxuan_e3 -v
uv run python -m members.jianxuan.e3.train_e3          # about 50 min on 8 cores
uv run python -m members.jianxuan.e3.train_e3 --families beta_alpha --output-dir results/<new_dir>
```

## Features

All stock features for date `t` use that stock's session `t−1` or earlier: each raw series is shifted one session within stock before any rolling window. `EPS = 1e-8`, `Range = high − low + EPS`. VolRatio is F0 `relative_volume_20d`, which has exactly the requested definition `volume[t−1] / mean(volume[t−20..t−1])`.

**Candlestick/VSA (`VSA_KLINE_FEATURES`, 11 fields):**
- `body_ratio`, `signed_body_ratio`, `upper_shadow_ratio`, `lower_shadow_ratio`
- `churn_body = VolRatio × (1 − body_ratio)`
- `vsa_absorption = VolRatio / ((H−L)/(O+EPS) + 0.005)`
- `vol_lower_pinbar = VolRatio × lower_shadow_ratio`
- `intraday_return_mag = |C−O| / (O+EPS)`
- `vol_marubozu_thrust = VolRatio × signed_body_ratio × intraday_return_mag`
- `dist_20d_high`, `dist_20d_low`: distance from the max high / min low of sessions `t−20..t−1`

The requested `avg_trade_size_ratio` is **not** added. It is identical to F0 `trade_size_ratio_20d`, which every model already uses.

Unlike E2, a zero high–low range gives ratio 0 (via `EPS`), not a missing value.

**Choppiness / volume dry-up (`CHOPPY_FEATURES`, 5 fields).** These are corrected versions of a suggested snippet. The original snippet had three problems:
- It used same-day data with no shift, which is leakage.
- `is_down.rolling(3)` ran across stock boundaries.
- Its "choppiness" counted non-zero price changes, which is almost always 5, instead of direction reversals.

The corrected fields are:
- `choppiness_5d`: number of direction reversals among the last five close-to-close changes (0–4)
- `vol_dry_up_ratio = mean(volume[t−5..t−1]) / mean(volume[t−20..t−1])`
- `vol_shrinking_3d`: 1 if volume fell in each of the last three sessions
- `bottom_dry_up_signal`: (two of the last three changes down) and `vol_shrinking_3d`, times `max(0, 1 − vol_dry_up_ratio)`
- `choppy_rally_warning`: (two of the last three changes up) and `vol_shrinking_3d`

**Daily market features (beta model, one row per date):**
- The four F0 globals (strict prior).
- `^KS11` return and `TX_OI` change, also strictly prior with the five-day maximum age. Same-date rows are never used because `^KS11` closes after 09:00; `TX_OI`'s meaning is undocumented.
- Cross-sectional means over all 100 stocks of the lagged `intraday_return_1d`, `daily_return_1d`, `relative_volume_20d` and `lower_shadow_ratio`.

## Families and configurations

| Family | Configs | What changes vs the E2 `regressor` (RF regressor, F0 + `stock_id`, target clipped at training 1st/99th pct, predict `r̂ > 0`) |
|---|---|---|
| `ensemble` | `regressor__r_gt_0`, `abs_return_weight__t050` | Reruns of the two best E2 arms |
| | `ensemble_z_blend` | `r̂/sd_r + (p̂−0.5)/sd_p > 0`. `sd_r` and `sd_p` are standard deviations of **out-of-bag predictions on training rows**. |
| | `ensemble_daily_rank_diag` | Mean within-day percentile rank of `r̂` and `p̂` > 0.5. Diagnostic: it forces about 50% up every day. |
| `regressor_vsa_kline` | one | Adds the 11 candlestick/VSA features |
| `regressor_choppy` | one | Adds the 5 choppiness/dry-up features |
| `regressor_winsorized` | `clip_p05_p95`, `clip_004` | Target clipped at training 5th/95th pct, or at ±0.04 (E2 used 1st/99th ≈ ±0.06). Scored on unclipped returns. |
| `clf_soft_weight` | `sqrt`, `clipped`, `sqrt_dayvol`, each with `t050` / `t_wbase` | Classifier `sample_weight` set to `sqrt(|r|)`, `clip(|r|, 0.001, 0.035)`, or `sqrt(|r|) × mean_i |r_i,t|` (training day); weights are normalized to mean 1. `t_wbase` is the **weighted** training share of y=1, about 0.46–0.48. |
| `beta_alpha` | `alpha_only__w0.0`, `beta_{ridge,rf}_alpha__w{0.3,0.5,0.7,1.0}` | Two-stage model; see below |

No regressor uses `|r|` sample weights.

**Beta–alpha model:**
- **Stage 1 (beta):** one row per training date, with target `r̄_t` = mean intraday return over the training stocks on that date. Inputs are the daily market features above, median-imputed and standardized on training dates. Models are `Ridge(alpha=10)` and `RandomForestRegressor(300, min_samples_leaf=20)`.
- **Stage 2 (alpha):** an RF regressor (E1 settings) with target `clip(r − r̄_t, ±0.04)`.
  - Inputs: F0 **without** the four global features and `day_of_week`, plus `stock_id`, the 11 candlestick/VSA features, and four cross-sectional relative features (`excess_return_1d` and same-date ranks of three fields).
- **Combination:** predict `w·β̂_t + (1−w)·α̂ > 0`. The requested `β̂ + α̂` has the same sign as `w = 0.5`. The weight `w` was **not** chosen by an inner walk-forward; the table reports the sensitivity across all values.

The validation frame passed to the model carries no prices or labels. The unit test confirms that changing validation-day prices leaves every output unchanged.

## Results (`results/jianxuan_rf_e3_v1`, scikit-learn 1.9.1)

The `regressor__r_gt_0` (0.000583) and `abs_return_weight__t050` (0.000561) reruns reproduce E2 exactly.
- CV is the mean over five seeds of the equal-weight three-year score.
- "Wins" counts the 15 seed×fold pairs that beat the rerun regressor.
- Reference points: E1 = 0.000329, E2 `regressor` = 0.000583, always 0 = 0.000247.

| Config | CV | Δ vs E2 reg. | Wins /15 | 2023 | 2024 | 2025 | pred_pos_rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `beta_ridge_alpha__w0.3` | **0.000836** | +0.000253 | 7 | 0.000370 | 0.001421 | 0.000715 | 57% |
| `beta_rf_alpha__w0.3` | 0.000810 | +0.000227 | 13 | 0.000592 | 0.001024 | 0.000814 | 54% |
| `ensemble_daily_rank_diag` | 0.000784 | +0.000201 | 12 | 0.000434 | 0.001009 | 0.000908 | 51% |
| `alpha_only__w0.0` | 0.000781 | +0.000198 | 10 | 0.000540 | 0.001221 | 0.000581 | 60% |
| `beta_ridge_alpha__w0.5` (= β̂+α̂) | 0.000713 | +0.000130 | 5 | 0.000208 | 0.001342 | 0.000589 | 53% |
| `clf_clipped_weight__t_wbase` | 0.000674 | +0.000091 | 13 | 0.000471 | 0.000741 | 0.000810 | 65% |
| `clf_sqrt_weight__t_wbase` | 0.000668 | +0.000085 | 12 | 0.000472 | 0.000739 | 0.000794 | 62% |
| `beta_rf_alpha__w0.5` (= β̂+α̂) | 0.000668 | +0.000085 | 11 | 0.000503 | 0.000703 | 0.000798 | 45% |
| `clf_sqrt_dayvol_weight__t_wbase` | 0.000655 | +0.000072 | 12 | 0.000472 | 0.000741 | 0.000751 | 67% |
| `regressor_vsa_kline__r_gt_0` | 0.000620 | +0.000037 | 11 | 0.000399 | 0.000644 | 0.000816 | 47% |
| `clf_sqrt_weight__t050` | 0.000592 | +0.000009 | 9 | 0.000431 | 0.000519 | 0.000827 | 45% |
| `ensemble_z_blend` | 0.000592 | +0.000009 | 8 | 0.000435 | 0.000617 | 0.000723 | 49% |
| `regressor_clip_p05_p95__r_gt_0` | 0.000584 | +0.000001 | 8 | 0.000446 | 0.000493 | 0.000813 | 43% |
| `regressor__r_gt_0` (E2 rerun) | 0.000583 | 0 | — | 0.000436 | 0.000566 | 0.000747 | 46% |
| `regressor_clip_004__r_gt_0` | 0.000572 | −0.000011 | 8 | 0.000420 | 0.000509 | 0.000787 | 45% |
| `abs_return_weight__t050` (E2 rerun) | 0.000561 | −0.000022 | 6 | 0.000357 | 0.000597 | 0.000728 | 51% |
| `regressor_choppy__r_gt_0` | 0.000559 | −0.000024 | 6 | 0.000364 | 0.000556 | 0.000759 | 46% |
| `clf_clipped_weight__t050` | 0.000558 | −0.000025 | 6 | 0.000412 | 0.000436 | 0.000828 | 43% |
| `beta_ridge_alpha__w0.7` | 0.000515 | −0.000068 | 5 | −0.000084 | 0.001178 | 0.000451 | 49% |
| `clf_sqrt_dayvol_weight__t050` | 0.000467 | −0.000116 | 4 | 0.000271 | 0.000313 | 0.000817 | 36% |
| `beta_rf_alpha__w0.7` | 0.000465 | −0.000118 | 5 | 0.000512 | 0.000348 | 0.000535 | 40% |
| `beta_rf_alpha__w1.0` (beta only) | 0.000259 | −0.000324 | 5 | 0.000547 | 0.000205 | 0.000025 | 39% |
| `beta_ridge_alpha__w1.0` (beta only) | 0.000229 | −0.000354 | 5 | −0.000397 | 0.000766 | 0.000320 | 47% |

`beta_ridge_alpha__w1.0` is deterministic, so its seed standard deviation is 0. Mean time per seed×fold: ensemble 56 s (two models with out-of-bag predictions), clf_soft_weight 45 s (three models), winsorized 31 s (two models), vsa_kline 22 s, choppy 18 s, beta_alpha 19 s. The full run takes about 48 min.

### Post-hoc diagnostic (no new models; run after seeing the table above)

Each saved model score was ranked within each validation day, and the top half was set to 1:

| Score ranked within day | CV | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|
| E2 regressor `r̂` | 0.000786 | 0.000442 | 0.000992 | 0.000924 |
| `|r|`-weighted classifier `p̂` | 0.000731 | 0.000342 | 0.001031 | 0.000821 |
| `alpha_hat` | 0.000810 | 0.000320 | 0.001299 | 0.000811 |

Paired comparisons:
- Adding beta at `w = 0.3` to alpha only: ridge +0.000055 (10/15 wins, 2023 −0.000169); RF +0.000029 (8/15).
- `alpha_only` vs the daily-rank ensemble: −0.000003 (10/15).
- Soft-weight classifier `sqrt__t_wbase` vs `abs_return_weight__t050`: +0.000107 (**14/15**, positive in all three years).
- `regressor_vsa_kline` vs `regressor`: +0.000037 (11/15).

## Reading

1. **The gain comes from ordering stocks within a day, not from predicting the market's direction.**
   - Beta-only models score 0.00023–0.00026, no better than always predicting 0 (0.000247).
   - Ranking the *unchanged* E2 regressor's `r̂` within each day raises it from 0.000583 to 0.000786, with no new features and no retraining. It does not hurt in any year (2023 +0.000006, 2024 +0.000426, 2025 +0.000177).
   - The alpha model, which removes the market component by construction, reaches the same level (0.000781). It still predicts up on 60% of rows: the median daily up share is 62%, and the middle 90% of days range from 38% to 74%.
2. **Beta-alpha blending adds little beyond alpha.** `w = 0.3` is nominally best, but its edge over alpha-only is 0.00003–0.00006 and changes sign across years. Larger `w` monotonically hurts. The requested `β̂ + α̂` (= `w = 0.5`) is *worse* than alpha alone.
3. **Tempered weights fix the classifier's threshold problem.** With the weighted-base threshold, `sqrt(|r|)` and clipped weights beat `|r|` weighting in 12–14 of 15 pairs. They are still below the ranking-based configurations.
4. **Feature additions and target clipping are within noise.**
   - Candlestick/VSA: +0.000037, which matches the E2 K-line result (+0.000026) in size.
   - Choppiness/dry-up: −0.000024.
   - Tighter target clipping: −0.000011 to +0.000001.

**Caveats:**
- This is 23 configurations plus three post-hoc rankings on the same three reused years.
- The rank-within-day rule was identified *after* seeing these results. It is a hypothesis to freeze before the holdout, not a validated selection.
- The large 2024 gains (≈ +0.0004–0.0009) dominate several averages.
- The beta model needs all 100 stocks' lagged features on each prediction day, because of the cross-sectional means. Rank-within-day rules need all 50 target stocks scored together, which matches Phase 2's daily 50-stock file.

## Not done

- No inner walk-forward selection of `w`; only the sensitivity table.
- No volatility weighting of the beta model, and no same-row US overnight inputs for beta.
- No pre-registered rank-within-day arm with its own run. It currently exists only as `ensemble_daily_rank_diag` and the post-hoc table.
- No final configuration freeze, 2020–2025 refit, Jan–May 2026 holdout run, Phase 1 file, or Phase 2 daily inference.
