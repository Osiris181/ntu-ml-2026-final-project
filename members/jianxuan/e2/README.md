# E2: Random Forest, one change at a time

This folder leaves [E1](../e1/train_e1.py) untouched. Every arm reruns the E1 configuration with **exactly one** change, on the same three expanding folds, five seeds (42, 64, 128, 256, 512), 50-stock evaluation keys, and shared official scorer. The Jan–May 2026 holdout and Phase 1 feedback are never read.

| File | Use |
|---|---|
| [`features_e2.py`](features_e2.py) | Extra causal features and `E2Preprocessor` (shared F0 preprocessing + fold-fitted median/scale for extras + `stock_id` mode). |
| [`train_e2.py`](train_e2.py) | Runs the eight arms below and the trivial baselines; writes `results/jianxuan_rf_e2_v1/`. |
| [`tune_e2.py`](tune_e2.py) | Hyperparameter grid (27 configurations, 405 fits); writes `results/jianxuan_rf_e2_grid_v1/`. |
| [`../../../tests/test_jianxuan_e2.py`](../../../tests/test_jianxuan_e2.py) | Synthetic leakage and preprocessing checks. |

```text
uv run python -m unittest tests.test_jianxuan_e2 -v
uv run python -m members.jianxuan.e2.train_e2        # about 25 min on 8 cores
uv run python -m members.jianxuan.e2.tune_e2         # about 1 hour
```

## Arms and decision rules

| Arm | Single change versus E1 |
|---|---|
| `control` | None; it reproduces E1 exactly. |
| `balanced` | `class_weight="balanced_subsample"` |
| `abs_return_weight` | `sample_weight = |intraday return|`, normalized to mean 1 within the training fold |
| `regressor` | `RandomForestRegressor` on the intraday return, clipped at the training fold's 1st/99th percentiles; predict 1 if the predicted return is > 0 |
| `no_stock_id` | Remove the 100 `stock_id` one-hot columns |
| `code_prefix` | Replace them with a one-hot of the first two code digits. This is a rough grouping, **not an official sector**. |
| `derived_features` | Add 11 features computed from F0: excess return vs TAIEX, previous overnight gap, same-date percentile ranks of three fields, VIX change, foreign+trust sum, and 3/5-session means of the institutional ratios. |
| `us_overnight` | Add NASDAQ, S&P 500, VIX level and VIX change taken from the global row dated **on** the prediction date (see the timing check below). |

Each classifier is scored with two rules:
- `t050`: `p_up > 0.5`
- `t_base`: `p_up >` the training fold's share of `y=1`, which is about 0.446

Rule `t_base` uses training labels only. The regressor uses `r_hat > 0`.

## Global-data timing check (2026-11-12)

The shared F0 uses each global series' latest row dated **strictly before** `t`. Checks on the supplied `global_data.csv` show that its rows mix timings:

| Series in row dated `t` | Corr. with Taiwan overnight gap on `t` | Corr. with Taiwan close-to-close on `t` | Interpretation |
|---|---:|---:|---|
| ^GSPC / ^IXIC | +0.57 / +0.59 | +0.37 / +0.40 | US session that closed **before** Taiwan opened on `t` |
| ^VIX | −0.52 | −0.34 | Same as above |
| ^TWII | +0.73 | **+0.91** | Taiwan's **own close on `t`**: not usable on `t` |
| ^KS11 | +0.61 | +0.66 | Korea's close on `t`, which is after 09:00 Taipei |

For row `t−1`, every correlation is below 0.08 in absolute value. Spot check: the row dated 2025-07-03 has ^GSPC 6227.42, which is the US close on 2025-07-02. The row dated 2025-07-07 has 6279.35, the US close on 2025-07-03.

So for US series the shared F0 is **one session staler than necessary**, while for TAIEX the strict-prior rule is required. The global file only has rows on days when both markets traded. When row `t` is absent, `us_overnight` falls back to the latest earlier row (at most five days old). The team protocol is unchanged; this is a member E2 feature and should be discussed before any shared change.

## Results (`results/jianxuan_rf_e2_v1`, scikit-learn 1.9.1)

Each official score is the mean over five seeds. CV is the equal-weight mean of the three years. Δ is the change versus E1/`control__t050` (0.000329).

| Config | CV | Δ | 2023 | 2024 | 2025 | Predicted up |
|---|---:|---:|---:|---:|---:|---:|
| `regressor__r_gt_0` | **0.000583** | +0.000254 | 0.000436 | 0.000566 | 0.000747 | 46% |
| `abs_return_weight__t050` | 0.000561 | +0.000232 | 0.000357 | 0.000597 | 0.000728 | 51% |
| `derived_features__t_base` | 0.000516 | +0.000187 | 0.000387 | 0.000262 | 0.000899 | 54% |
| `control__t_base` | 0.000509 | +0.000180 | 0.000408 | 0.000275 | 0.000845 | 53% |
| `code_prefix__t_base` | 0.000509 | +0.000180 | 0.000397 | 0.000228 | 0.000901 | 54% |
| `balanced__t050` | 0.000495 | +0.000167 | 0.000397 | 0.000232 | 0.000857 | 51% |
| `no_stock_id__t_base` | 0.000480 | +0.000151 | 0.000425 | 0.000212 | 0.000801 | 54% |
| `us_overnight__t_base` | 0.000445 | +0.000116 | 0.000507 | 0.000216 | 0.000611 | 51% |
| `no_stock_id__t050` | 0.000402 | +0.000073 | −0.000027 | 0.000292 | 0.000939 | 12% |
| `code_prefix__t050` | 0.000374 | +0.000045 | −0.000011 | 0.000282 | 0.000850 | 10% |
| `derived_features__t050` | 0.000357 | +0.000028 | −0.000048 | 0.000243 | 0.000875 | 6% |
| `control__t050` (= E1) | 0.000329 | 0 | −0.000021 | 0.000198 | 0.000809 | 5% |
| `abs_return_weight__t_base` | 0.000282 | −0.000047 | 0.000186 | 0.000290 | 0.000370 | 87% |
| `us_overnight__t050` | 0.000251 | −0.000078 | 0.000026 | 0.000084 | 0.000641 | 5% |
| `balanced__t_base` | −0.000038 | −0.000367 | 0.000153 | −0.000200 | −0.000068 | 97% |

**Trivial baselines** (`trivial_baselines.csv`), as CV scores:
- All 0: 0.000247
- All 1: −0.000247
- Previous-day direction: −0.000034

For reference, the XGBoost E1 CV score from the team's recorded results is about 0.000581.

### Reading

1. **The bearish bias was the main problem.** Every fix that brings "predicted up" back to roughly 45–55% gains about +0.00017 to +0.00025. These fixes are the base-rate threshold, balanced class weights, return weighting, and the regressor.
2. **Applying two fixes at once overcorrects.** Balanced weights or return weights combined with `t_base` predict up 87–97% of the time and lose.
3. **Score-aligned training is best.** The return regressor and `|r|` weighting rank first and second, and both beat the control in 2023 and 2024. Both are slightly below the threshold-only fix in 2025.
4. **`stock_id` handling and the 11 derived features barely matter** once the threshold is fixed. Differences are 0.00003 or less, smaller than the year-to-year variation.
5. **Fresher US data did not help.** It lowered CV under both rules, mainly in 2025. One hypothesis is that the overnight US move is already priced into Taiwan's open, while the score uses the open-to-close move. This is not tested further here.

**Caveats:**
- These are exploratory comparisons of 15 configurations on the same three reused years. Differences below about 0.0001 should not be treated as real.
- Seed standard deviations (≤ 0.000045) measure only randomness of the forest, not uncertainty across market periods.

## Follow-up: candlestick (K-line) and VSA features on the regressor

Added to [`features_e2.py`](features_e2.py). All use only previous-session (`t-1`) adjusted OHLC and F0 `relative_volume_20d`. A zero high–low range makes the ratios missing, and they are then filled with the fold-fitted median.

**K-line features (`regressor_kline`):**
- Upper and lower shadow ratios
- `relative_volume_20d × lower shadow`
- Distance from the 20-session high and low

**VSA features** (volume-spread "effort vs. result"):
- `churn_body = relative_volume_20d × (1 − |close−open| / (high−low))`
- `vsa_absorption = relative_volume_20d / ((high−low)/open + 0.005)`

```text
uv run python -m members.jianxuan.e2.train_e2 --arms control regressor regressor_kline --output-dir results/jianxuan_rf_e2_kline_v1
uv run python -m members.jianxuan.e2.train_e2 --arms regressor_vsa regressor_kline_vsa --output-dir results/jianxuan_rf_e2_vsa_v1
```

| Config | CV | 2023 | 2024 | 2025 | Paired comparison | Seed/fold wins |
|---|---:|---:|---:|---:|---|---:|
| `regressor` | 0.000583 | 0.000436 | 0.000566 | 0.000747 | — | — |
| `regressor_vsa` | 0.000565 | 0.000369 | 0.000586 | 0.000741 | vs `regressor`: −0.000018 | 7/15 |
| `regressor_kline` | 0.000610 | 0.000437 | 0.000656 | 0.000735 | vs `regressor`: +0.000026 | 11/15 |
| `regressor_kline_vsa` | **0.000624** | 0.000426 | 0.000657 | 0.000790 | vs `regressor_kline`: +0.000014 | 9/15 |

**Reading:**
- The K-line features give a small, mostly 2024-driven gain.
- VSA features alone slightly *hurt*, especially in 2023. Added on top of K-line they help only in 2025.
- All differences are below the ~0.0001 noise level noted above, and the sign of the VSA effect depends on the companion feature set. The data therefore do **not** establish that either feature group helps.
- Treat `regressor_kline_vsa` as the nominal best E2 configuration, not as a demonstrated improvement over `regressor`.
- The VSA "absorption" interpretation is a motivating hypothesis. The data contain no information about who traded.

## Hyperparameter grid (`tune_e2.py`, `results/jianxuan_rf_e2_grid_v1`)

**Setup:**
- Model: F0 classifier with `stock_id` one-hot and 300 trees.
- Grid: 27 configurations (`max_depth` ∈ {4, 6, 8} × `min_samples_leaf` ∈ {50, 100, 200} × `max_features` ∈ {sqrt, 0.3, 0.5}).
- Fits: 405, about 2.5 h of fit time. Wall time was inflated because other runs shared the CPU.
- Each configuration is scored with both decision rules.

| Config (rule `t_base`) | CV | 2023 | 2024 | 2025 | Predicted up |
|---|---:|---:|---:|---:|---:|
| `d8_leaf50_sqrt` | **0.000575** | 0.000380 | 0.000502 | 0.000843 | 47% |
| `d6_leaf50_sqrt` | 0.000571 | 0.000380 | 0.000542 | 0.000792 | 45% |
| `d6_leaf100_sqrt` | 0.000560 | 0.000330 | 0.000546 | 0.000806 | 45% |
| E1 settings (depth None, leaf 100, sqrt) from `train_e2` | 0.000509 | 0.000408 | 0.000275 | 0.000845 | 53% |

Means over all fits with rule `t_base`:

| Setting | Values → mean score | Mean fit time |
|---|---|---|
| `max_features` | sqrt 0.000534, 0.3 0.000441, 0.5 0.000375 | 8 s / 25 s / 35 s |
| `max_depth` | 4 → 0.000426, 6 → 0.000440, 8 → 0.000485 | — |
| `min_samples_leaf` | 50 / 100 / 200 → 0.000456 / 0.000449 / 0.000445 | — |

**Reading:**
- **`max_features="sqrt"` is the one consistent effect.** It is best for every depth/leaf pair and is also 3–4× faster.
- **Leaf size barely matters.** Deeper trees help slightly.
- **The best grid point is not clearly better than the E1 settings.** It beats the E1 settings (both with `t_base`) by +0.000066 overall, but wins only 8 of 15 paired seed/fold comparisons. The gain comes entirely from 2024 (+0.000228); 2023 is −0.000028 and 2025 is about 0.
- **Under the 0.5 threshold every configuration still predicts up only 1–8% of the time.** The best is 0.000380. Shallower trees push probabilities even closer to the base rate.
- **Tuning matters much less than the decision rule.** No classifier configuration reaches `regressor` (0.000583) or `regressor_kline_vsa` (0.000624).
