# Q1 proposal — Alpha158 stock-level return and volume features

**Test CORD20 and WVMA20 as a separate stock-selection block after B1.** Qlib's formulas can be calculated from the organizer's adjusted close and traded share count. The review checked the pinned Alpha158 loader and numerical operators. The future close-to-close label, broker workflow and data system are outside this experiment. [Pinned source and license](QUANT_SKILLS_REVIEW.md) · [Alpha158 loader](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/data/loader.py) · [Numerical operators](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/data/ops.py) · [Default target](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/data/handler.py).

## Exact source and proposed implementation

Let (s) be the last completed session for the stock strictly before the prediction date, (C_j) the adjusted close and (V_j) share volume. Compute each expression through (s) and lag the result once when attaching it to the prediction key. Use the last 20 **consecutive observed stock sessions** of the transformed inputs. CORD20 and WVMA20 require 21 bars. Preserve missing values and reject invalid denominators.

| Alpha158 feature | Formula | Proposed use |
|---|---|---|
| CORD20 | Pearson correlation over 20 sessions between `C_j/C_(j−1)` and `log(1+V_j/V_(j−1))` | Keep. Captures whether price changes and shifts in share activity move together. Existing E18 `return_volume_corr_20` relates the return to volume level. |
| WVMA20 | Let `z_j = abs(C_j/C_(j−1)−1) × V_j`. Compute `sample_std20(z)/(mean20(z)+1e−12)`. | Keep. Measures the relative variability of absolute price moves scaled by shares traded. |
| RSV20 | `(C_s − min20(L))/(max20(H) − min20(L) + 1e−12)` | Reserve. Reproducible from adjusted OHLC but strongly overlaps F0 RSI and SMA distance. |
| IMAX20 / IMIN20 / IMXD20 | Positions of first maximum high or minimum low in oldest-to-newest order, indexed from 1 and divided by 20. IMXD is the difference of the positions divided by 20. | Reserve. Provides timing of extrema beyond range width. Avoid collecting extra variants in the first run. |

Use positive finite prices and volumes, and require full windows. Keep CORD missing when either rolling sample standard deviation is within (2×10^{-5}) of zero, matching the pinned Qlib correlation guard. Keep WVMA missing for a zero mean and RSV missing for a zero high-low span. The audit used positive-denominator division for those two features. Qlib's epsilon and generic rolling operations can emit values during warm-up or at degenerate denominators. These project adaptations make warm-up and unavailable inputs explicit. An implementation can keep the source epsilon on valid denominators and should record that convention. [Alpha158 definitions](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/data/loader.py) · [Rolling and correlation semantics](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/data/ops.py).

Several other families add little for a first test. KMID reproduces the lagged F0 intraday return. Alpha158's ROC5 is `C_(s−5)/C_s`, algebraically the reciprocal of one plus the F0 five-session return. VMA20 is likewise essentially the reciprocal of F0 relative volume on positive observations. Candle wicks, range location, long-range bands and trend fit have overlap with E18. SUMP and related gain/loss shares are close to the RSI concept, and SUMN/SUMD carry almost the same information within a window. VWAP ratios require like-for-like adjusted VWAP. The organizer has traded value and shares, which can yield an unadjusted average trade price, but the reviewed files do not supply a matching adjustment series for that derived price. Exclude VWAP. Qlib's time-series RANK compares a stock to itself across sessions. It is distinct from E15 cross-sectional ranking. [E18 feature implementation](../xgboost/e18/features_e18.py) · [F0 definitions](../../../shared/features.py).

## Feature-only audit

The review used the original 100-stock 2020–25 panel and same-key F0 rows. Adjusted OHLC was internally ordered and no traded-share inputs were zero or missing in this slice. The December 2 bundle supplies the same adjusted-close and volume headers. No Phase 2 outcomes or model scores entered the choices.

| Field | Valid in 2020 / 24,495 rows | Valid in 2021–25 / 121,352 rows | Largest absolute stock-level Spearman with inspected F0 stock fields |
|---|---:|---:|---|
| CORD20 | 22,395 | 121,352 | 0.585, SMA distance |
| WVMA20 | 22,395 | 121,352 | 0.083, SMA distance |
| RSV20 | 22,495 | 121,352 | 0.901, RSI |

CORD20 and WVMA20 correlated at 0.138 with each other. CORD20 correlated at 0.819 with the E18-style 20-session correlation between close-to-close returns and volume levels. This documents overlap if the two feature sets are later combined. Their association with future returns is untested. N4's features are date-level TAIEX signals, and C1 has per-stock deviations of F0 relative volume and returns. Neither supplies these rolling stock-level interactions. To reproduce the audit, sort original bars by stock and date, compute full-window statistics from the formulas above, shift the values one stock session and join same-key F0. Report finite counts by year and stock-row Spearman correlations. Use the same history rules for training and inference. [N4 implementation](../external_information/market_news/regime.py) · [C1 implementation](../cross_sectional/c1/c1_model.py).

## Bounded follow-up

Start with one F0-plus-CORD20/WVMA20 arm paired to the existing W4-1-B October windows. Retain the same chronological training cutoffs, 100-stock fit and 50-stock evaluation keys, Ridge settings, two-year weights, train-only preprocessing, B rule and official intraday score. Use E18 or RSV results only for overlap interpretation. Test source-date ordering, split-adjustment consistency and invariance to target-day and future bar changes. Preserve daily forecasts for paired date-block comparisons. Evaluate stock-selection score contribution and daily cross-sectional Spearman against realized intraday returns alongside the official score. Changes in market-direction contribution are secondary. Keep the tested windows fixed and keep B1 features separate.

Both features require only local rolling operations in the existing CPU environment. Their history can be populated from original and updated data using the corrected W3 importer. This adds no new daily source or Qlib runtime. The organizer's publication and adjustment vintage limitations still apply. Q1 remains a proposal. [B1 proposal](B1_FEATURE_PROPOSAL.md).
