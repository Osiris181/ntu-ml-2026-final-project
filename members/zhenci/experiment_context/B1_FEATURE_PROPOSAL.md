# B1 proposal — Prior-session Taiwan stock breadth

**Test four date-level features as a single block.** The hypothesis is that participation, dispersion and changes in participation can improve the basket component of the official prediction score. Select the block from historical input coverage and redundancy. The C1 Phase 2 result motivates the question and played no role in feature or window selection. [Source review](QUANT_SKILLS_REVIEW.md).

## Feature definitions

Let (s) be the last genuine Taiwan exchange session strictly before prediction date (t). Use the fixed 50 IDs in `Top50@Y`. A stock contributes only if it has a genuine bar on (s) and finite inputs for the field. (C) and (O) are organizer-adjusted close and open, and (C_{prev}) is the prior completed close for that stock. Percentages are decimal fractions. Flat returns are valid and count as zero in up shares.

| Feature | Computation on the previous completed session or earlier | Rationale |
|---|---|---|
| `breadth_advancing_cc_1` | Mean of the indicator `C_s > C_prev` among eligible stocks | Measures how widely gains were shared, regardless of their size. |
| `breadth_intraday_dispersion_1` | Population standard deviation of `r_s = C_s/O_s−1` across eligible stocks | Distinguishes a common move from mixed stock-level returns. |
| `breadth_above_sma20_1` | Mean of the indicator `C_s > mean(last 20 valid completed closes through s)` | Captures how many stocks remain in positive short-term trends. Uses an explicitly calculated SMA20. |
| `breadth_advancing_shift_3v5` | Mean advancing share over sessions `s−2…s` minus its mean over `s−7…s−3` | A negative value captures deterioration across two disjoint periods. Eight Taiwan sessions are required. |

Require at least 45 valid members per daily aggregate and set the aggregate to missing otherwise. This 90% coverage check defines when to trust a roster summary. It is independent of direction and returns. Require every date in the 3-vs-5 window to have a valid ratio. Use the previous *stock* session for comparisons and the previous *exchange* session for market aggregation. Suspended stocks with no bar on (s) are absent from that day's denominator. For a stock that resumes, its advancing comparison uses its last genuine close, which can predate the prior exchange session. Keep counts and source dates, preserve missing values for train-fitted median imputation and retain all evaluation keys.

Use the corrected W3 session importer, then construct market aggregates once per source date and join them to each prediction date. Broadcast the same features to all training and evaluation stock rows for that date. Joining the exact previous exchange session avoids falling back to an older session when the input bundle is incomplete. Apply the same pre-09:00 Taipei rule as F0. Stock placeholders on Taiwan closures are excluded, while the original independent global availability rules remain in force. This adds no live source beyond the organizer bundle. [W3 importer](../ridge_regression/data_compatibility/w3_import.py) · [F0 availability](../../../shared/features.py).

## Historical feasibility and redundancy

A feature-only audit covered 145,847 stock rows and 1,459 exchange dates from 2020-01-02 through 2025-12-31. It used 72,924 genuine Top50 bars. Prior-session aggregates used 50 stocks on 1,433 source dates and 49 on 26 dates for intraday return and dispersion. Eight close comparisons spanned a stock-session gap. All periods after initial warm-up met the 45-stock gate. The checked December 2 organizer bundle had the same raw headers for all 100 IDs. Its September–October portion contained 3,900 genuine bars over 39 dates after excluding 500 closure placeholders. The latter was a schema and coverage check only.

| Lagged feature | Available in 2020 / 245 | Available in 2021–25 / 1,214 |
|---|---:|---:|
| Advancing close-to-close share | 243 | 1,214 |
| Intraday dispersion | 244 | 1,214 |
| Above-SMA20 share | 225 | 1,214 |
| Advancing 3-vs-5 change | 236 | 1,214 |
| Intraday advancing share, reviewed | 244 | 1,214 |
| Equal-weight intraday mean, reviewed | 244 | 1,214 |

All four proposed fields are present on all 43, 43 and 42 archived October-refit evaluation dates for 2023, 2024 and 2025. Coverage accounts for one lag at the prediction date. October windows use earlier same-stock history for warm-up.

- The **equal-weight intraday mean** reproduced C1's pooled F0 intraday return within (4.3×10^{-17}) on all 1,424 dates with complete consecutive Top50 bars. Keep it as an audit comparator. The **intraday advance share** had Spearman 0.890 with that mean. E18-D already evaluated closely related Top100 intraday advance, mean and dispersion measures as part of a larger XGBoost block. That result does not isolate Top50 dispersion or this Ridge design. [C1 market inputs](../cross_sectional/c1/c1_model.py) · [E18 definitions](../xgboost/e18/features_e18.py).
- **Close-to-close advance share** had Spearman 0.915 with the C1-style mean of the F0 stock daily return and 0.790 with lagged F0 TAIEX return. **Above-SMA20 share** had 0.906 with the share above the supplied F0 SMA and 0.784 with N4 TAIEX drawdown. The supplied SMA window remains undocumented. These are material overlaps. The pooled Ridge controls do not receive roster aggregates of either stock-level F0 field.
- **Dispersion** had Spearman 0.739 with the roster mean of F0 price range and at most 0.293 in absolute value with the four N4 features. Its Top50 vs Top100 Spearman was 0.809, the lowest of the proposed metrics, so use one reference universe throughout. The figures describe the contest basket rather than all Taiwan-listed stocks.
- A single advance share minus its previous five-day mean had Spearman 0.920 with the advance share itself. The smoothed 3-vs-5 measure reduced that to 0.473 and had absolute Spearman at most 0.265 with N4. The largest within-block absolute Spearman ranged from 0.408 to 0.536 across the six years. Pairwise correlations use same-date finite inputs and do not measure predictive value.

To reproduce the audit, read date and adjusted OHLC for the metadata roster from the original per-stock CSVs, restrict to 2020–25 and sort by stock and date. Calculate each stock's previous close, 20-session mean and intraday return, then apply the formulas and coverage gate by date. Shift the resulting aggregate panel one exchange date. Count finite rows by evaluation year and use pairwise Spearman on those date keys. Compare the panel to grouped archived F0 and the date-level output of N4's `build_regime` on the same inputs. No labels or model fitting are needed. [F0 loader](../../../shared/features.py) · [N4 implementation](../external_information/market_news/regime.py) · [W4 replay design](../ridge_regression/w4).

## Proposed controlled experiment

Freeze the block and compare each added-feature arm to its own archived control. The two-year comparison is primary because W4-1-B is the existing primary shadow reference. Reproduce archived control predictions or scores on exact keys before interpreting differences.

| Control | Matched B1 comparison |
|---|---|
| W3-2-B, uniform October Ridge | Same uniform fit with F0 plus the B1 block |
| W4-1-B, two-year recency | Same two-year fit with F0 plus the B1 block |
| W4-2-B, one-year recency | Same one-year fit with F0 plus the B1 block |

Keep the original continuous intraday target, 100-stock training universe, 50-stock evaluation keys, Ridge alpha 1, intercept, solver policy, unweighted training-only preprocessing, calendar-time weighting and B rule. The B threshold uses the original eligible TAIEX and unweighted original return scale. Train feature-augmented copies only. Do not add C1 decomposition or Q1 features to this test.

Use the 2023–25 October-refit scopes first. Record yearly and equal-year official scores, paired five-session block intervals (10,000 draws, seed 42), directional accuracy and predicted/actual up rates. Decompose the score into market direction and stock selection. Also compare the mean reconstructed forecast across the target basket against its realized mean on complete dates. The frozen B1 test should improve market-direction contribution on multiple years and remain positive relative to its matched control after a leave-one-date-out check. Use the overall official score as the primary performance comparison. Treat the reused years as exploratory and any previously inspected 2026 replay as diagnostic. Freeze features and controls before any prospective shadow evaluation.

The additional computation is one rolling SMA per stock plus a single date aggregate, a small addition to existing CPU inference with local pandas. Preserve feature values, source dates and roster counts in any later shadow archive. Test target-day OHLC mutation, a missing prior bar, a closure and exact 50-key output before running on a live template. Current deployment stays on L3-B and W4-1-B stays the primary shadow model. No models were fitted in this review.
