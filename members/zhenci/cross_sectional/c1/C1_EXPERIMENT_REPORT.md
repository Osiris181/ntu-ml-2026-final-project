# C1 experiment report

**Keep L3-B active and retain W4-1-B as the primary shadow candidate.** Decomposing expected return improved the equal-year historical score over uniform October Ridge, but C1 fell behind corrected L3-B, W3-2-B and all W4 B arms on the matched 12-session Phase 2 replay. C1-1-B remains the predefined primary arm within C1. These are local, retrospective comparisons. [Reproduction and manual shadow instructions](README.md).

## Training and information availability

Each cutoff fits two market Ridge regressors and two stock-relative Ridge regressors. The market target is the average genuine adjusted open-to-close return of the fixed 50-stock competition roster. The relative target for each of the 100 pooled training stocks is its return minus that basket return. The reconstructed forecast adds the market prediction to the stock signal centered across all 50 target predictions. The training identity and the zero-mean centering identities held within floating-point tolerance. The final target-stock mean realized residual was effectively zero, and the non-target mean was −0.000851. The relative model learns against a 50-stock benchmark from a broader training set.

C1 derives two representations from the original F0 fields. The market model uses the four eligible global series, weekday and the finite-value roster means of the 15 stock-specific fields, giving 20 logical fields and 24 encoded columns. The stock model uses deviations from those same means and stock ID, giving 16 logical fields and 115 encoded columns in the final fit. Both preprocessors use training-only median imputation, scaling and one-hot encoding. They are fitted without weights. Both Ridge fits use alpha 1, an intercept and solver `auto`. The W4 weighting convention uses a 365.25-calendar-day half-life, with mean-one weights normalized separately across dates and stock rows.

| B arm | Market | Stock relative |
|---|---|---|
| C1-0-B | Uniform | Uniform |
| C1-1-B | One-year half-life | Uniform |
| C1-2-B | Uniform | One-year half-life |
| C1-3-B | One-year half-life | One-year half-life |

The A rule predicts up when the sum exceeds zero. The B rule predicts up when the sum strictly exceeds the threshold. The threshold is +δ for negative eligible TAIEX, −δ for nonnegative TAIEX and zero when TAIEX is missing. δ is 0.05 times the unweighted mean absolute original intraday return on the fit’s eligible stock rows. The final δ was 0.0007207877662251433 and was shared by all four B arms.

The final fit verified the archived October training keys and retained all 165,646 stock outcomes across 1,657 trading sessions. The cutoff was October 31, 2026 and the last observed session was October 30. There were 26 dates with 49 genuine target outcomes. Each date’s market input still drew from all 50 eligible pre-open snapshots, with missing snapshots rebuilt from historical F0 inputs using only data strictly before that prediction date. The market target used the 49 observed returns on those dates. No training date lacked all target outcomes. Market-closure placeholders were excluded from stock histories, and independently eligible global observations on closures were retained. The organizer’s exact technical-indicator formulas and historical publication times remain unverified.

## Historical October-refit replay

The fits used 93,064, 117,260 and 141,649 stock rows and 931, 1,173 and 1,417 market dates, respectively. Evaluation begins after the October cutoff in each year. The three archived scopes contain 43, 43 and 42 sessions and 2,150, 2,150 and 2,098 matched outcome keys. The 2025 replay had two roster stock-date keys without a genuine outcome. Centering still used all 50 forecasts, and scoring used the exact archived keys for every arm. The separate market and stock forecast error analysis uses the 40 complete 2025 sessions.

| B arm | 2023 | 2024 | 2025 | Equal-year mean |
|---|---:|---:|---:|---:|
| Prior year-end L3-B | 0.00050346 | 0.00019151 | 0.00024667 | 0.00031388 |
| Uniform October W3-2-B | 0.00035918 | 0.00006266 | 0.00012766 | 0.00018317 |
| W4-1-B, two years | 0.00032929 | 0.00020343 | 0.00031726 | 0.00028333 |
| W4-2-B, one year | 0.00045050 | 0.00009665 | 0.00084034 | 0.00046250 |
| W4-3-B, six months | 0.00016028 | 0.00038725 | 0.00059181 | 0.00037978 |
| W4-4-B, three months | 0.00041189 | 0.00020755 | 0.00056550 | 0.00039498 |
| C1-0-B | 0.00002840 | 0.00051787 | 0.00068359 | 0.00040995 |
| C1-1-B | 0.00026815 | 0.00038572 | 0.00048298 | 0.00037895 |
| C1-2-B | −0.00009647 | 0.00047565 | 0.00107452 | 0.00048457 |
| C1-3-B | 0.00008444 | 0.00050473 | 0.00080977 | 0.00046632 |

| Historical paired contrast | Equal-year score difference | 95% date-block interval |
|---|---:|---:|
| C1-0 minus W3-2, decomposition | +0.00022679 | [−0.00023581, +0.00055590] |
| C1-1 minus C1-0, market weighting | −0.00003100 | [−0.00032398, +0.00033387] |
| C1-2 minus C1-0, stock weighting | +0.00007462 | [−0.00013722, +0.00026184] |
| C1-3 minus C1-1, add stock weighting | +0.00008736 | [−0.00018023, +0.00029632] |
| C1-3 minus C1-2, add market weighting | −0.00001825 | [−0.00029278, +0.00027641] |
| Joint weighting interaction | +0.00001275 | [−0.00024310, +0.00024905] |
| C1-3 minus W4-2, decomposition with both weighted | +0.00000382 | [−0.00045156, +0.00020479] |

The paired bootstrap uses five-session moving blocks, 10,000 draws and seed 42. It preserves trading days as groups and uses equal-year aggregation after weighting sampled sessions by their matched stock-row counts within each year. Every interval includes zero. C1-2 led the historical mean through its 2025 gain and trailed C1-0 in 2023 and 2024. Weighting just the market component helped C1 in 2023 and hurt it in 2024 and 2025. A-rule means for C1-0 through C1-3 were 0.00057552, 0.00054716, 0.00063143 and 0.00060616, respectively. A was secondary and did not drive the recommendation. [Historical summary](local/scores/historical_B_summary.csv) · [Daily scores](local/scores/historical_B_daily.csv) · [Paired intervals](local/scores/historical_contrast_intervals.csv) · [Component results](local/scores/historical_component_summary.csv) · [A-rule results](local/scores/historical_A_summary.csv).

## Phase 2 replay

The five official-template dates were November 18, 23, 24 and 25 and December 1. The separate roster replay covered November 16–20, 23–27 and 30 and December 1. Both scopes used 50 common keys per date and reproduced the archived W4 controls under the shared scorer. December 2 had 50 roster forecasts and no completed outcomes at scoring time. Its official single-date template was unavailable locally, so it has no official-template or prospective shadow record. Phase 1 overlaps training and was excluded from evaluation.

| B arm | Five-template sum | Five-template daily mean | 12-roster sum | 12-roster daily mean | 12-roster worst day | 12-roster up rate | 12-roster accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active L3-B original importer | +0.02145342 | +0.00429068 | −0.03578769 | −0.00298231 | −0.03046227 | 48.8% | 45.2% |
| L3-B corrected importer | +0.02145342 | +0.00429068 | −0.03541732 | −0.00295144 | −0.03046227 | 48.7% | 45.3% |
| W3-2-B | +0.02037073 | +0.00407415 | −0.00647160 | −0.00053930 | −0.02429496 | 39.2% | 47.5% |
| W4-1-B | +0.00577929 | +0.00115586 | +0.01191026 | +0.00099252 | −0.01610668 | 31.5% | 51.5% |
| W4-2-B | +0.00482068 | +0.00096414 | +0.02887531 | +0.00240628 | −0.01420249 | 29.2% | 52.5% |
| W4-3-B | +0.00898291 | +0.00179658 | +0.02760534 | +0.00230045 | −0.01567481 | 29.7% | 52.3% |
| W4-4-B | +0.01254139 | +0.00250828 | +0.03665321 | +0.00305443 | −0.01712850 | 24.7% | 54.3% |
| C1-0-B | +0.01894629 | +0.00378926 | −0.04797765 | −0.00399814 | −0.04145997 | 81.7% | 40.7% |
| C1-1-B | −0.00057694 | −0.00011539 | −0.04105702 | −0.00342142 | −0.03589731 | 75.3% | 40.0% |
| C1-2-B | +0.01283563 | +0.00256713 | −0.05788365 | −0.00482364 | −0.04145997 | 80.2% | 39.5% |
| C1-3-B | +0.00340105 | +0.00068021 | −0.04114054 | −0.00342838 | −0.03222769 | 76.2% | 40.8% |

Actual up rates were 42.4% on the templates and 35.7% over the roster replay. The four C1 A arms also gave negative 12-session cumulative scores, from −0.04240212 to −0.03207665. [Matched daily scores and decomposition](local/scores/phase2_B_daily.csv) · [B summary](local/scores/phase2_B_summary.csv) · [A summary](local/scores/phase2_A_summary.csv) · [Coverage](local/scores/phase2_coverage.csv).

### Where the score difference came from

The official daily return-weighted score is the mean of `s × r`, where `s = 2 × prediction − 1` and `r` is the realized intraday return. Its market-direction term is `mean(s) × mean(r)`, and its stock-selection term is the population covariance of `s` and `r`. These terms describe the score after binarization and are distinct from the two return forecasts.

Over the 12 roster days, C1-1 had a cumulative market-direction contribution of −0.04648848 and a stock-selection contribution of +0.00543147. C1-0 had −0.05754546 and +0.00956781, respectively. W4-2's corresponding contributions were +0.01113760 and +0.01773770. The C1 unweighted and weighted market models forecast averages of +0.003170 and +0.002888, while the realized basket averaged −0.008665. Market MAE was 0.018572 and 0.018957, and basket sign accuracy was 58.3% and 25.0%. The uniform and recency-weighted relative models had residual RMSEs of 0.029447 and 0.029599 and mean daily residual correlations of +0.008 and −0.031. In these sessions the upward shift in the C1 calls, poor basket return forecasts and weak residual rankings accompanied the losses. These data cannot establish whether that pattern will persist in future sessions. [Phase 2 component diagnostics](local/scores/phase2_component_summary.csv).

| 12-roster paired contrast | Full cumulative difference | Excluding Nov 16 and 19 | Range after dropping any one session |
|---|---:|---:|---:|
| C1-0 minus W3-2 | −0.04150605 | −0.00518993 | [−0.06214742, −0.02080060] |
| C1-1 minus C1-0 | +0.00692063 | −0.02039878 | [−0.01483613, +0.01772629] |
| C1-2 minus C1-0 | −0.00990600 | −0.00990600 | [−0.01072122, −0.00556175] |
| C1-3 minus W4-2 | −0.07001585 | −0.03425980 | [−0.09553562, −0.03353393] |

The roster market-only advantage relied on November 16 and 19. Its +0.00057672 paired mean per day had a descriptive interval of [−0.00177716, +0.00155586] using three-session blocks, 10,000 draws and seed 42. The 12-day interaction was +0.00982248 cumulatively, and the mean-day interval [−0.00006132, +0.00277689] included zero. On the five official-template dates the market-only change cost −0.01952323 cumulatively, and dropping any one template date left a negative difference. This is sparse, previously examined evidence. [Paired contrasts](local/scores/phase2_contrast_intervals.csv) · [Fixed exclusions](local/scores/phase2_fixed_exclusions.csv) · [Leave-one-out results](local/scores/phase2_leave_one_out.csv).

## Feature, fit and shadow checks

Final training feature missingness was 0.06–1.27% in the market representation and 0.06–1.21% in the relative representation. All 15 stock-feature means used 50 finite inputs for each replay date. The largest market coefficients in absolute magnitude were on roster mean relative volume and traded amount. With recency weighting they moved from −0.007394 and +0.007009 to −0.011076 and +0.010497 on standardized features. The largest absolute stock coefficients were on stock-ID indicators. These are descriptive changes in the fitted models.

The one-year weights reduced date effective sample size from 1,657 to 687.4 in the market fit and from 1,657.0 to 687.3 in the stock fit. Stock-row effective sample size fell from 165,646 to 68,716.9. Final component fit times were around 0.005 seconds per market model and 0.24 seconds per stock model. Fitting their preprocessors took 0.02 and 0.71 seconds, respectively. Frozen inference across 650 Phase 2 keys took about 0.06 seconds, measured for prediction and assembly after model loading. [Fit diagnostics](local/frozen/component_fits.csv) · [Coefficients](local/frozen/coefficients.csv) · [Missingness](local/frozen/training_missingness.csv) · [Roster coverage](local/predictions/inference_feature_coverage.csv).

The four cutoff fits reproduced the component and preprocessing files byte-for-byte on a second run. The two historical prediction exports and Phase 2 replay predictions also reproduced byte-for-byte. All 27 tests passed across C1, W4, W3 and the corrected importer. The December 1 shadow smoke test saved all 11 arms with valid 50-row files, and the C1 calls matched the replay. It is stored as retrospective. The prospective ledger has no entries and no predictions were uploaded.
