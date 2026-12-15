# W4 recency-weighted Ridge experiment

**Both weighted fits improved on uniform W3-2-B in the historical equal-year mean and the 12-date Phase 2 roster replay. Both scored lower on the five saved-template dates.** W4-1-B remains the predefined primary shadow candidate and W4-2-B the sensitivity arm. A manual prospective comparison is justified by the mixed results, with L3-B still active. The retrospective results and uncertainty do not support a deployment switch.

## Fitting and control verification

Both fits used all 165,646 eligible rows and 100 stocks from the same October training data as W3-2. The configured cutoff was October 31, 2026, and the last observed stock session was October 30. F0, the corrected stock-session importer, target, estimator, and unweighted preprocessing were identical to W3-2. The original W3-2 model and transformed feature layout were verified by hash. A fresh unweighted preprocessor fit exactly reproduced the saved state, and each W4 artifact includes those same preprocessor bytes. The training key-order digest and input file hashes are frozen with the model.

The only fitted change was passing mean-one calendar-day exponential weights to Ridge. W4-1 used a two-year half-life and W4-2 one year, with 365.25 days per year. Every stock on the same date got the same weight. Each used the same October training-only delta of **0.0007207877662251433**, calculated from the unweighted mean absolute target. A predicts up above zero, while B uses the original eligible prior TAIEX rule with a strict greater-than decision. The all-one control exactly reproduced the frozen W3-2 continuous predictions on 650 replay keys and changed zero binary calls. Local scoring reproduced all prior W3 daily control scores on the two matched scopes.

| Arm | Normalized weight range | Share of weight in 2026 | Row ESS | Date ESS |
| --- | ---: | ---: | ---: | ---: |
| W4-1 | 0.245–2.612 | 27.21% | 115,958 | 1,160 |
| W4-2 | 0.042–4.775 | 43.65% | 68,717 | 687 |

The unweighted panel contains 1,657 dates. The effective sample sizes quantify concentration under the specified weights. They do not measure independent observations. Both fits used the Cholesky solver with finite coefficients and took about 0.31 seconds each for the estimator fit in the recorded run. [Final fit manifests and artifact hashes](local/frozen/manifest.json) · [Uniform parity](local/frozen/uniform_parity.json) · [Raw and normalized weights by year](local/frozen/yearly_weights.csv) · [Final concentration diagnostics](local/frozen/effective_sample_size.csv)

## Historical October updates

The original W3 windows cover November 1–December 29, 2023 (43 dates, 2,150 keys), November 1–December 31, 2024 (43, 2,150), and November 3–December 31, 2025 (42, 2,098). Every W4 historical fit used only training data through October 31 of that year, unweighted preprocessing fitted on those rows and the original unweighted threshold formula. The two archived controls reproduced on the exact saved W3 keys.

| B rule | 2023 | 2024 | 2025 | Equal-year mean | Worst year |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous year-end fit | +0.00050346 | +0.00019151 | +0.00024667 | +0.00031388 | +0.00019151 |
| Uniform October refit | +0.00035918 | +0.00006266 | +0.00012766 | +0.00018317 | +0.00006266 |
| W4-1 | +0.00032929 | +0.00020343 | +0.00031726 | +0.00028333 | +0.00020343 |
| W4-2 | +0.00045050 | +0.00009665 | +0.00084034 | +0.00046250 | +0.00009665 |

W4-1-B gained +0.00010016 against uniform October, with a 95% paired interval [−0.00013872, +0.00036729], and won two of three years. W4-2-B gained +0.00027933, interval [−0.00003588, +0.00068993], and won all three years, with most of the gain coming in 2025. Against the preceding year-end control, the equal-year deltas were −0.00003055 and +0.00014862, respectively, and both intervals cross zero. The five-date moving-block bootstrap sampled 10,000 paired sequences within each year (seed 42) before equal-year aggregation. The windows are short and reused for research. These results do not represent full-year CV scores. The secondary A equal-year means were +0.00024156 for uniform October, +0.00037828 for W4-1, and +0.00056501 for W4-2. [Historical metrics and worst years](local/historical/equal_year.csv) · [Per-year scores](local/historical/historical_summary.csv) · [Paired intervals against both controls](local/historical/paired_intervals.csv) · [Training and evaluation dates](local/historical/windows.csv) · [Historical weight distributions](local/historical/yearly_weights.csv)

## Phase 2 retrospective replay, primary B rule

The five saved-template dates were November 18, 23–25 and December 1. The separate roster scope covered November 16–20, November 23–27, November 30 and December 1. Those dates were read from the W3 manifests. All scored dates have exactly 50 predictions and complete adjusted prices. December 2 had 50 frozen forecast keys and zero locally available outcomes at the cutoff of this audit. No additional completed dates qualified. Predictions are reconstructed from the W3 date-specific bundles. Outcomes for the original November dates use the immutable replay prices, verified against the December 2 bundle, which supplies the November 30 and December 1 outcomes. The calculations do not establish any official counted upload or server scores.

| Arm | 5 templates, cumulative | Mean/day | 12 roster, cumulative | Mean/day | Worst roster day |
| --- | ---: | ---: | ---: | ---: | ---: |
| L3-B-original | +0.02145342 | +0.00429068 | −0.03578769 | −0.00298231 | −0.03046227 |
| L3-B-corrected | +0.02145342 | +0.00429068 | −0.03541732 | −0.00295144 | −0.03046227 |
| W3-2-B | +0.02037073 | +0.00407415 | −0.00647160 | −0.00053930 | −0.02429496 |
| W4-1-B | +0.00577929 | +0.00115586 | +0.01191025 | +0.00099252 | −0.01610668 |
| W4-2-B | +0.00482068 | +0.00096414 | +0.02887531 | +0.00240628 | −0.01420249 |

The five-template worst day was November 25 for every arm (−0.01311405). Actual up rates were 42.4% on templates and 35.7% across roster dates. On the roster W3-2-B predicted 39.2% up with 47.5% accuracy. W4-1-B predicted 31.5% up with 51.5% accuracy and W4-2-B predicted 29.2% up with 52.5% accuracy. Roster agreement with uniform W3-2-B was 89.3% and 85.3%, and agreement with corrected L3-B was 81.2% and 77.2%, respectively. The W3-1-B secondary reference scored −0.00075732 on templates and −0.04957034 on the roster. [Coverage](local/scores/phase2_coverage.csv) · [All summary metrics](local/scores/phase2_primary_summary.csv) · [Daily scores and attribution](local/scores/phase2_primary_daily.csv) · [Paired metrics and agreement](local/scores/phase2_primary_paired_summary.csv) · [Predicted-return distributions](local/scores/return_predictions_scope.csv)

Against W3-2-B, the two weighted fits gained +0.01838185 and +0.03534691 over the roster, and lost −0.01459145 and −0.01555005 on the template dates. Both were 6 wins, 1 tie, 5 losses on the roster and 0 wins, 1 tie, 4 losses on templates. Most of the roster improvement was directional. W3-2-B's cumulative direction and stock selection were −0.03021587 and +0.02374427. W4-1-B moved those to −0.00682512 and +0.01873537, and W4-2-B to +0.01113760 and +0.01773770. Against corrected L3-B, the roster gains were +0.04732758 and +0.06429263. That comparison includes both the extended period and weighting. [Daily paired differences](local/scores/phase2_primary_paired_daily.csv) · [Win, tie and loss counts](local/scores/win_tie_loss.csv)

On the roster the largest W4-1-B improvement over W3-2-B was November 20 (+0.011014); excluding it leaves +0.007368. For W4-2-B, the largest gain was November 19 (+0.024398); excluding it leaves +0.010949. Excluding November 16 leaves +0.011297 and +0.032077, respectively. Both had their largest loss on November 23 (−0.008819 and −0.009631). These are influence checks on the unchanged full scopes. Descriptive three-date block intervals for the roster mean daily delta crossed zero for both arms. No interval was estimated from the five template dates. [Every leave-one-date-out comparison](local/scores/leave_one_date_out.csv) · [Roster intervals](local/scores/phase2_descriptive_intervals.csv)

### Secondary A diagnostics

| A rule | 5 templates, cumulative | 12 roster dates, cumulative |
| --- | ---: | ---: |
| W3-2 | +0.02078704 | +0.00054952 |
| W4-1 | +0.01184571 | +0.03535830 |
| W4-2 | +0.01275597 | +0.04347628 |

The A pattern also depends on scope. B remains the predefined candidate rule. Phase 1 has training overlap for W3-2 and both W4 fits, so the experiment did not score or export Phase 1 predictions. [A-rule scoring tables](local/scores/phase2_secondary_A_summary.csv)

## Coefficients, reproducibility and shadow readiness

The intercept moved from −0.000739 in uniform W3-2 to −0.000810 and −0.000824 in W4-1 and W4-2. The standardized Nasdaq coefficient moved from +0.001358 to −0.000126 and −0.001580, and the S&P 500 coefficient from −0.000415 to +0.001281 and +0.002795. TAIEX coefficient changes were much smaller. These changes describe the joint refit. They do not establish a causal link to the roster gains. [Aligned coefficients](local/frozen/coefficients.csv)

Seven automated tests passed. Repeat fits produced byte-identical model and preprocessing files, and replay predictions and features also matched byte for byte. The December 1 shadow smoke test reproduced the saved replay predictions on all 50 rows per arm and was tagged retrospective. The prospective ledger is empty. Exact organizer indicator recipes and historical publication and revision times remain partly unverified. Review the manual shadow results after at least five new complete pre-deadline sessions. That checkpoint is for monitoring only. [Commands and shadow policy](README.md)
