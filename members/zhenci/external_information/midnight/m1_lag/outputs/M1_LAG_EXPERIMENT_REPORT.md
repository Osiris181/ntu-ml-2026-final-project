# M1-Lag exploratory results

The lagged TX block improved the equal-year official score under both rules. Both variants won in 2023 and 2024 and lost in 2025. Their average gain came from the market-direction component and was partly offset by worse stock selection. The pooled date-block intervals include zero. The predefined M1-Lag-B candidate scored **+0.00056841** on the local Phase 1 replay, below frozen L2-B at **+0.00065930**. Keep L2-B as the matched reference and retain M1-Lag as an offline research result.

## Historical score

| Arm | 2023 | 2024 | 2025 | Equal-year mean | Worst four-month block |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2-A | −0.00002591 | +0.00079906 | +0.00086422 | +0.00054579 | −0.00049846 |
| M1-Lag-A | +0.00026680 | +0.00134150 | +0.00049457 | +0.00070096 | −0.00033814 |
| L2-B | +0.00010668 | +0.00093735 | +0.00060358 | +0.00054920 | −0.00011757 |
| M1-Lag-B | +0.00041901 | +0.00115438 | +0.00033694 | +0.00063678 | +0.00005850 |

Blocks are January–April, May–August and September–December within each validation year. The worst block for all four arms was September–December 2023. The shared scorer reproduced all six archived L2 fold scores on the matched keys. [Fold metrics](../local/experiment_history/fold_metrics.csv) · [Four-month scores](../local/experiment_history/four_month_scores.csv) · [Daily scores](../local/experiment_history/daily_scores.csv)

| Matched difference | 2023 | 2024 | 2025 | Equal-year mean | Paired 95% interval for mean |
| --- | ---: | ---: | ---: | ---: | --- |
| M1-Lag-A − L2-A | +0.00029271 | +0.00054244 | −0.00036965 | +0.00015517 | [−0.00020946, +0.00046576] |
| M1-Lag-B − L2-B | +0.00031234 | +0.00021702 | −0.00026663 | +0.00008758 | [−0.00025417, +0.00039017] |

Intervals use 3,000 paired bootstrap draws with circular five-trading-day blocks sampled within each year, seed 42. All stocks in a session move together in a draw. The interval for the equal-year mean weights years equally. These are exploratory comparisons on previously used folds. [Yearly and pooled bootstrap intervals](../local/experiment_history/paired_intervals.csv)

| Arm | Direction accuracy | Direction ROC AUC | Predicted up | Market-direction score | Stock-selection score | Daily market-sign accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2-A | 50.14% | 0.5182 | 59.71% | +0.00014700 | +0.00039879 | 51.26% |
| M1-Lag-A | 50.78% | 0.5223 | 57.00% | +0.00041364 | +0.00028732 | 54.02% |
| L2-B | 50.01% | 0.5182 | 60.69% | +0.00019305 | +0.00035616 | 49.60% |
| M1-Lag-B | 50.55% | 0.5223 | 58.16% | +0.00037494 | +0.00026184 | 51.26% |

These are equal-year means. A and B share a continuous weighted score and hence ROC AUC. The market component is the daily mean signed prediction times the daily mean realized stock return, aggregated by evaluation row count. Stock selection is the residual corresponding to within-day covariance. Daily market-sign accuracy uses the sign of those daily means and treats a zero mean call as neutral.

The average market-direction gain was **+0.00026663** for A and **+0.00018189** for B. The corresponding stock-selection changes were **−0.00011147** and **−0.00009432**. The 2024 market-direction gains were the largest for both rules. For 2025, both components decreased, with most of the loss coming from stock selection. The market-direction intervals on the equal-year gains include zero for both rules.

## Inputs and model diagnostics

Each row received the return, normalized high–low range, log1p volume, and missing indicator from the same monthly outright TX overnight row on the immediately preceding official TX trading date. The existing contract rule uses the nearest eligible month determined at the regular session preceding that overnight trade date. All selected sessions ended before the target date's exclusive 00:00 Taipei cutoff under the audited schedule. The experimental assumption is that the exact archived values were public before that cutoff. The 1,459 historical and 84 Phase 1 date mappings were structurally valid. No target-date overnight row, regular-session OHLCV, post-2025 label, or Phase 1 outcome entered the fitted model. [Historical mappings and features](../local/experiment_history/historical_feature_provenance.csv) · [Phase 1 mappings and features](../local/experiment_phase1/phase1_feature_provenance.csv)

The F0 transformations matched the archived L2 states exactly. The four appended columns used training-fold medians and population scaling, with scale 1 for constants. The L2 recipe kept C=1, lbfgs, pure L2 regularization, seed 42, and the original mean-normalized absolute intraday-return weights. One model per fold generated both A and B. The A rule uses score > 0.5. B uses score > 0.525 after negative prior TAIEX return, > 0.475 after nonnegative prior TAIEX return, and > 0.5 when missing. The continuous scores come from a return-weighted classification objective.

| Futures feature | 2023 coefficient | 2024 coefficient | 2025 coefficient | Mean absolute daily logit contribution range |
| --- | ---: | ---: | ---: | ---: |
| Overnight return | +0.2906 | +0.2779 | +0.2858 | 0.152–0.249 |
| Overnight range | +0.0495 | +0.0449 | +0.0304 | 0.025–0.040 |
| Log1p volume | +0.0091 | −0.0027 | −0.0171 | 0.002–0.013 |
| Missing indicator | 0 | 0 | 0 | 0 |

Coefficients apply to standardized features. The return term had the largest absolute contribution in each year. The missing indicator was zero on all observed dates, so behavior under a missing futures report remains untested. The TX logit contribution is shared across stocks on each date. Changes to stock ordering can arise through refitted F0 coefficients, while threshold crossings can also change the stock-selection score. Neither the fitted coefficients nor the decomposition establish a causal effect. [Futures coefficients and distributions](../local/experiment_history/futures_coefficients.csv) · [Daily futures logit contributions](../local/experiment_history/daily_futures_logit.csv)

| Fit | Training rows | Evaluation rows | Fit seconds | Transform and predict seconds |
| --- | ---: | ---: | ---: | ---: |
| 2023 fold | 73,465 | 11,950 | 1.58 | 0.076 |
| 2024 fold | 97,364 | 12,099 | 1.62 | 0.073 |
| 2025 fold | 121,560 | 12,140 | 1.75 | 0.074 |
| Phase 1 frozen fit | 145,847 | 4,200 | 2.37 | 0.043 |

Fit times include fold preprocessing and optimizer time. The training archive parsing and feature calculation took 10.56 seconds once. This excludes TAIFEX data acquisition. [Runtime](../local/experiment_history/runtime.csv) · [Frozen fit manifest](../local/experiment_phase1/artifact/manifest.json)

## Frozen Phase 1 replay

M1-Lag-B was predefined for this replay. Its single final model used all 100 stocks through December 31, 2025. The shared template writer and a CSV round-trip verified **4,200 binary predictions** across 50 stocks and 84 dates, with original headers and ordering. There are 2,197 up predictions. The replay loaded adjusted opens and closes from the original market data through August and the supplied November 7 update for September only after freezing the candidate and generating calls. The local metric uses the official score formula and reflects these local returns.

| Candidate | Official score on local returns | Accuracy | ROC AUC | Predicted up | Market-direction score | Stock-selection score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2-B | +0.00065930 | 50.95% | 0.5192 | 56.02% | −0.00022134 | +0.00088064 |
| M1-Lag-B | +0.00056841 | 50.19% | 0.5134 | 52.31% | −0.00013811 | +0.00070652 |
| Difference | −0.00009088 | −0.76 pp | −0.0058 | −3.71 pp | +0.00008323 | −0.00017411 |

The Phase 1 market component improved, but both models remained negative on it. Daily market-sign accuracy was identical at 51.19%. The stock-selection loss exceeded the market gain. These observed Phase 1 outcomes were used only for the frozen replay and do not support moving to deployment. [Exploratory CSV](../../../../../../submissions/zhenci_m1_lag_b_exploratory_phase1.csv) · [Export manifest](../local/experiment_phase1/export_manifest.json) · [Phase 1 long predictions](../local/experiment_phase1/phase1_predictions.csv) · [Phase 1 metrics](../local/experiment_phase1/phase1_metrics.csv)

## Availability limitations and reproduction

Historical report publication times, the version available on each cutoff date, revisions, and retention rights for some snapshot routes remain unverified. One verified pre-midnight November 29 capture supports the November 30 prediction date only. The archived report assumption applies to these offline results. The candidate is **exploratory and not cleared for official upload**. [Midnight policy](../../policy/MIDNIGHT_AVAILABILITY_POLICY.md) · [Timing smoke test](M1_LAG_MANUAL_SMOKE_TEST.md)

From the repository root in PowerShell, use the existing project environment. Download is needed only to populate the new Phase 1 TX cache. The three fold fits reuse the existing six historical ZIPs. Scripts refuse to replace prior outputs, so use fresh `--output-dir` paths and pass the matching `--history` and `--submission` options for a repeat run.

```powershell
$m1 = '.\members\zhenci\external_information\midnight\m1_lag'
$py = '.\.venv\Scripts\python.exe'
& $py "$m1\retrospective_features.py" --download-phase1
& $py "$m1\train_m1_lag.py"
& $py "$m1\export_m1_lag_phase1.py"
```

[Historical manifest](../local/experiment_history/summary.json) · [Validation predictions](../local/experiment_history/validation_predictions.csv) · [Equal-year metrics](../local/experiment_history/equal_year_metrics.csv) · [Frozen model](../local/experiment_phase1/artifact/model.joblib) · [Frozen preprocessor](../local/experiment_phase1/artifact/preprocessor.json)
