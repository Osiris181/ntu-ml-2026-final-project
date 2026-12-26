# Monthly walk-forward disclosure-count MLP experiment

## Registered design

The primary question is whether adding the six existing MOPS announcement-count and coverage features improves the original pooled MLP under monthly refitting. The secondary benchmark is the three-month exponentially weighted Ridge (W4-4-B), previously the strongest trained model in the full Phase 2 retrospective replay. Freeze all choices below before monthly predictions are computed.

Evaluate every trading month from January 2022 through December 2025 using the original organizer data and archived historical MOPS count matrix. Begin eligible training history on March 1, 2020. The 2022–2024 and 2025 results are reported separately because those correspond to available parts of the teammate's replication and exploration periods. Earlier studies already inspected these years, including 2022 in the MLP search. Treat both as retrospective evidence. The 2026 walk-forward is outside this run because the available disclosure archive does not cover all required training stock-date keys.

### Models and month-level fitting policy

| Arm | Inputs and fit |
| --- | --- |
| MLP-baseline | The original 21 F0 inputs and fixed 64/32 ReLU MLP |
| MLP-counts | Identical MLP, plus the six one-, three- and five-day MOPS count and coverage features |
| W4-4-B-monthly | The original F0 Ridge, alpha 1, three-month calendar-time half-life, original B threshold |

For each month, hold out the last 120 actual target trading dates preceding that month for neural early stopping. Train on the 100-stock rows strictly before this held-out window. Fit the baseline imputation, standardization, category encoding, added-field preprocessing and 1st/99th percentile target clipping using only these fitting rows. Use the same fit and validation keys for both MLP arms. Following the original MLP recipe, scale clipped adjusted intraday returns by 100, use Adam with learning rate 0.001, L2 penalty 0.001 and batch 512. Train up to 20 epochs. Select the epoch with the lowest scaled MSE on the held-out Top50 keys, applying the fitting-period clipping limits to the validation targets. Stop after five consecutive epochs without strictly improving validation MSE. Retain the best checkpoint without a subsequent refit. Predict up when the unscaled expected return is strictly positive. Use the shared seeds 42, 64, 128, 256 and 512 with no seed selection.

The Ridge benchmark uses all eligible 100-stock dates strictly preceding the evaluation month because it does not use early stopping. Fit its preprocessing on those same rows, use mean-one exponential calendar weights with 0.25-year half-life, and compute its original threshold scale from the unweighted training mean absolute return. This is a comparison of complete monthly policies with different fitting-window conventions. The primary MLP feature contrast is strictly matched.

Score only genuine observed Top50 keys during the evaluation month, retaining the actual stock-date counts. No evaluation labels guide preprocessing, training, early stopping or model choice. Preserve all per-seed predictions and selected epochs. No models are uploaded or deployed by this experiment.

### Statistics and decision rule

The primary estimand is the mean of the daily official-score differences between MLP-counts and its matched technical baseline, averaging the five fixed seed scores within each date. The second contrast compares MLP-counts with the monthly W4-4 benchmark. All scores use the same actual date and stock keys. Report the average difference, annual and monthly means, fraction of strictly positive months, and held-out epoch counts.

For each contrast, obtain a two-sided 95% percentile interval from 10,000 circular moving-block bootstrap draws of whole trading days, using 20-day blocks and random seed 42. Report block sizes 5 and 60 as sensitivity checks. Compute a two-sided, null-centered bootstrap p-value using the 20-day draws and apply Holm correction across the two pre-registered contrasts. A contrast qualifies only if the mean gain is at least +3 bp/day, the primary interval excludes zero on the positive side, strictly more than half the months have positive differences, and the Holm-adjusted p-value is strictly below 0.05. The full 2022–2025 period is the primary retrospective comparison. The 2022–2024 and 2025 period summaries are descriptive and do not change selection rules.
