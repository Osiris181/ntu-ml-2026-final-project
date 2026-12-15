# W4 — Recency-weighted Ridge Regression with the October 2026 training extension

## Objective and scope

Implement and evaluate two fixed recency-weighted Ridge Regression configurations using the already prepared W3-2 expanded dataset. Determine whether emphasizing recent observations improves the stability and prospective Phase 2 usefulness of the October refit, without changing F0, the Ridge model family, or the daily submission routine.

Proceed directly to implementation and training after a short compatibility check. Do not repeat the broad data-source audit. The W3 source-equivalence limitations remain: exact organizer indicator definitions and historical publication timing are partly unverified. Treat W4 as exploratory until those limitations are resolved sufficiently for deployment. No claim of official leaderboard performance is warranted from retrospective local replay.

## 1. Existing reference and experimental arms

| Arm | Training cutoff | Weighting | Inference path |
|---|---|---|---|
| L3-B-original | 2025-12-31 | Uniform | Original deployed importer |
| L3-B-corrected | 2025-12-31 | Uniform | Existing isolated corrected importer |
| W3-2-B | 2026-10-31 | Uniform | Corrected importer |
| W4-1-B | 2026-10-31 | Exponential, 2-year half-life | Corrected importer |
| W4-2-B | 2026-10-31 | Exponential, 1-year half-life | Corrected importer |

W4-1 denotes the two-year half-life, W4-2 the one-year half-life. Predefine W4-1-B as the primary W4 candidate (less aggressive decay); W4-2-B is the secondary sensitivity arm. Keep both fixed regardless of November scores. This is an experimental convention, not a performance claim.

The primary causal-style ablation is W4-1-B and W4-2-B versus W3-2-B on identical inputs, target rows, training cutoff, and decision rule. Comparisons against L3-B-corrected measure the joint effect of the expanded period and weighting, not the isolated effect of weighting. Comparisons against L3-B-original are deployment comparisons that also include the importer difference.

Reuse existing W3 artifacts and controls. Before fitting, locate the exact W3-2 implementation, expanded dataset, corrected importer and L3 threshold implementation. Record their paths, hashes, training keys, column order, dependency versions and settings. Do not guess a repository path or reconstruct F0 from an approximate description.

Expected expanded training size: 165,646 eligible stock-date rows, all 100 stocks, last trading session 2026-10-30. If this differs, report and reconcile against the saved W3 manifest; do not silently change the sample to force the count. W3 removed 500 market-closure placeholder rows, preserved genuine global observations on Taiwan closure dates, and did not fabricate suspended-stock observations. Reuse that correction unchanged.

## 2. Weighting implementation (the only intentional fitting change)

Let `T` be the configured training cutoff date (not the current wall-clock date), and `t_i` the actual Taiwan trading date of training row i. Use calendar-day age, in whole days, and a fixed 365.25-day year convention:

```
age_days_i = (T - t_i).days
half_life_days = 365.25 * half_life_years
raw_weight_i = exp2(-age_days_i / half_life_days)
sample_weight_i = raw_weight_i / mean(raw_weight)
```

Set half_life_years to exactly 2.0 for W4-1 and 1.0 for W4-2. Use float64. Fail on any negative age, nonfinite/nonpositive weights, empty input, or mismatch between weight order and training rows. The normalized weights must average one across eligible training rows, not across dates. All stock rows on the same date receive equal weight. Normalize independently for every fit, including each historical simulation. Do not multiply by absolute returns, balance classes, clip weights, change the training target, or resample rows.

Pass `sample_weight` only to the Ridge estimator, with correct pipeline parameter routing for the installed sklearn version. Keep imputation, StandardScaler, and one-hot encoding unweighted and fit exclusively on the same eligible training data as W3-2. Preserve stock IDs/weekday handling, missing value policy and all original F0 lag rules. Prefer the exact saved W3-2 preprocessor if its training keys and settings are verified identical; otherwise refit identically and verify the transformed matrix against W3-2. No recency-weighted preprocessing.

Use original Ridge settings: alpha=1.0, fit_intercept=True, solver=auto, and all other existing W3/L3 settings. Uniform sample weights in controls. Predict the same decimal adjusted open-to-close return target. With normalized weights, the objective is weighted squared error plus the existing L2 penalty, without an arbitrary overall loss rescaling.

### Decision rules

Keep A and B as fixed postprocessing variants of each fitted model (one fit per half-life, not separate A/B fits). A: predicted return strictly greater than zero. B: reuse the exact W3-2 TAIEX-conditioned threshold rule, including missing TAIEX handling, strict inequality and delta formula. Expected delta is 0.05 times the unweighted mean absolute training return, positive threshold for negative eligible TAIEX return and negative threshold otherwise (zero threshold if missing). Verify this against the actual code, rather than silently substituting the description. For both W4 arms keep the W3-2 threshold quantities on the same training rows unchanged; do not recency-weight delta or tune thresholds. For historical simulations recompute delta on that simulation's training rows by the original rule. B is primary, A diagnostic only.

## 3. Minimum checks before fitting

- Confirm the full 21 logical F0 fields, target formula, original stock universe, input ordering and corrected importer agree with W3-2.
- Confirm all training rows precede or equal the stated cutoff; no November/December 2026 labels, features from later dates or evaluation-dependent preprocessing enter the fit.
- Verify chronological rolling histories (no closure placeholders, no fabricated rows, no future values) and original institutional/global lag rules. Keep genuine eligible global data on Taiwan closure dates.
- Verify exact row alignment among X, y and weights; ensure no silent row drops, duplicate keys or target leakage.
- Uniform-weight parity: refit a control using the identical training matrix and all-one sample weights and compare to frozen W3-2 predictions and scores within numerical tolerance, including binary calls; investigate any material mismatch before attributing changes to W4. Do not overwrite W3-2 artifacts.
- Unit-test that weights halve over one half-life (within date granularity), increase monotonically with date, are equal for same-day rows, and normalize to one. Include synthetic tests for cutoff exclusion and invalid dates.

Report weight distributions by year (row count, raw and normalized mean/min/max, share of total weight). Report the effective sample size `(sum(w)**2)/sum(w**2)` on rows and separately on date-aggregated weights; label these as concentration diagnostics, not independent observation counts. Report training convergence/numerical issues, runtime, and coefficients aligned to the frozen transformed feature schema.

## 4. Historical update-policy validation

Reuse W3's historical October refit simulations and their exact evaluation keys, including the existing previous-year-end and uniform October controls. For each of 2023, 2024 and 2025, fit the W4 arms using only data through October 31 of that year, with weights anchored to that year's October cutoff. Evaluate on the same subsequent November–December stock-date keys as the W3 historical replays. Use original organizer training data and its verified F0 path. Keep the original 100-stock training universe and 50-stock evaluation universe. No 2026 data may enter these historical simulations.

If the actual W3 report uses a narrower subsequent evaluation window, preserve it rather than silently extending the scope. Document the exact windows and counts. If controls must be reproduced, match their saved recipe and report any discrepancies. Compare each W4 arm to both uniform October refit and previous-year-end baseline. Report year-specific scores, equal-year mean, worst year, paired date-block bootstrap intervals (reuse W3 settings if present; otherwise predefine a 5-trading-date moving-block bootstrap with 10,000 resamples and seed 42, within each year; aggregate year means with equal weights). Report uncertainty as descriptive, particularly for short windows. No half-life grid search or post-hoc selection based on these outcomes. Do not call these short November–December scores directly comparable with the original full-year CV means.

The historical runs are tests of the update policy, not models to average or deploy. Final W4 artifacts are fitted anew on the full eligible October 2026 dataset.

## 5. Local Phase 2 retrospective evaluation

Freeze the two final fits with all eligible data through October 31, 2026. Use the existing W3 corrected feature path and evaluate on common completed Phase 2 sessions only. Reuse the exact five saved-template dates (250 keys) and the twelve roster diagnostic dates (600 keys) as separate immutable comparison scopes, provided these are verified from the W3 manifests. Do not infer date membership from the counts. If additional completed dates have complete outcomes and prediction-time inputs, report a separate extended scope with all arms evaluated on identical dates. No partial-day scores, no fabricated prices, no imputed scoring targets. List missing or excluded dates, with reasons. Distinguish locally reconstructed predictions from saved actual submissions and from officially counted uploads.

The supplied W3 reference scores (verify against local artifacts) are:

| Model | 5 template dates cumulative | 12 roster dates cumulative |
|---|---:|---:|
| L3-B-original | +0.02145342 | -0.03578769 |
| L3-B-corrected | +0.02145342 | -0.03541732 |
| W3-1-B | -0.00075732 | -0.04957034 |
| W3-2-B | +0.02037073 | -0.00647160 |

W3-1 is a completed secondary reference only; do not fit new May variants. If its exact replay outputs already exist, it may be shown separately on matching dates. W3-2's gain over corrected L3-B was +0.02894572, of which +0.02219046 came from November 16. Predefine reporting full-scope and leave-one-date-out score differences for every date (including November 16) as concentration diagnostics, not a rule to drop unfavorable observations. Show the influence of the largest gain/loss day.

Use the official score with 50 predictions per complete session: `mean((2*yhat - 1)*r)`, with `r=(adj_close-adj_open)/adj_open`. Convert predictions to a signed numerical dtype before arithmetic. Merge exactly by stock ID and date, verify one-to-one keys and template order, and use decimal returns. Report cumulative sum of daily scores and average daily score separately. Verify the local scoring data source and adjustment assumptions against prior W3; do not claim exact server agreement without official reconciliation.

Per arm and matched scope report:
- Daily score, cumulative score, mean daily score, paired differences versus W3-2 and corrected L3-B, worst daily score, win/tie/loss dates.
- Predicted-up rate, realized up rate, direction accuracy, return prediction summaries and binary agreement with controls.
- Daily market-direction contribution `mean(s)*mean(r)` and stock-selection contribution `mean((s-mean(s))*(r-mean(r)))` where `s=2*yhat-1`; check their sum equals the official score. Use population normalization.
- Date-level paired uncertainty where meaningful; report the small number of dates prominently and avoid claiming statistically robust improvements from these replays.
- Coefficient changes, especially market-wide features and intercept; no causal claims about their effect.

Include A variants as secondary diagnostics, with the same rows and clearly separate tables. Do not choose A/B or decay parameters using November outcomes. Existing November outcomes have been inspected, so even a strong replay remains a development result, not an untouched test.

### No Phase 1 generalization score

Both W4 final training sets include June–September 2026. Do not generate Phase 1 candidate submissions or report Phase 1 scores as out-of-sample. Mark Phase 1 as `training overlap / not applicable` for W3-2 and W4. Do not use those labels to select weighting parameters or thresholds beyond their legitimate inclusion in the fixed training period.

## 6. Prospective Phase 2 shadow evaluation

Prepare an optional manual command that reuses the same eligible daily F0 source snapshot and official template as the existing submission workflow. Save 50 binary predictions for L3-B-original (actual deployment reference), W3-2-B, W4-1-B and W4-2-B; include L3-B-corrected as a diagnostic if convenient. Preserve the original importer for the deployed reference and use the existing corrected importer for W3/W4. Record the shared raw snapshot identity plus per-arm feature/artifact hashes.

Save prediction files, intended trading date, actual generation timestamp in Asia/Taipei, template hash, model/preprocessor hash, training cutoff, threshold rule and raw input manifest BEFORE the applicable 09:00 submission deadline. Validate binary values, exact 50 IDs/order, date header and feature availability. Do not silently label reconstructed or late runs prospective. Separate genuine pre-deadline files from retrospective files; never overwrite an existing prospective record. Score only after all realized outcomes are legitimately available, and maintain an append-only daily comparison report. No model refits, threshold changes or decay changes during the prospective monitoring period.

Manual workflow only: no scheduler, background jobs, cloud compute, extra wake-up requirement, automated uploads or additional external-data feeds. Keep L3-B active unless the user explicitly authorizes a later change. If an experimental arm cannot predict reliably, log the failure rather than inventing outputs or substituting another model under its name. Do not block the original deployment workflow.

Treat at least five new complete prospective sessions as an initial monitoring checkpoint, not sufficient proof of superiority. At review, compare cumulative paired scores, worst daily losses, stability and data-quality issues on common valid dates; do not automatically switch based on that checkpoint or one favorable day. Source equivalence and eligibility must also be resolved sufficiently before deployment. Preserve all results for the final report.

## 7. Implementation, deliverables and reproducibility

Use an isolated W4 directory under the user's own experiment tree, following existing W3 conventions (locate them first). Keep scripts separated as in W3: `train.py`, `generate_predictions.py`, `score.py`. Add a manifest/config, tests and a local experiment README with exact commands for historical policy replay, final fitting, retrospective replay and optional shadow generation/scoring. Do not edit shared/root README.md or AGENTS.md.

Save separate fitted model and preprocessor artifacts, hashes, dataset manifests, weight diagnostics, coefficients, historical and Phase 2 daily/summary CSVs, prediction files, and `W4_EXPERIMENT_REPORT.md`. Include observed runtime, dependency versions, test results, data cutoffs and any failures. Verify repeat fitting/inference is reproducible under the same environment; record exact artifact hash agreement where achievable and numerical/prediction agreement otherwise. Do not fabricate test or reproducibility results.

The report should begin with one concise conclusion: whether weighting improved over uniform W3-2 historically, retrospectively in Phase 2, both or neither, and whether prospective monitoring is justified. Include the matched-scope tables, day-level influence diagnostics, caveats, and the path/commands for each new artifact. Return all results for review rather than selecting or deploying a winner automatically.

## 8. Hard constraints

- Do not alter shared F0, the organizer's original dataset, existing W3/L3 artifacts, teammates' files, shared README.md or AGENTS.md.
- Do not introduce new features, NLP, external feeds, alternate losses, new alpha values, recency-weighted preprocessing, daily retraining or additional half-life sweeps.
- Do not use future dates for any fitted parameter, feature, threshold or sample weight. Do not use November/December labels to tune the current W4 candidates.
- Do not present retrospective or training-overlap scores as genuine prospective performance.
- Do not upload submissions or modify the active L3-B deployment.
- If an essential compatibility check fails, document the specific blocker and complete independent safe parts; do not silently repair shared artifacts or claim a successful controlled comparison.

The remaining organizer indicator and historical availability uncertainties are inherited from W3, not resolved by weighting. The goal is a small, controlled experiment using existing data and infrastructure, with no extra nightly operational burden.
