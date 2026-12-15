# EN0 / EN1 — Controlled ensemble experiment using existing models

## Goal and scope

Test whether simple equal-weight ensembles of our existing F0 models improve stability and the official return-weighted score, particularly for future Phase 2 submissions. This is an exploratory research experiment, not authorization to change the active submission pipeline.

Use only L2 (return-weighted logistic regression), L3 (ridge regression), and E3 (XGBoost). The teammate's Random Forest is unavailable; do not wait for it, reconstruct it speculatively, or include its reported score as a matched control. Do not add external information, NLP, LSTM, new features, or new hyperparameter searches. Defer learned ensemble weights (EN2).

Work in a separate member-owned ensemble directory, e.g. `members/zhenci/ensemble/en1/`, consistent with existing repository conventions. Read the existing model implementations, experiment reports, scoring code, and repository instructions first. Do not edit shared F0, root README.md, AGENTS.md, teammates' files, prior artifacts, or the active L3-B Phase 2 deployment. Reuse immutable artifacts where possible.

## 1. Reproduce the constituent controls

Use the original F0 inputs, conservative availability policy, train-only preprocessing, 100-stock training universe, 50-stock evaluation universe, and original stock/date keys. Keep all existing model hyperparameters, training targets, weights, seeds, preprocessing and decision rules exactly as implemented. Verify actual saved configs rather than relying on this prompt for a complete recipe.

Expected controls:
- L2: logistic regression with normalized absolute intraday return sample weights, C=1, L2 regularization, lbfgs. L2-B uses the original TAIEX-conditioned threshold.
- L3: ridge regression on decimal intraday returns, alpha=1, unweighted samples. L3-B uses the original TAIEX-conditioned return threshold (training-derived delta).
- E3: original XGBoost binary logistic model and TAIEX-conditioned probability threshold. Do not retrain a modified XGBoost or silently substitute a different experiment.

Use the B decision policy for each member as the primary experiment. A rules can be used for an explicitly separate fixed-threshold diagnostic only; do not add an A/B ensemble search in this experiment.

Chronological folds: 2020–2022 -> 2023; 2020–2023 -> 2024; 2020–2024 -> 2025. Use the existing exact fold definitions and evaluate on the same ordered stock-date keys. No use of January–May 2026 or any subsequent data for fitting, preprocessing, scaling, or model selection. Final constituent fits use training data through 2025-12-31 only.

Locate existing saved probabilities, continuous ridge predictions, training data, fitted preprocessors, and fold/final models. Reuse when lineage and keys match. If any required continuous outputs are missing, generate them with the original frozen fold model; if the fold model is unavailable, reproduce the original fit deterministically and compare against the saved control results. Do not use binary CSVs as continuous scores. If reproduction fails, report the mismatch and do not label the altered control as the original. Continue with available verified pairs if possible, explicitly marking missing arms.

## 2. EN0 — Diversity diagnostics (before ensemble evaluation)

For each historical fold and each pair of constituents, report:
- Pearson and Spearman correlation of signed margins; per-date within-day rank correlations (report undefined cases), and correlation of daily official scores.
- Binary prediction agreement/disagreement, predicted-up rates, and per-date prediction agreement.
- Score of each constituent on common disagreement rows, number of such rows, and contribution of those rows to full-sample score differences. Distinguish conditional means from full-sample contributions.
- Market-direction and stock-selection score decomposition: per date, with s=2*yhat-1, mean(s*r)=mean(s)*mean(r)+mean((s-mean(s))*(r-mean(r))). Use population covariance and verify the sum.
- Any dates with large common directional shifts or highly correlated mistakes.

These are diagnostics, not permission to choose ensemble members or weights based on observed evaluation outcomes. Do not drop a weak model from the predefined comparisons after seeing these diagnostics.

## 3. EN1 — Equal-weight normalized margin ensembles

Do not average raw probabilities with ridge predicted returns. For each member m and each row, define a signed margin relative to its original B decision boundary:

- L2: d = p_L2 - tau_L2_B
- L3: d = rhat_L3 - tau_L3_B
- E3: d = p_E3 - tau_E3_B

For the probability models, verify the actual B rule (expected 0.525 for eligible negative TAIEX, 0.475 for nonnegative, 0.5 for missing). For ridge, verify the original threshold (expected +delta for negative TAIEX, -delta for nonnegative, 0 for missing, delta = 0.05 times training mean absolute intraday return). Use actual original code and report any discrepancy. Preserve strict greater-than threshold: margin > 0 predicts 1; ties predict 0. Test that sign(margin) exactly reproduces each original binary B prediction.

For each member and each fit, compute a positive scale using only predictions on that fit's training observations, with the same original B threshold per row:

    scale_m = mean(abs(d_m_train))
    z_m = d_m / scale_m

Use float64 for aggregation, require finite margins and strictly positive finite scales, and fail the affected arm if the scale is zero/degenerate or unavailable. No validation/Phase 1/Phase 2 normalization, per-day centering, learned intercept, clipping, or calibration. The transformation preserves individual signs and prevents probability-vs-return units from arbitrarily determining the blend. In-sample scale may differ from out-of-sample scale; document that limitation, particularly for E3. The standardized magnitudes are not calibrated probabilities or expected returns. Freeze and persist scales together with the fold/final artifacts.

Evaluate these four fixed arms, all B-policy based:

| Arm | Members | Weights |
|---|---|---|
| EN1-L2L3 | L2-B, L3-B | 1/2, 1/2 |
| EN1-L2E3 | L2-B, E3 | 1/2, 1/2 |
| EN1-L3E3 | L3-B, E3 | 1/2, 1/2 |
| EN1-L2L3E3 | L2-B, L3-B, E3 | 1/3 each |

    ensemble_margin = mean(z_m for m in members)
    prediction = int(ensemble_margin > 0)

No separate TAIEX adjustment after blending. It is already included in the member margins. No majority-vote tie-breaking, model weighting search, sign inversion, cutoff tuning, or selection based on Phase 1/Phase 2. EN1-L2L3 is the primary candidate, specified in advance; the remaining arms are secondary comparisons. Equal weights and mean-absolute-margin scaling are predefined design choices, not claimed optimal.

## 4. Historical evaluation

Evaluate each of the four ensemble arms and all three constituents on matched dates and stock IDs. Use the original official score = mean((2*yhat-1)*(adj_close-adj_open)/adj_open). Report annual scores (2023, 2024, 2025), equal-year mean, worst four-month score under the existing definition, accuracy, predicted-up rate, market-direction and stock-selection components. ROC AUC may be computed on the ensemble continuous margin if reported consistently; do not treat it as calibrated probability or compute probability log loss on it.

Report paired differences vs L2-B, L3-B and each participating member, with matched daily scores and the existing paired date-block bootstrap procedure. Preserve the existing block length/replication/seed if verified; otherwise state and fix the procedure before looking at new scores. Do not claim statistical superiority from positive means alone. Report fit/inference runtime and artifact reuse.

## 5. Frozen final models and local Phase 1

Freeze all constituent models and scales using training data through 2025-12-31. Generate all four ensemble Phase 1 CSVs using the exact official template (50 stocks x 84 dates = 4,200 binary predictions). Validate headers, row order, stock IDs, date columns, no missing or duplicate keys, and 0/1 values. Save continuous member and ensemble margins separately.

Use the existing local scorer and legitimately obtained realized returns exclusively for retrospective evaluation. Check the existing L2-B replay against the known official result (local +0.00065930 vs displayed +0.000659) and any other identical previously submitted CSVs available. Report discrepancies and data provenance. Do not use Phase 1 outcomes for fitting or tuning. Phase 1 is an already-inspected development benchmark, not an untouched test set. Do not upload any files.

## 6. Matched retrospective Phase 2 replay

Use frozen final models with their frozen scales. Apply F0 availability rules independently for each prediction date; do not use current snapshots as substitutes for historical inputs. Realized returns are scoring-only, isolated from inference. Use the existing replay implementation and manifests. Report actual cutoff, data vintage and any uncertainty or missing inputs.

Reproduce the prior two replay scopes first:
- Exact-template scope: the same four dates with saved official templates (200 keys) from the existing replay manifest.
- Roster diagnostic: the same ten completed dates (500 keys) from the existing replay manifest. Label roster reconstruction as a diagnostic, not exact official template replay.

Do not guess which dates were included. Read the prior manifests. Compare L2-B, L3-B, E3, and all four new arms on identical keys and dates within each scope. The three previously saved L3-B submission dates form a separate matched check; compare reconstructed L3-B to the exact saved CSVs when possible and explain differences. Do not treat saved historical uploads as official counted submissions unless verified.

For newly available complete sessions (including Nov 30 if its previously missing outcomes are now available), create a separately labelled extended replay using a fixed eligibility rule: full official roster, complete legitimate realized returns, all candidate features available according to F0, no candidate-specific dropping. Record date-level inclusion/exclusion and template provenance. Never silently change the original four-/ten-day scopes or fill missing outcomes. If a candidate cannot be reconstructed, report coverage and exclude it from the all-arm matched comparison or provide separately labelled matched-subset results. Never compare totals from different dates without clearly noting the mismatch.

For each scope report daily score, cumulative score (sum of daily scores, as on the competition leaderboard), average daily score, positive days, worst day, per-day predicted-up rates, and score decomposition. Plot cumulative scores with identical date axes. Report paired daily deltas vs L2-B and L3-B. Separate simulated scores from actual counted scores. Small replay samples and already-inspected periods cannot establish robust forward performance. Do not optimize any weights or choose a submission based on a single day's score.

## 7. Practical inference interface and safeguards

Follow existing repo conventions for `train.py`, `generate_predictions.py phase1|phase2`, and `score.py` (or equivalent commands). Training can reuse frozen constituent fits but must freeze scale metadata. Inference should load only the specified ensemble and its verified member artifacts, use the existing F0 input workflow, and output a valid CSV without requiring external data, cloud services, background tasks or daily retraining. Fail closed on missing or mismatched constituents rather than silently changing weights. Keep outputs separate from actual submission files and do not automatically upload or switch active L3-B.

Test at least: exact constituent sign equivalence (including ties and missing TAIEX), training-only scale isolation, equal-weight arithmetic, invariance to positive rescaling of a member margin and its training scale, invalid scales, key mismatches/duplicate keys, template validation, realized-return isolation, correct daily/cumulative scoring, deterministic repeated inference. Include test results and artifact hashes. Avoid emojis in code and logs.

## 8. Deliverables and decision

Produce a concise EN0/EN1 report plus machine-readable tables: constituent verification, diversity diagnostics, per-fold and aggregate historical scores, paired intervals, frozen scale manifest, Phase 1 scores/CSVs, Phase 2 daily/cumulative matched replay results and coverage, score decompositions, runtime, tests and commands. Use the same historical/replay conventions as earlier experiments where possible. Provide exact repository paths and note any blockers or changes to the prescribed approach.

Summarize whether EN1-L2L3 and each secondary arm improve on both L2-B (research reference) and L3-B (active deployment). Prioritize consistency across chronological folds and lower downside, not just the highest inspected Phase 2 total. If the models are too correlated or results are mixed, say so. Do not claim an independent forward test from retrospective scores. Recommend whether a fixed candidate merits prospective shadow evaluation, but leave actual submission decisions to the user. Do not implement EN2, independent Random Forest, or C1 yet.
