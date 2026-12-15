# C1 — Decomposed market and stock return regression

## Objective and scope

Implement C1 as an exploratory, controlled experiment to determine whether recency weighting is more useful for predicting the common market component or individual stock-relative returns. Reuse the W3/W4 corrected importer, expanded October 2026 dataset, F0 definitions and existing replay infrastructure. No new external data, feature search, NLP, or hyperparameter optimization. Keep the active L3-B deployment and all existing shadow models unchanged.

The four predefined C1 arms are:

| Arm | Market Ridge weights | Stock-relative Ridge weights |
|---|---|---|
| C1-0 | Uniform | Uniform |
| C1-1 (primary exploratory arm) | 1-year half-life | Uniform |
| C1-2 | Uniform | 1-year half-life |
| C1-3 | 1-year half-life | 1-year half-life |

Fit only two market models and two stock models per training cutoff; reuse them for the four combinations. Evaluate A and B rules from the same fits; B is primary. No tuning based on the inspected November outcomes. The one-year half-life and C1-1 priority are design choices motivated by earlier exploratory findings, not independent evidence of superiority.

## 1. Verify existing artifacts and data

- Inspect the actual W3/W4 and L3 implementations, manifests, existing model artifacts and official evaluation template/roster. Reuse their verified definitions rather than guessing paths or column names.
- Use the existing corrected October dataset (expected 165,646 eligible training stock-date rows, 100-stock universe, cutoff October 31, 2026; last session October 30). Verify the row count and keys against its manifest. Preserve original 21 logical F0 fields as the only raw predictive inputs. No external-information features. Derived cross-sectional representations described below are new and must be named explicitly; do not claim the transformed matrix still has exactly 21 columns.
- Preserve all existing F0 timing and lag rules, including eligible global observations, institutional lags, closure removal in stock histories, and actual session alignment. Do not add synthetic training outcomes for closures, suspended stocks, or missing labels. Retain global-market observations on Taiwanese closures as appropriate under F0.
- Determine the fixed 50 target stock IDs from the existing official template/verified roster and validate that they are contained in the 100 training stocks. Use the same target roster in all folds. Record any listing/history gaps. Do not select the universe based on realized returns or availability of future outcomes.
- The expanded dataset inherits unresolved organizer indicator-definition and historical publication-time uncertainties. Label all results exploratory; do not treat the compatibility checks as full point-in-time verification.

## 2. Define the market target and relative target

For each training date t, let U be the fixed competition target roster (50 stocks). Use realized decimal intraday returns r_it = (adjusted_close_it - adjusted_open_it) / adjusted_open_it, identical to L3.

Define mu_t = mean of r_jt over j in U with genuine valid outcomes on date t. This is the equal-weight target-stock basket return, NOT the TAIEX index return and NOT the mean return over all 100 training stocks. For each of the 100 training stocks with a valid outcome and a valid mu_t, define e_it = r_it - mu_t.

Use all eligible training dates with at least one valid target outcome; report outcome coverage by date and explicitly flag partial-roster target days. Do not use realized outcome availability to choose feature aggregation members. If any dates lack all target outcomes, exclude them from both C1 fitting components, report them, and run a matched uniform Ridge control on the same stock-date training keys if the control training keys change. Do not silently change the existing W3-2 control. Report training counts for each component and any exclusions.

The market target and relative target are training labels only. Never calculate actual same-day market return or residuals to construct inference inputs. The identity r_it = mu_t + e_it must hold on training rows within numerical tolerance.

## 3. Market feature representation (one row per date)

Build market inputs from the already lagged F0 data, before joining realized outcomes:

- The four original eligible global/market numerical features, one value per date. Validate that their values are consistent across stocks (including missingness); investigate conflicts rather than arbitrarily selecting a row.
- Weekday using the existing categorical convention.
- For each of the 15 original stock-specific numerical F0 features, its cross-sectional arithmetic mean over the fixed target roster on that date, using finite feature values only. These means reflect information available at prediction time, not realized outcomes. If no valid value exists, keep NaN. Record contributing-stock counts and coverage; do not use target label masks, future universe membership, or evaluation-wide statistics to choose the contributing rows.
- Do not use stock ID as a market feature. Do not add dispersion, ranks, new indicators or other features in this first experiment.

Construct these features once per date with the same code for train, validation, Phase 2 replay and live inference. Create or retrieve the eligible pre-open F0 snapshots for the intended target roster independently of whether an outcome is known. Never require same-day realized open/close to decide whether a stock is included in market inputs.

Fit median imputation, numerical standardization and weekday one-hot encoding using only the market training dates. Reuse the L3 conventions for missing values and unseen categories. Preserve the same fit-intercept, solver and regularization settings (Ridge alpha=1, fit_intercept=True, solver=auto). No weighted preprocessing.

## 4. Stock-relative feature representation (one row per stock-date)

For each stock-specific numerical F0 field k, form x_rel_itk = x_itk - mean_U(x_tk) using exactly the target-roster feature mean constructed in section 3. Keep NaN if either term is unavailable. Retain stock ID as a categorical input, with original one-hot encoding and unknown-category handling. Assign global inputs and weekday to the market model only; do not include them again in the relative model in C1.

Train the relative model on all eligible 100-stock training rows with e_it as target. Fit imputation, standardization and one-hot encoding exclusively on those training rows; do not use weights for preprocessing. Same Ridge alpha=1, fit_intercept=True, solver=auto. Validate feature order, units and finite transformed data.

At inference produce raw relative predictions for the fixed 50-stock roster, then subtract their arithmetic mean from each relative prediction:

    e_hat_it = e_raw_hat_it - mean_{j in U}(e_raw_hat_jt)
    r_hat_it = mu_hat_t + e_hat_it

This centering ensures the mean predicted return for the target roster equals the market prediction. Center using predictions only, never realized outcomes. Obtain all 50 valid predictions before centering. Do not center on a retrospective outcome-available subset. If a roster snapshot is incomplete, attempt only the existing approved F0 missing-data handling and verify a complete prediction roster; otherwise mark that date unavailable for C1 and do not silently substitute another model for the experiment. For operational shadow runs report the failure and keep active deployment unchanged.

Note: the stock-relative model is fitted on 100 stocks with relative targets defined against the same 50-stock basket. This retains the existing pooled training universe but is a new inductive assumption. Report any differences in target versus non-target stock residual means. Do not treat this as a pure reparameterization of L3.

## 5. Sample weights and decision rules

For uniform arms use weights of one. For 1-year arms reuse the exact W4-2 calendar-time convention (verify from implementation), w_raw(t) = 2^(-age(t)/half_life), with age measured relative to each fit cutoff. Normalize to mean one separately over market training dates and stock-relative training rows. Use the same date weight for every stock on a given date before normalization. The market fit has one loss contribution per date; do not duplicate market rows by stock count. Neither component is weighted by absolute returns in this experiment. Fit preprocessing without weights.

A: predict 1 iff reconstructed expected return > 0, else 0.
B: reproduce the original L3/W3/W4 TAIEX-conditioned return threshold exactly, including strict comparison and missing-TAIEX fallback. Compute its training-dependent scale from the unweighted mean absolute original realized stock return over the relevant eligible training rows (not residual returns, not market returns, not weighted returns), per the verified existing implementation. Record the exact formula and value for each cutoff. The four arms must have identical B thresholds for the same cutoff. Do not apply separate B thresholds inside each component.

## 6. Historical simulations and frozen 2026 fits

Primary historical evaluation: reproduce the exact W3/W4 October-refit simulations in 2023, 2024 and 2025, including the original training start, October cutoff, subsequent evaluation dates, target keys and equal-year aggregation. Do not substitute full-year expanding-window scores for these shorter historical replay scores. Include previous year-end L3-B, uniform October W3-2-B and all W4 half-lives on the same matched dates. Reuse saved predictions when their manifests and keys match; otherwise reproduce from verified artifacts. Do not choose architecture or weights on the evaluation outcomes.

Final exploratory fits: train the four reusable component models (two market and two stock) through October 31, 2026 only. Freeze preprocessors, models, feature definitions, weight policy and B threshold scale. Compose four C1 arms from these artifacts. No November/December observations enter fits, preprocessing, or threshold estimation. Do not report Phase 1 generalization scores or use Phase 1 as a holdout because it overlaps these training datasets.

## 7. Phase 2 matched evaluation

Use the same corrected importer and local scoring procedure as W3/W4. Preserve the exact prior five saved-template dates and twelve roster dates as locked comparison scopes; identify the actual dates from the prior manifests. Extend to newer completed sessions as a separate clearly labeled scope only when complete data are available. Never infer missing outcomes or treat roster reconstruction as an official submitted template. If a C1 arm cannot predict/score a date, report coverage and compare ALL arms on the same eligible dates; show original-scope results where possible and do not compare totals over unequal dates.

Compare corrected L3-B, W3-2-B, W4-1-B, W4-2-B, W4-3-B, W4-4-B, and all C1 B arms. Retain original active L3-B as a separately identified reference where its existing results are available. Report A arms as secondary diagnostics. All November and already inspected outcomes are retrospective development evidence, not independent confirmation. Official uploads and local scores must remain separate.

Use the published score mean[(2*yhat-1)*r] per day on the 50 stocks, and sum daily scores for the cumulative Phase 2 metric. Report average daily scores too. No missing-row denominator changes for full-session official-style scores. Use the previous local evaluator reconciliation and flag any uncertainty.

## 8. Diagnostics and reporting

For each historical year and replay scope report:

- Daily scores, cumulative and average daily scores, historical equal-year mean, matched key/date coverage, prediction-up rates, direction accuracy and worst day.
- Paired differences and the existing paired date-block bootstrap procedure for historical comparisons, with explicit settings and intervals. For short Phase 2 samples, report descriptive paired uncertainty and leave-one-date-out sensitivity; treat intervals as unstable, not definitive significance tests. Include fixed exclusions of November 16 and 19 as diagnostics and leave-one-date-out ranges, without removing dates from primary results.
- Market-direction and stock-selection score decomposition using the existing definition: mean(s)*mean(r) + population covariance(s,r), s=2*yhat-1. Compute on identical evaluation keys. This scoring decomposition is distinct from the model's predicted return decomposition.
- Market model forecast versus realized target-basket return (MAE, correlation, directional accuracy, predicted and actual daily means). Stock model residual forecast versus realized within-roster residuals (RMSE, MAE, daily cross-sectional correlation where defined). Explain how incomplete outcome dates are handled; avoid claiming metrics on unavailable outcomes.
- Compare C1-0 vs matched W3-2 for the architectural effect. C1-1 vs C1-0 isolates weighting the market component; C1-2 vs C1-0 isolates weighting the stock component; C1-3 vs both singly weighted arms assesses joint effects. Report paired contrasts and interaction contrast C1-3 - C1-1 - C1-2 + C1-0 on matched scores; descriptive only given small samples. Compare C1-3 against W4-2 to distinguish decomposition from weighting the original single model.
- Per-component sample counts, effective sample sizes (sum(w)^2/sum(w^2)), feature missingness, target roster aggregate coverage, coefficient diagnostics and training/inference time. Do not claim independence of stock rows for uncertainty calculations.
- Verify mean predicted relative return is zero and mean reconstructed predicted return equals predicted market return, within floating point tolerance.

## 9. Manual prospective shadow workflow

Extend the existing manual W4 shadow workflow to generate C1-0/1/2/3-B forecasts on future eligible sessions, alongside the existing frozen models, using one run with the existing F0 acquisition policy. Save before the official 09:00 Taipei deadline, with official template date and order, model/input hashes, prediction creation timestamp, cutoff, and 50 binary predictions. Keep replay outputs separate from genuinely pre-deadline shadow outputs. Never backdate or relabel retrospective predictions. Score after outcomes arrive with no changes to stored predictions. No overnight scheduling, cloud dependency, or automatic submission. The previously predefined W4-1-B remains primary shadow candidate; C1-1 is primary only within this exploratory branch. Do not switch the active model.

## 10. Deliverables and tests

Use a new isolated experiment directory, e.g. members/zhenci/cross_sectional/c1/ (adapt to existing repository conventions without altering shared code). Include README with exact commands, config, train.py, generate_predictions.py, score.py or compatible wrappers, frozen artifacts and manifests, historical/Phase 2 prediction CSVs, daily score tables, component diagnostics, shadow integration and C1_EXPERIMENT_REPORT.md. Store intermediate continuous predictions and component values, not just binary decisions. Use deterministic seed/settings consistent with the repository, test repeat fits and inference for reproducibility, report actual results rather than promised outputs.

Tests must cover market/relative target identity, correct roster aggregation independent of label availability, one market row per date, training-only fitting and weight normalization, cutoff boundaries, closure and suspended-stock handling, missing inputs, correct centering without outcome access, shared threshold equality, exact keys and order, score decomposition identity, and complete 50-value binary template validation. Add a synthetic leakage test that changes evaluation realized outcomes and verifies identical prediction features and predictions. Run existing relevant regression tests as well.

Do not edit shared F0, original data, README.md/AGENTS.md at repository root, teammate files, or existing frozen artifacts. No automatic uploads, no changes to the active L3-B deployment, no additional half-life search. If a prerequisite fails, report the specific blocker and complete unaffected work rather than inventing data or changing the research design silently.
