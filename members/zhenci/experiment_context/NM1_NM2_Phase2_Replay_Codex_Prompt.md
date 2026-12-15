# NM1 / NM2 combined external-information ablation and completed Phase 2 replay

## 1. Authorization and scope

Implement the combined numerical and textual feature experiments now, and retrospectively evaluate frozen candidates on completed Phase 2 competition sessions. Reuse existing acquisition pipelines, feature matrices, cached title sentiment and trained artifacts wherever possible. Do not repeat broad feasibility audits; perform targeted alignment, integrity, availability and scoring checks as part of implementation. Return partial results if a source blocks a branch. Do not fabricate coverage, predictions, prices, scores, or submission receipts.

Read the course brief, existing L2, M1-Lag, N1-MOPS and N2-MOPS implementations and reports (especially `MOPS_ABLATION_SUMMARY.md`), prior midnight availability policy and previous experiment prompts. Resolve actual repo paths, schemas and exact model configurations from artifacts. Use an experiment-local directory under `members/zhenci/external_information/midnight/` (e.g. `combined/` and `phase2_replay/`), respecting the existing layout. Keep previous results immutable. Do not modify shared F0, root README.md or AGENTS.md, teammates' files, original model artifacts or the active Phase 2 deployment. No scheduled jobs, cloud infrastructure, paid services, external inference APIs, automatic uploads or changes to deployment.

## 2. Frozen feature arms and comparisons

| Arm | Feature set | Logical fields |
|---|---|---:|
| L2 | F0 | 21 |
| M1-Lag | F0 + 4 lagged TX features | 25 |
| N1-MOPS | F0 + 6 disclosure frequency/coverage fields | 27 |
| N2-MOPS | F0 + same 6 disclosure fields + 9 title sentiment fields | 36 |
| NM1 | F0 + same 4 lagged TX + same 6 disclosure fields | 31 |
| NM2 | F0 + same 4 lagged TX + same 6 disclosure fields + same 9 sentiment fields | 40 |

Only NM1 and NM2 are new model arms. Use exact existing feature names, definitions, missingness, source selection, text representation, NLP checkpoint/revision, inference settings and cached probabilities. Do not silently change any existing feature. Counts above are logical fields, not one-hot encoded dimensions. Verify block equality against prior artifacts by stock/date keys and values (including NaNs). If artifacts disagree with these stated contracts, document the discrepancy and resolve using the archived implementations before training; do not redefine silently.

M1-Lag: immediately preceding official TX trading date under the archived alignment rule, same eligible outright monthly contract selection, overnight return, overnight range, log1p(volume), missing flag. Do not use the prediction-date overnight session or switch to a regular-session return. Use actual exchange calendars.

MOPS: 1/3/5 calendar-day windows, count and missing flag per window; mean positive and negative title probabilities and sentiment-availability flag per window. Reuse same complete-zero vs unknown-coverage distinction and revision logic. No new checkpoint, bodies, event types, text transformations or weighting. Preserve known missing values. No all-missing feature block may masquerade as a successful new data evaluation.

For every date t, the new external information cutoff is C(t)=00:00:00 Asia/Taipei on t, exclusive. MOPS windows are [C(t)-w days,C(t)). Shared F0 remains exactly unchanged, with its own existing availability rules. Filter every historical date separately. Never substitute a current snapshot for a historical report. Historical publication times and revisions remain unverified; dated official archives and disclosure timestamps are historical proxies only where previously accepted for exploratory research. Exclude known post-cutoff records/versions, and flag unknown timing. Do not assert point-in-time eligibility. Preserve original uncertainty and source retention/redistribution restrictions. The N2 checkpoint was released after the 2023 validation period began; NM2 inherits N2's retrospective status. Confirm exact checkpoint chronology; release date is not proof of training corpus cutoff. For 2026 replay, check whether checkpoint existed before each replay date, and report any residual training-data contamination risk. No claim that it was actually deployed then.

## 3. Historical training and validation

Keep exact L2 protocol: original binary label int(adj_close > adj_open), decimal intraday return r=(adj_close-adj_open)/adj_open; training weights abs(r)/mean_train(abs(r)), zero return weight zero; train-only unweighted numerical median imputation and StandardScaler, original categorical encoding/unknown handling, inf to NaN; same 100-stock pooled training universe and 50-stock evaluation universe. No evaluation row drops, no fitting on evaluation observations. Use archived LogisticRegression settings (L2 penalty, C=1, lbfgs, max_iter=1000, tol=1e-4, intercept, no class weights, seed 42 where applicable); verify archived recipe and report discrepancies. Preserve actual stored date keys and feature order.

Folds: train 2020–2022 -> validate 2023; train 2020–2023 -> validate 2024; train 2020–2024 -> validate 2025. Equal-year mean official score. One fit per new arm per fold. Produce A and B from the same fitted model: A strictly p>0.5; B exact archived TAIEX rule (0.525 if eligible previous TAIEX return negative, 0.475 if nonnegative, 0.5 if missing, strict >). Do not replace TAIEX rule with TX or tune thresholds. Keep January–May 2026 and all later outcomes excluded from all fitting, preprocessing fitting and selection. No model/feature/window/ensemble search. Reuse prior matched predictions, and reproduce controls only when necessary to verify keys and recipe. If abbreviated coverage forces a different design, declare dates and keys independent of scores, produce matched controls, and label results separately. Do not compare abbreviated metrics directly with full-history metrics.

Primary comparisons (for both A and B): NM1-L2, NM1-M1-Lag, NM1-N1; NM2-NM1, NM2-N2, NM2-L2. Compare NM2-M1-Lag as the full added disclosure block. Report differences by year and equal-year mean, paired date-block bootstrap intervals using archived methodology, worst four-month score, daily/monthly diagnostics, accuracy, ROC AUC, predicted-up rates, coefficients/block logit contributions and fit/inference runtime. Use daily decomposition mean(s*r)=mean(s)*mean(r)+population covariance(s,r), s=2*yhat-1, to examine market-direction and stock-selection contributions. Complementarity is a hypothesis, not an expected result. Report any ranking or stock-selection degradation, missingness and uncertainty. Do not infer a significant gain merely from positive point estimates or overlapping/unpaired intervals. Date, not individual stock, is the dependence/pairing unit.

## 4. Freeze candidates and Phase 1 replay

After configuration and historical validation are fixed, fit NM1 and NM2 once each on original eligible training observations through 2025-12-31. Preserve model, preprocessing, features, dependency versions, training keys and hashes. Existing arms should use their original saved frozen models; if absent, reproduce exact training recipe, log regeneration and verify prior predictions where possible. Never refit on 2026 outcomes.

Predeclare B as the replay rule for all six arms, consistent with prior Phase 1 candidate policy. A is historical-only for this task; no selecting A/B after seeing 2026 scores. Generate the new NM1-B/NM2-B Phase 1 CSVs (exact official template, 50 stocks x 84 dates June 1–September 30 2026, 4,200 binary predictions). Use same legitimately available realized returns and local scorer as earlier, only after predictions are frozen. Compare to prior B scores on identical keys. Verify actual recorded server scores against local scores for identical historical submissions if receipts available; L2-B rounded agreement is preliminary evidence, not proof of exact server equivalence. No submission uploads or hidden-label inference. Phase 1 is already-examined development data.

## 5. Completed Phase 2 replay — the new evaluation

### 5.1 Scope and artifacts

Freeze the intended window now: scheduled competition trading dates November 16–20, November 23–27 and November 30, 2026, inclusive (11 scheduled dates, 550 stock/date keys if all complete). Verify actual sessions, templates and available realized prices. Do not add December sessions to this run even if execution occurs later. Do not include ordinary/pre-competition sessions in the primary cumulative comparison. Do not assume all finished sessions have been scored by the administrator. Record which dates are completed, locally evaluable and officially scored separately. Use the official per-session stock list and exact stock/date keys. Preserve all 50 rows per date. No partial-day mean disguised as a competition score.

Create replay predictions for L2-B, M1-Lag-B, N1-B, N2-B, NM1-B, NM2-B using the frozen models above. Reuse original F0 historical/live fetch logic where appropriate, but reconstruct as-of each date rather than use today's latest row. All external blocks must be date-aligned and adhere to Section 2. No new feature design, threshold changes, model fitting, fallback changes or score-driven candidate selection. Record hashes and freeze predictions before joining realized returns. Keep data acquisition, feature/prediction generation and outcome scoring separate stages. Actual model availability in the past is not implied by frozen retrospective replay; some candidates were developed later.

### 5.2 Acquire date-specific replay inputs

Obtain date-keyed historical raw price/volume, institutional/global series needed by the existing F0 logic (including required warm-up), archived lagged TX rows, and eligible MOPS disclosures for each replay session. Use previously saved as-of captures where possible; otherwise acquire dated official/public history through the same trusted sources used earlier. Annual 2020–2025 TX archives cannot supply 2026 rows: use existing 2026 cache or official date-range reports and same contract selection. A latest-only live API is not a historical archive. Do not query today's live snapshot and attach it to all previous dates. Include adequate MOPS five-calendar-day history before the first replay date and weekend/holiday disclosures; include prior futures date and F0 history/warm-up. Reuse sentiment cache, run exact same frozen local classifier for newly eligible titles. Use bounded requests and permitted caching. Respect public access and retention terms. No new NLP model.

For each stock-date or date-level block, record source, observation date, publication/first-public/version time where known, retrieval time, hash, availability class and missingness. Distinguish contemporaneous snapshot vs later date-specific archive vs unverifiable history. Apply strict original lag rules for each F0 input, the fixed midnight external cutoff, and never use target-date adjusted close/open as features. When adjustment methodology can depend on later corporate actions, check for leakage in historical predictor inputs and report uncertainty. Known future information is excluded even if today's provider includes it. Do not use current corrected disclosure title for a date before correction unless original eligible content can be established. Retrospective archive availability proxy may be used only under the existing exploratory policy, explicitly flagged, not represented as verified point-in-time data. Do not silently change missing-data semantics or fill with future values. Preserve unknown vs true zero. If required source history cannot be obtained, report coverage and actual blocker; do not invent full coverage. If a candidate's feature block is materially absent, mark replay degradation and don't portray it as equivalent to live execution. No ad hoc fallback to L2 in primary research metrics.

### 5.3 Realized outcome data and evaluator

Use legitimately available actual adjusted opening/closing prices for the exact 50 stocks and completed dates, preferably same source/adjustment method as verified local Phase 1 evaluator. Document source and whether equivalent to official server price conventions; do not assume exact agreement. Outcomes are scoring-only, never feature inputs for that date, selection or training. Past prices may be used as later-date lagged predictors only under existing F0 policy.

Verify all 50 unique expected keys per date, finite positive adjusted opens and finite closes/returns, binary predictions, exact alignment and no missing/extra/duplicated/reordered template entries. Use signed int/float predictions (no uint underflow). Daily score S_t=mean_i((2*yhat_i,t-1)*r_i,t), r=(adj_close-adj_open)/adj_open. Cumulative competition score=sum_t S_t, not mean over all 550 rows. Average daily score=mean_t S_t (equivalent pooled score only for equal complete 50-stock days). For 11 complete days, cumulative=11*average. Keep full precision for calculations; round only display. No fabricated zeros for unknown prices or unavailable predictions. Missing official submissions are handled by the competition server's all-down rule; that is not a replay model's missing-data rule.

Primary comparison uses the same complete, evaluable dates across all six arms. If not all 11 are available, list excluded dates/reasons, report common-date coverage and label cumulative score as partial-window. Separate each arm's available-date diagnostics if useful; never rank totals over different day sets as comparable. Do not use outcomes to choose which dates to include. Separate local completed-session window from official scored-session subset for comparing actual team totals.

### 5.4 Actual submissions vs hypothetical replay

Where the user already has official Phase 2 submission CSVs and recorded daily scores, optionally reproduce local scores for the exact submitted files. Do not access team accounts or submit anything automatically; use authorized local artifacts, ask the user to provide missing receipts if necessary, and continue retrospective work. Actual competition leaderboard uses latest valid on-time team upload per competition session (or system-generated all-down when no valid submission); historical/superseded uploads are not counted. Verify current/counted status and exact CSV before comparing a team cumulative score. If not available, clearly state official comparison unverified. Never confuse hypothetical replay with recorded submissions. A model built now and scored on earlier dates is counterfactual research, not actual competition performance. A rounded score match on one file is insufficient to certify all scoring. Report differences versus displayed precision and any known mismatch.

### 5.5 Replay outputs and interpretation

Report each date's score and cumulative curve for the six B candidates; average daily and cumulative score; differences vs L2-B on matched dates; incremental comparisons NM1 vs M1-Lag/N1 and NM2 vs NM1/N2; predicted-up rate, accuracy, market-direction and stock-selection decomposition, and daily data coverage. Include number of winning/losing days vs L2-B, worst day and leave-one-date-out sensitivity (diagnostic only). If reporting uncertainty, emphasize very small 11-day sample and serial dependence; no reliable superiority claim from short replay or naive independent-stock intervals. Report all dates, not just wins. Do not use Phase 2 outcomes to tune or select configurations; results are newly examined development diagnostics, not untouched prospective test evidence. Keep L2-B as research reference and preserve active team deployment. No automatic official candidate recommendation solely from replay ranking.

## 6. Reference figures to reconcile with existing artifacts

| Arm | Historical mean A | Historical mean B | Local Phase 1 B |
|---|---:|---:|---:|
| L2 | 0.00054579 | 0.00054920 | 0.00065930 |
| M1-Lag | 0.00070096 | 0.00063678 | 0.00056841 |
| N1 | 0.00053254 | 0.00052586 | 0.00069810 |
| N2 | 0.00056114 | 0.00059210 | 0.00047359 |

These are user-reported values; verify underlying artifacts and exact matched keys rather than hardcode results. N2 is retrospective. M1-Lag and MOPS historical availability and revision evidence remain incomplete; retention terms may restrict artifacts. Preserve caveats for NM1 and NM2. No additional extensive deployment audit is required for this exploratory offline work, but no competition eligibility claim or upload is authorized.

## 7. Tests and deliverables

Test feature block identity and order, unique stock/date joins, TX trade-date/contract alignment, exact midnight boundary, 1/3/5-day windows and weekends, MOPS dedup/version/missing logic, stale latest-only responses, frozen sentiment mapping/cache, F0 lag invariants, train-only preprocessing and weights, exact prediction/template keys and binary values, signed score arithmetic, daily cumulative aggregation, common-date coverage, replay invariance to changing post-cutoff data and outcomes, and deterministic re-run of saved features/predictions. Report actual test results. Keep prior artifacts unchanged.

Produce experiment-local:
- `NM1_REPORT.md`, `NM2_REPORT.md` and `COMBINED_ABLATION_SUMMARY.md`, with matched historical results, uncertainty, diagnostics, frozen model manifests and reproducible commands.
- Frozen NM1-B/NM2-B Phase 1 CSVs and local evaluation manifest.
- `PHASE2_REPLAY_REPORT.md`, `PHASE2_REPLAY_DAILY_SCORES.csv`, `PHASE2_REPLAY_SUMMARY.csv`, `PHASE2_REPLAY_PREDICTIONS.csv` (model/date/stock/prediction, separate scoring-only outcome table), data coverage and provenance manifest, cumulative score plot or table, optional `PHASE2_ACTUAL_SUBMISSION_RECONCILIATION.csv` if receipts available.
- Source/cache references and hashes within retention rules; test logs and dependency/model versions.

In final report give one concise comparison table across historical mean B, local Phase 1 B, Phase 2 cumulative and average B on matched dates, with date counts and retrospective status. State how many of the 11 scheduled dates and 550 keys per arm were actually evaluable; include pending/unavailable dates, source uncertainties, exact official-score reconciliation status, and remaining blockers. No uploads, no new schedules, no model switching or deployment changes. Return for review before any further experiments or competition use.
