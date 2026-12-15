# External Information Track — Midnight Cutoff, M1-Lag and MOPS Feasibility

## 1. Objective and scope

Revise the external-information research track to fit a manual late-night Phase 2 workflow. The user will run inference shortly after midnight, submit the CSV, and shut down the computer. No overnight monitoring, scheduled jobs, cloud infrastructure, morning collection, or daily model retraining is required.

The scientific objective remains to test whether new public information improves the existing return-weighted Logistic Regression (L2) model without changing its training formulation.

Proceed on two independent branches:

- **M1-Lag:** Reuse the completed TAIFEX archives to investigate a lagged overnight TX feature block that can be obtained before midnight.
- **N1-MOPS:** Investigate historical official company announcements as a replacement for the infeasible FinMind general-news backfill. If approved, study announcement frequency before sentiment.

Keep the original prediction-date overnight M1 experiment suspended. Keep FinMind N1, sentiment N2 and combined NM1 deferred. MOPS announcements are not equivalent to general financial news; distinguish the source and experiment identifiers explicitly.

## 2. Read existing material and preserve work

Inspect the actual repository and course brief. Read the existing feasibility reports, original external-information proposal, M1 pilot README, historical archive audit, coverage table, reconciliation results, live collector, scheduler scripts, availability policy and L2 implementation/artifacts. Resolve paths from the repository rather than assuming the files are present at a particular path.

Reported completed M1 work: six 2020–2025 annual archives downloaded, valid selected overnight TX OHLCV on 1,459 stock trading dates, 59 archive/daily report comparisons matching exactly, 13 tests passing, and two live collector smoke tests completed after the old 08:30 cutoff. Verify these against saved outputs. These facts establish data existence and sampled archive consistency, not historical publication times or live/archival version equivalence.

The five-day morning timing pilot is pending. The scheduler preview reportedly registered no jobs. Do not register any jobs. If previously registered pilot-specific jobs are found, report their exact names and status; provide a targeted disable command for user review rather than changing unrelated scheduler settings. Preserve the original pilot scripts, logs and archives.

Create a separate directory, e.g. `members/zhenci/external_information/midnight/`, with `m1_lag/`, `n1_mops/`, `policy/`, `tests/`, and `outputs/`. Reuse cached data and code without modifying earlier experiments. Do not modify shared F0, root README.md, AGENTS.md, existing XGBoost/L1/L2/L3 artifacts, other members' files or current team deployment settings. An experiment-local README is allowed.

## 3. Fixed midnight availability policy

For target stock trading date `t`, define the **exclusive external-information cutoff**:

```python
cutoff = datetime.combine(t, time(0, 0), tzinfo=ZoneInfo("Asia/Taipei"))
```

Use this exact policy in historical training, validation, Phase 1 replay and future Phase 2 inference. For example, a December 1 prediction can use information publicly available before December 1 00:00 Taipei time. Information first public at exactly 00:00 or afterward is excluded. For Monday predictions the cutoff is Monday 00:00, not Saturday 00:00; weekend announcements may be eligible.

The official Phase 2 deadline remains 09:00 on `t`. Run manual inference after midnight and before the deadline with adequate processing/upload time. Do not use the actual execution time as the feature cutoff; rerunning later must not extend the eligible information set. Refuse an early run for that target date if the cutoff has not occurred. Refuse deployment if the deadline has passed. Historical replay must use an explicit target date and must never confuse today's retrieval time with historical availability.

Keep F0's existing information availability rules unchanged; this new cutoff applies to new external features. Do not relax F0 timing restrictions.

For each external record retain source, canonical ID, event time, publication time if documented, first-public/observed availability evidence, version or content hash, retrieval completion time, timezone, target date, and eligibility status. Use timezone-aware timestamps and consistent UTC comparisons. A date label or session end is not a publication timestamp. A current fetch of a historical row does not prove historical availability. A post-midnight fetch is usable only if evidence establishes that the relevant record version was public before cutoff. A capture after midnight cannot by itself prove this. Do not assume a later revised record is identical to its pre-cutoff version.

Document distinct statuses for known eligible, known late, unverified timing/version, scheduled absence, incomplete source coverage, invalid record and acquisition failure. Unknown or invalid information is not a valid zero. Never use post-cutoff information to fill a missing pre-cutoff feature.

Write a new `policy/MIDNIGHT_AVAILABILITY_POLICY.md` that supersedes the old 08:30 rule for these new branches only. Preserve the old policy as historical documentation.

## 4. M1-Lag — reuse the historical futures work

### 4.1 Fixed date and contract selection

Keep the initial M1 feature definitions and predetermined nearest eligible outright monthly TX contract rule. Use official exchange trading dates, the actual published expiration calendar, and the selected `盤後` (after-hours) row. Reject spreads, weekly instruments, conflicting duplicate keys, malformed OHLCV, and combined/regular-session data. All OHLCV must come from one contract and one session. Do not choose contracts based on future volume.

For target date `t`, select the **immediately preceding official TX trading date strictly earlier than `t`**, determined from the exchange calendar independently of the availability of individual archive rows. Use its completed overnight session only if its session end and report version are eligible before `cutoff(t)`. This is a predetermined one-exchange-session lag, not a search for the most favorable available row. If the selected date or contract is missing or unverified, mark the block unavailable. Do not silently backfill from another date. Record actual calendar-day age, session bounds, official exchange trade date, selected contract and rollover status for audit (not additional predictors).

The old M1 selected the overnight row with trade date `t`; **M1-Lag must never use that row**, even if it begins on the preceding calendar day. It is generally incomplete at midnight. For a normal Monday prediction use the preceding Friday's official trade-date overnight row, not Friday night's session attributed to Monday. Validate holidays, exceptional closures, exchange-calendar differences and contract expirations. Do not implement this as a blind `.shift(1)` on a possibly incomplete stock or futures table.

Audit the first 2020 target date separately; acquire any necessary preceding-year boundary row/calendar evidence using public routes only if permitted, or mark missing. The original 1,459-date coverage is for M1's original mapping, not proof of complete M1-Lag coverage.

### 4.2 Fields and feature block

Reuse the canonical archive parser and validation tests. Verify live `Last` versus archive `Close` and all OHLCV semantics. Prefer dated official downloads for the selected prior trade date, since the latest-only API may be stale or may omit that date. If using the latest API, require the exact date, contract and session key. Do not accept HTTP success as proof of a valid row.

Append only four logical features to F0:

```python
# O, H, L, C, V refer to the same eligible lagged overnight TX row.
tx_lag_overnight_return = (C - O) / O
tx_lag_overnight_range = (H - L) / O
tx_lag_overnight_volume_log1p = np.log1p(V)
tx_lag_overnight_missing = int(not eligible_valid_row)
```

When the row is unavailable, leave the three numerical fields missing and set the indicator to 1. Use one shared futures observation per target date across all stocks. Preserve all original stock-date keys. No additional features, futures basis, regular-session OHLC, options, positions or changes to the TAIEX rule during this experiment.

### 4.3 Midnight availability and licensing gate

Reuse the six annual archives and 59 sampled comparisons rather than redownloading them wholesale. Recompute the date mapping and coverage for M1-Lag. Verify exact selected prior-date rows in bounded 2026 dated-download and live probes. Investigate official documentation or written TAIFEX clarification establishing publication after the relevant session and before the next target midnight, and whether values can be revised. A 07:00 estimate for a separate commission merchant report is not evidence for this report.

Use the official references from the audit:

- https://www.taifex.com.tw/cht/3/dlFutDailyMarketView
- https://openapi.taifex.com.tw/swagger.json
- https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl
- https://data.gov.tw/dataset/11319
- https://data.gov.tw/license

Check archive and live-path license/retention conditions independently. Attribute the source, avoid redistribution if terms are unresolved, and do not use paid tick datasets. Record the exact evidence, scope and remaining assumptions. Do not fabricate historical release timestamps. If historical timing/version evidence remains insufficient, mark the branch conditional; do not present it as point-in-time cleared or train an official candidate. A more conservative additional lag is a separate proposal requiring review, not an automatic workaround.

### 4.4 Manual smoke-test path

Implement a one-shot command (actual filename/CLI to be documented) accepting a target date and an explicit replay or live mode. It should fetch only the necessary prior-date public report, validate the key, enforce the cutoff evidence policy, calculate the block, and save a local audit manifest subject to licensing. Provide an offline fixture mode for tests. No scheduled jobs, persistent polling or automatic uploads. Use bounded timeouts/retries and cache permissible data. If a report is obtained after midnight, do not mislabel it as a pre-midnight capture.

A manual pre-midnight observation during the user's normal computer use can provide evidence for that particular row/version; it is optional, not a daily operational requirement. No five-morning pilot is required for the lagged design. Report evidence gaps honestly.

## 5. N1-MOPS — official announcement feasibility

Investigate this independently of M1-Lag. The previous FinMind audit reported one stock/day per free request, sparse historical probes and unresolved timestamp semantics. Do not initiate its full backfill or use a paid tier.

Start from:

- MOPS: https://mops.twse.com.tw/
- TWSE official disclosures: https://data.gov.tw/en/datasets/18415
- TPEx official disclosures: https://data.gov.tw/dataset/18418

Determine whether these endpoints are current snapshots or historical archives, and identify documented public historical query/download mechanisms, if any. Verify TWSE and TPEx coverage, 2020–2025 history, 2026 access, stock-code mapping, historical pagination/completeness, original public announcement time and timezone, correction/retraction semantics, and caching/redistribution rights. Do not assume that a current open-data feed provides six years of history. Do not bypass access controls, quotas or website terms.

Use a bounded stratified audit of representative stock IDs and dates across exchanges, industries and years, chosen independently of returns. Include weekend/holiday boundaries and correction examples if available. Estimate realistic request counts, data volume, runtime and manual midnight deployment feasibility. Report empty results as unknown coverage unless complete retrieval is verified. Avoid bulk acquisition until the user reviews feasibility.

If feasible, propose the following minimal frequency block (do not fit yet unless the later gate is explicitly cleared):

| Feature | Definition |
|---|---|
| `mops_count_1d` | Unique eligible company announcement events in [cutoff - 24h, cutoff) |
| `mops_count_3d` | Unique eligible events in [cutoff - 72h, cutoff) |
| `mops_count_5d` | Unique eligible events in [cutoff - 120h, cutoff) |
| `mops_missing_1d` | Incomplete/unknown/failed coverage for the 24h window |
| `mops_missing_3d` | Incomplete/unknown/failed coverage for the 72h window |
| `mops_missing_5d` | Incomplete/unknown/failed coverage for the 120h window |

Use calendar-day windows ending at midnight and per-stock announcement records. A confirmed complete zero-event window gets count 0 and missing flag 0. An incomplete or unknown window gets missing count and flag 1, not a partial count masquerading as complete. Deduplicate by stable event identity; document how corrections and revisions are represented as separate timestamped events without double-counting syndicated duplicates. Never use a later correction's content for an earlier cutoff. Record partial counts as diagnostics only. No feature/window selection based on stock outcomes. Raw counts are the initial representation; do not add log-count duplicates or further windows during this arm.

Defer sentiment until the source passes coverage/availability checks. The proposed local Chinese classifier `bardsai/finance-sentiment-zh-base` has unresolved training chronology and Traditional Chinese suitability per the prior audit. Do not assume it is eligible merely because inference is local. Do not use external LLM or translation APIs. If later approved, N2-MOPS must add sentiment to the exact same N1-MOPS data/keys with a pinned checkpoint, tokenizer, label mapping and documented cutoff. Keep NM1 deferred until both independent branches qualify.

## 6. Downstream experiment protocol (after data gate)

The current task is acquisition/availability feasibility and implementation of the manual collector. **Do not train any stock prediction models or generate official submissions in this run.** Report each branch independently and request review of evidence before full collection/model fitting. Preserve the existing team deployment.

For the later M1-Lag and N1-MOPS model experiments, use the exact archived L2 recipe as a fixed control:

- Original F0: 21 logical features, 19 numeric + stock ID and weekday; no changes to the shared preprocessing or time policy.
- `LogisticRegression`, L2 penalty, C=1.0, lbfgs, max_iter=1000, tol=1e-4, intercept, no class weighting; verify installed API and existing settings.
- Binary target `int(adjusted_close > adjusted_open)`. Training weights `abs(r) / mean_train(abs(r))`, where `r = (adjusted_close - adjusted_open) / adjusted_open` is the official decimal return. Verify finite weights, positive denominator and label agreement. No weighted preprocessing.
- Fit median imputation, numerical scaling and encoding on training data only. Define all-missing columns as coverage failures requiring review. Preserve evaluation rows and distinguish genuine missing observations from source unavailability.
- Original 100-stock training and 50-stock evaluation universe. Expanding folds: 2020–2022 -> 2023; 2020–2023 -> 2024; 2020–2024 -> 2025. Seed 42 where applicable. January–May 2026 excluded from fitting/preprocessing/model selection. No hyperparameter or threshold search.
- One fitted model per feature arm/fold; rule A predicts up if weighted score > 0.5; rule B uses original TAIEX thresholds 0.525 after negative prior return, 0.475 after nonnegative prior return, 0.5 missing. Strict comparison. The weighted score is not an ordinary direction probability.

| Arm | Additional features | Matched controls |
|---|---|---|
| L2-A/B | None | Archived full-history L2 |
| M1-Lag-A/B | Four lagged overnight TX fields | L2-A/B respectively |
| N1-MOPS-A/B | Announcement frequency/coverage block | L2-A/B respectively |
| N2-MOPS-A/B (deferred) | N1-MOPS + sentiment | N1-MOPS-A/B and L2-A/B |
| NM1 (deferred) | Approved futures + news/announcement blocks | Both single-block arms |

Use identical evaluation keys and scoring. If coverage requires a shorter history, predeclare a separate matched F0-only L2 control on identical shortened periods before inspecting performance. Do not silently shorten folds or compare incomparable scores.

Report official score per year, equal-year mean, paired differences, date-block bootstrap confidence intervals, daily and four-month scores and worst window, up rates, accuracy, AUC, daily cross-sectional Spearman, market-direction and stock-selection decomposition, feature coverage, coefficients and block logit contributions, convergence and operational runtime. Futures fields are common across stocks per day; do not treat 50 stock observations as independent evidence of a market signal. Retain original predictions and references (L2-B historical 0.00054920 and reported Phase 1 +0.000659). Phase 1 is an examined development benchmark; no leaderboard tuning. Any future deployment needs approval, frozen training through December 2025, validated keys, timestamped artifacts, and a predefined frozen L2-B fallback when external acquisition/eligibility fails. Do not replace the current Phase 2 team model automatically.

## 7. Tests and deliverables for this run

At minimum test: exclusive midnight boundary (including exactly 00:00); timezone normalization; different run times with identical eligible snapshot; pre-cutoff unverified/revised records; Monday/holiday/cross-year mapping; expiration and deterministic missing row behavior; rejection of target-date overnight and regular rows; stale latest API; invalid and duplicate OHLCV; no future imputation; 24/72/120h announcement windows; duplicate/correction handling; complete zero vs unknown/partial data; stock-date key preservation; manual live/replay separation; no scheduled tasks.

Produce:

- `policy/MIDNIGHT_AVAILABILITY_POLICY.md`
- `m1_lag/outputs/M1_LAG_AVAILABILITY_AUDIT.md`
- `m1_lag/outputs/M1_LAG_HISTORICAL_COVERAGE.csv` (keys, mapping, statuses; only permitted fields)
- `m1_lag/outputs/M1_LAG_MANUAL_SMOKE_TEST.md`
- `n1_mops/outputs/MOPS_SOURCE_FEASIBILITY.md`
- `n1_mops/outputs/MOPS_COVERAGE_PROBES.csv` (permitted metadata)
- `outputs/MIDNIGHT_EXTERNAL_INFORMATION_REPORT.md`
- Experiment-local README with exact one-shot commands, test results, limitations, source references and proposed next action.

Record what was reused, what was newly verified, what is unverified, and whether each branch is eligible, conditional or blocked. Include actual observed request results and costs/quotas where available, not guessed results. Store no secrets and do not commit bulk raw data or checkpoints. If license/availability blocks an arm, preserve the independent feasible branch.

## 8. Execution order and stopping point

1. Inspect existing artifacts and confirm no scheduled collection is needed.
2. Implement the new midnight policy and boundary tests.
3. Reuse TAIFEX archives, construct lagged date/contract mapping, audit coverage and publication/version/license evidence, implement the manual one-shot collector and test it with fixtures and bounded legitimate requests.
4. Audit MOPS historical availability and announcement semantics using bounded probes.
5. Produce the reports and stop. No full news backfill, model fitting, candidate CSV generation or competition upload.

The operational requirement is non-negotiable: the user must be able to run the eventual frozen model manually after midnight, submit once, and shut down the computer. Maintain academic reproducibility and point-in-time integrity without background collection. Do not claim that a fixed cutoff automatically solves data revisions or historical availability.
