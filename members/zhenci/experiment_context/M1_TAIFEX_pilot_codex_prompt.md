# M1.0 — TAIFEX Overnight TX Futures: Historical and Prospective Data Pilot

## 1. Objective and authorization

Implement the bounded M1.0 data-acquisition pilot described in the reviewed feasibility reports. The objective is to establish whether overnight TX futures session summaries can become a reproducible, point-in-time feature block for the existing return-weighted Logistic Regression (L2) pipeline.

This stage has two independent components:

- **M1.0-A:** Download and audit the historical archives, validate coverage, contract selection, session alignment, and schema consistency.
- **M1.0-B:** Implement and test timestamped prospective capture of public overnight TX rows before 08:30 Asia/Taipei, and reconcile them against subsequently published archives.

Proceed with implementation and bounded public data acquisition now. Do not fit a stock prediction model, modify any existing predictor, generate new competition submissions, or upload anything to the competition site. Defer news, sentiment, N1, N2, NM1 and all other external feature experiments. Do not equate a successful prospective pilot with verified historical point-in-time availability.

## 2. Read the existing project material first

Inspect the repository and read these existing files under `members/zhenci/external_information/feasibility/`:

- `EXTERNAL_DATA_FEASIBILITY_REPORT.md`
- `TAIFEX_SOURCE_AUDIT.md`
- `DATA_AVAILABILITY_POLICY.md`

Also inspect the course brief (`final_project.pdf`), shared F0 availability policy, original stock trading calendar and L2 artifacts as needed. Verify exact paths rather than assuming repository layout. Preserve the original reports and all existing experiment artifacts.

The course brief allows public, reasonably reproducible features and restricts private or paid features unless shared with the entire class. The official Phase 2 deadline is 09:00 Asia/Taipei. The external-information track proposes an **exclusive 08:30 cutoff**, not an official exchange publication guarantee.

The Stage 0 audit found six successful dated CSV requests and six annual ZIP responses, but only the first four bytes of each annual ZIP were inspected. The public OpenAPI supplied session-level TX records after the sampled session; pre-08:30 availability and archive/live field equivalence remain unresolved. The original stock panel has 1,459 distinct trading dates across 2020–2025, 100 training stocks and 50 evaluation stocks. Verify these counts from the repository.

## 3. Repository organization and reproducibility

Create an independent directory under `members/zhenci/external_information/m1/pilot/`. Adapt filenames to repository conventions but keep the following logical separation:

```text
m1/pilot/
    README.md
    config/
    scripts/
    tests/
    data/
        raw_archive/
        raw_live/
        raw_dated/
        normalized/
    manifests/
    outputs/
```

Use versioned configuration, dependency information, reproducible commands, structured logs and explicit exit codes. Prefer lightweight CPU-based processing. Keep timestamps timezone-aware; store ISO 8601 UTC and Asia/Taipei representations. Record source URLs, request parameters, response metadata, retrieval completion time, SHA-256 hashes, parser version and selected contract/session keys.

Do not modify shared F0, root README.md, AGENTS.md, other team members' files, existing XGBoost/L1/L2/L3 implementations, frozen models, current Phase 2 deployment settings, or prior submissions. A README inside the new pilot directory is allowed. Do not commit raw bulk data, API secrets or large caches. Respect source terms; keep snapshots locally only where permitted and share reproducible scripts and permissible derived outputs. Do not bypass rate limits or access restrictions.

## 4. Public acquisition routes

Start from the routes already tested in the Stage 0 audit; verify their current behavior before relying on them.

- Dated and annual download form: https://www.taifex.com.tw/cht/3/dlFutDailyMarketView
- Form target observed in audit: `https://www.taifex.com.tw/cht/3/futDataDown`
- Dated requests previously used `down_type=1`, `commodity_id=TX`, empty `commodity_id2`, and matching `queryStartDate` / `queryEndDate` (`YYYY/MM/DD`).
- Annual requests previously used `down_type=2` and `his_year=2020` through `2025`. Inspect the actual form and preserve verified request parameters.
- Live OpenAPI specification: https://openapi.taifex.com.tw/swagger.json
- Candidate live endpoint: `https://openapi.taifex.com.tw/v1/DailyMarketReportFut` (no documented date parameter in the audit).
- Contract specifications: https://www.taifex.com.tw/cht/2/tX?menuid1=12
- Exchange market disclosure procedure: https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl
- Government data catalog: https://data.gov.tw/dataset/11319
- Open Government Data License: https://data.gov.tw/license

Verify licensing of both historical and live paths, including local caching and redistribution of snapshots. Do not confuse session-summary data with separately regulated or paid tick data. The 07:00 publication estimate cited in Stage 0 relates to a different commission-merchant report; do not apply it to this endpoint.

Use bounded requests, connection/read timeouts, limited retries with backoff, caching, and clear error logging. Inspect content length/type, archive integrity and actual schema, rather than treating HTTP 200 as success. Use official documented routes only.

## 5. M1.0-A — Historical archive audit

### 5.1 Download and parse

Download each of the six 2020–2025 annual archives once, subject to a documented storage/network budget. Inspect size and available storage first where possible. Stream downloads, write atomically, record completion/hash, validate ZIP integrity, and safely extract or stream contents. Reuse valid cached files on reruns. If a download cannot be completed, record it as incomplete, not absent data.

Inspect actual file encodings, delimiters, field names, numeric conventions and schema changes by year. Stage 0 observed CP950 dated CSVs with 19 header fields and an additional body field; drop that extra field only if verified empty. Preserve nonempty unexpected fields and flag schema mismatches. Do not silently coerce malformed prices, missing values or session labels.

Normalize the archive fields and live API fields to an explicit canonical schema, at minimum:

```text
trade_date, contract, delivery_month, session_code,
open, high, low, close_or_last, volume,
source_id, raw_record_hash, availability_status
```

Retain raw source fields separately. Archive close and live `Last` are candidate equivalents, not proven equivalent. Use exact decimal/integer normalization for reconciliation rather than permissive floating-point tolerances that could conceal revisions.

### 5.2 Session and contract selection

Use standard TX outright monthly contracts only. Reject weekly contracts, calendar spreads and other instruments. Select only `盤後` (after-hours) rows for the intended official exchange trade date; exclude `一般` (regular session) rows. Do not infer night-session date merely by subtracting a calendar day.

Use official futures and stock calendars, including weekends, holidays, typhoon/special closures, expiration exceptions and cross-year boundaries. A Friday afternoon night session can belong to the following Monday exchange trade date. Obtain preceding-year boundary evidence if necessary for the first 2020 observation. Keep the actual session start/end distinct from its official exchange trade date.

Freeze a deterministic contract-selection rule before looking at returns or performance: nearest eligible outright monthly TX contract known at the preceding regular futures session's close. A contract expiring during that preceding regular session is not eligible for its following night. Use the actual official expiration calendar, including exceptions. Verify eligibility/listing based on information available then, not subsequent volume or the presence of a favorable archive row. Preserve selected contract, selection reason, rollover flag and calendar evidence. If the predetermined row is absent or ambiguous, mark it missing; do not silently choose another contract.

All OHLCV fields must originate from the same contract and overnight session. Validate positive prices, high/low consistency, finite numeric fields, and nonnegative integer volume. Distinguish a valid zero-volume report from a missing or invalid row; if OHLC values are absent or unusable, do not construct the features. Flag duplicate keys, conflicting duplicates and unexpected records. Do not silently resolve conflicting duplicates.

### 5.3 Coverage and consistency

Join the canonical date-level futures table to the original 2020–2025 stock calendar without changing any stock-date keys. Report coverage by year and overall using the verified 1,459 stock trading dates as denominator (report actual count if different). Report separately:

- Scheduled closures / no eligible night session.
- Valid selected archive rows.
- Missing or incomplete downloads.
- Missing selected contract rows.
- Ambiguous or conflicting rows.
- Invalid numeric or schema records.
- Rows whose historical pre-cutoff timing/version remains unverified.
- Calendar mismatches, rollover dates and exceptional closures.

Do not confuse valid archive coverage with historical point-in-time eligibility. Keep separate counters for structural validity and availability evidence. Cross-check a small predefined set of dated CSV requests against annual files, including the Stage 0 dates within 2020–2025 and selected rollover/year boundary examples. Use identical keys and fields, report exact differences, and avoid mass duplicate requests. 2026 pilot data should use bounded dated downloads, not an unverified complete annual archive.

## 6. M1.0-B — Prospective timing pilot

### 6.1 Fixed initial scope

Target the five planned stock trading sessions **2026-11-30 to 2026-12-04**, subject to official calendars and actual implementation time. This includes a weekend boundary. Record missed sessions honestly if setup starts late; do not backdate captures or relabel a retrospective download as a prospective observation. If needed, propose replacement upcoming sessions before inspecting their market outcomes. A genuine rollover capture may require a later session; do not represent this five-day sample as covering rollover if it does not.

Use the following proposed schedule in Asia/Taipei for each eligible session:

| Time | Purpose |
|---|---|
| 05:15 | First observation of completed overnight report |
| 06:30 | Check availability or updates |
| 07:30 | Check correct date, session and contract |
| 08:25 | Final planned pre-cutoff check |
| 08:30 | Exclusive cutoff; no accepted capture at or after this time |
| After regular close (e.g. 16:00) | Dated archive reconciliation; not an inference input |

The times are pilot design choices, not claims about actual publication. Ensure each eligible capture finishes downloading before 08:30; a request started before the cutoff but completed at or after it is late. Bound retries and timeouts accordingly. If the clock is unsynchronized or the machine slept through a scheduled job, record the issue. A late execution may be logged for diagnostics but cannot be accepted as pre-cutoff evidence.

### 6.2 Collector implementation

Implement a command-line collector with explicit intended prediction date, source, output path and mode. Use the live endpoint and, if verified and allowed, a bounded dated report check as an independent alternative acquisition route. Preserve evidence separately by endpoint; do not merge live and dated fields or silently switch sources. Any future production route must be selected and documented before evaluating its predictive performance.

For each request, store:

- Intended prediction date and scheduled time.
- Actual request start and complete-body receipt timestamps, UTC and Taipei.
- Source URL, request parameters, HTTP status and relevant response headers (e.g. Date, ETag, Last-Modified, Age when present).
- Response size/hash, parser status, all returned relevant dates, target row count and selected key.
- Selected canonical OHLCV row and validation status, if present.
- Source availability evidence and explicit failure reason.

Headers are supporting metadata, not conclusive first-public timestamps. A successful capture establishes availability no later than its receipt time for the exact captured bytes, not the moment of original publication.

Validate that the returned official trade date matches the intended stock prediction date, the contract is TX, delivery month equals the predetermined selection, session is after-hours, and OHLCV fields are valid. Reject stale prior-date reports, combined-session rows, incomplete or ambiguous responses and regular-session data for the intended prediction date. Never substitute yesterday's report for a missing current one. Preserve failed attempts as audit evidence.

Keep the first valid eligible capture per source as the predefined prospective input, consistent with the existing availability policy. Keep later captures to inspect revisions, but do not retrospectively replace that first capture with a more favorable later record. Record the first observed eligible time (not exact publication time). If a later capture changes values, flag revision and retain both versions.

### 6.3 Windows operation

Provide tested PowerShell or Python commands and an optional Windows Task Scheduler setup script using the project's actual Python executable, absolute repository paths, and per-run logs. Make setup idempotent, limited to the pilot dates, with a clear removal command and no automatic submission. Verify local timezone and clock, network availability, permissions and working directory. Prevent concurrent duplicate jobs and retries that exceed cutoff.

Do not silently create persistent scheduled tasks or modify machine-wide settings. Present the exact setup command for the researcher to run or obtain explicit authorization before registering tasks. Explain that the computer must be available and awake (or otherwise properly configured) at capture times; do not imply Codex or ChatGPT will keep collecting after the session closes. Include manual commands for each capture and reconciliation if scheduling is unavailable.

Run a bounded smoke test now to confirm the collector can parse a real response. On a non-session or after-cutoff date, mark it diagnostic only. Use fixtures/mocks for cutoff, stale-response, invalid-row and rollover tests; never fabricate genuine early-morning evidence.

## 7. Reconcile live versus archive

For each prospective session, retrieve the official dated archive once it becomes available after the session, with bounded retries if needed. If not available, mark reconciliation pending. Reconcile the exact same exchange trade date, TX contract, delivery month and after-hours session. Compare normalized open, high, low, close/last and volume independently, with exact field-level match/mismatch reporting.

Compare all observed pre-cutoff versions with the later archive, identifying the first eligible capture explicitly. Do not overwrite raw captures or alter the morning values based on the archive. Classify exact match, field discrepancy, missing counterpart, ambiguous key or pending archive. Investigate discrepancies without using stock return outcomes. If archive and live semantics differ, document the issue and keep deployment blocked until a defensible equivalent methodology exists.

## 8. Historical availability and license gate

Search official documentation for the specific daily-market-report publication timing and revision policy, not simply the night-session end schedule. Document exact references, dates, and what they do and do not establish. If no adequate evidence exists, draft a short inquiry to TAIFEX asking when overnight TX OHLCV session summaries were publicly released during 2020–2025, whether the current endpoint is equivalent, and how corrections/versions are handled. Do not send messages automatically.

Prospective captures in 2026 cannot prove that archived 2020–2025 data were available before the historical 08:30 cutoff. Archive/live matches cannot prove absence of historical revisions. Preserve these limitations even if all five mornings succeed. If historical timing remains unverified, recommend continued prospective collection, a separately defined exploratory retrospective study (requiring review), or a separately preregistered conservative lagged feature (not an automatic substitute for M1). Do not label any of these as clean historical M1 validation without evidence.

Confirm applicable licensing and reproducibility before sharing snapshots or approving use. If ambiguity remains, identify the exact unresolved term and request clarification; do not presume permission from HTTP accessibility.

## 9. Candidate feature definitions (audit only)

Validate these four planned logical fields on a small sample for structurally valid rows; do not fit models or publish a deployment-ready feature dataset until the gate is reviewed:

```python
tx_overnight_return = (overnight_close - overnight_open) / overnight_open
tx_overnight_range = (overnight_high - overnight_low) / overnight_open
tx_overnight_volume_log1p = log1p(overnight_volume)
tx_overnight_missing = int(no_eligible_valid_row)
```

Use decimal returns and one date-level observation for all stocks on the same stock trading date. Keep detailed missingness statuses separate from the binary model indicator. Preserve unavailable numeric values as missing, not zero. Distinguish unverified historical availability from confirmed missing data. Do not create return values across contracts, use regular-session information, forward-fill missing overnight values, or add extra indicators. The proposed M1 would have 25 logical fields (F0's 21 plus four) if approved later.

## 10. Tests and deliverables

Add reproducible tests covering at least: CP950 and schema variants; trailing empty/nonempty field; ZIP integrity and safe extraction; calendar and Monday mapping; cross-year boundaries; monthly outright versus spread; expiration exception; selected contract missing; duplicate/conflicting rows; stale live response; invalid OHLCV; exact archive/live normalization; request begun before but finished after cutoff; receipt exactly at cutoff; clock/timezone handling; late task execution; repeated capture revision; no silent fallback; idempotent reruns.

Deliver the following under the pilot directory (adjust names only if documented):

| Deliverable | Content |
|---|---|
| `README.md` | Exact setup, execution, scheduling and removal commands |
| `outputs/M1_HISTORICAL_ARCHIVE_AUDIT.md` | Complete archive/schema/date/contract coverage evidence |
| `outputs/M1_HISTORICAL_COVERAGE.csv` | One row per original trading date with distinct statuses |
| `outputs/M1_PROSPECTIVE_CAPTURE_LOG.csv` | One row per actual request attempt, including failures |
| `outputs/M1_ARCHIVE_LIVE_RECONCILIATION.csv` | Field-level same-key comparisons and revision statuses |
| `outputs/M1_AVAILABILITY_EVIDENCE.md` | Official timing/version evidence and remaining questions |
| `outputs/M1_LICENSE_AUDIT.md` | Applicable terms and reproducibility restrictions |
| `outputs/M1_PILOT_REPORT.md` | Consolidated results, blockers, recommendation and gate status |
| `manifests/` | Raw download and capture manifests with hashes and timestamps |
| `scripts/`, `config/`, `tests/` | Reproducible acquisition, audit, reconciliation, optional scheduler setup and tests |

Do not populate future capture log entries with invented results. An empty log or pending report is acceptable before scheduled observations exist. Record actual commands run, test results, archive sizes, hashes, schema decisions and limitations. If unable to download files due to network/storage constraints, deliver working code and the verified partial results, not invented coverage.

## 11. Gate and stopping conditions

The pilot is intended to establish:

1. Complete archive acquisition and audited coverage against the original calendar (explain every gap; do not require an impossible 100% where legitimate closures exist).
2. Deterministic date and contract alignment with explicit handling of exceptional cases.
3. At least five observed trading sessions for the initial timing assessment, with a correct valid pre-cutoff capture on each as the initial operational reliability target. Any failures or missed sessions are reported and investigated, not excluded from the denominator. Five successes are preliminary evidence, not a guarantee of reliability.
4. Exact same-key morning/archive OHLCV reconciliation or documented resolution of discrepancies.
5. Defensible historical publication/version policy and confirmed source terms.

Report each gate as verified, failed, pending or unverified, distinguishing observed facts from assumptions. Do not automatically advance to training even if the checks pass. Return the report for researcher review.

When M1 is later approved, preserve the previously defined comparison: F0-only L2-A/B versus F0 + four TX features M1-A/B, same weighted BCE, preprocessing, chronological folds, 100 training stocks, 50 evaluation stocks, and evaluation keys. Use date-level paired block bootstrap and market-direction/stock-selection decomposition. No training is authorized in this pilot. Do not alter the current Phase 2 model or use the pilot snapshots in submissions.

## 12. Execution order for this session

1. Review the existing reports and repository.
2. Implement and test the collector and optional scheduler setup first so upcoming morning observations are not missed.
3. Run a bounded diagnostic smoke test and provide the exact commands to enable local collection.
4. Implement the archive parser, complete the six-year archive audit within available resources, and record partial failures honestly.
5. Implement reconciliation and reporting. Populate only actual evidence; mark future sessions pending.
6. Provide a concise completion summary, file paths, commands, tests, blockers and the next action the researcher must take.

Do not wait for future sessions within this Codex run. The local collector can record observations when explicitly scheduled by the researcher; the report is updated by rerunning the provided audit commands after the observations exist. Keep the scientific goal narrow: determine whether the overnight TX report is a reliable, reproducible, point-in-time information source before testing its predictive value.
