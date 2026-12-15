# Proposed external data availability policy

For prediction session `t`, treat **08:30 Asia/Taipei** as the proposed exclusive cutoff for new feature blocks. The official Phase 2 deadline is 09:00 Taipei time. Adopt 08:30 after verifying the chosen public endpoint and an equivalent methodology for history and daily capture. Keep shared F0's current definitions and information rules. [Course brief, p. 4](../../../../final_project.pdf) · [Shared protocol](../../../../AGENTS.md)

## Evidence and recorded fields

For each accepted record, keep the source and request identifier, original event and publication timestamps, any documented or observed first-public timestamp, source timezone, retrieval timestamp, prediction date, and content hash or version. Store explicit offsets and normalize to UTC for comparisons. Preserve whether a timestamp denotes publication, capture, or a session end. A successful prospective capture before the cutoff proves availability by that capture for those bytes. A modern historical retrieval cannot establish the old release time or old version.

## News windows

Use `[previous stock trading session at 13:30, t at 08:30)` on the project stock calendar. The interval includes intervening weekends and holidays. To be eligible, the headline version must have been published and available before the cutoff. For timestamped disclosures, use the original public statement time after source verification and retain any later correction as a separately timestamped event.

Canonicalize publisher URLs and track stable stock associations, versions and normalized headline hashes. Deduplicate within each stock-date window. Preserve distinct states for a successful complete window with zero articles, a partial window, a request failure, and unknown historical coverage. Missing numeric values remain eligible for train-only imputation. An empty FinMind result cannot yet establish a zero-news window. Unavailable sentiment stays missing and keeps an explicit availability indicator. [News source audit](NEWS_SOURCE_AUDIT.md)

## Overnight futures

Match the official `TX` after-hours trade date to `t`, and use the exchange calendar to identify the actual preceding session. Use the predetermined outright contract and only the overnight row with verified release before 08:30. Save actual session bounds, contract month, rollover status, source field mapping and evidence of availability. Reject ambiguous rows, absent sessions, combined data and regular-session data dated `t`. Keep distinct statuses for a scheduled closure, data failure, ambiguous session, and an otherwise valid row with unverified timing. [TAIFEX source audit](TAIFEX_SOURCE_AUDIT.md)

Use the first valid public capture before the cutoff in prospective inference. Match the same date, contract and fields against the archive to detect revisions. Historical inclusion requires credible evidence for the original report timing and version. A general closing-time schedule establishes when trading ends. A report's accessibility requires its own evidence. Use a timestamped prospective sample to document the acquisition path, with ordinary days and calendar boundaries where possible.

## Comparison and deployment

Keep all original evaluation keys. Fit new numerical imputers and scalers with training folds only. If a field is entirely missing in a fold, flag that coverage failure and defer that arm on the intended protocol or define a separate matched design before examining scores. Preserve the 2023–2025 folds, L2 recipe, matching A/B rules, and the shared official scorer. Treat any already-examined competition phase as development evidence. [L2 summary](../../logistic_regression/l2/outputs/summary.json)

Only approved external features may enter a submission candidate. If a future experimental deployment uses external data and acquisition fails before cutoff, follow the proposal's predefined frozen L2-B fallback and record that choice before outcomes. The existing temporary Phase 2 model choice is documented independently. [Current Phase 2 model note](../../ridge_regression/l3/PHASE2_MODEL.md)
