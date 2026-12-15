# Midnight availability policy

M1-Lag and N1-MOPS use the exclusive cutoff **00:00 Asia/Taipei on the target stock trading date**. For a Monday prediction, eligible public events may include Saturday and Sunday. A release at exactly Monday 00:00 is late. Manual inference would run from midnight until before the target date's 09:00 submission deadline. Running later does not extend the data window. This policy supersedes the earlier external 08:30 proposal for these two branches only. Shared F0 retains its existing rules. [Original policy](../../feasibility/DATA_AVAILABILITY_POLICY.md)

Historical replay always takes an explicit target date. Record the source, canonical key, event or session time, documented publication time when available, timezone, availability evidence for the exact version, content hash, receipt completion and target cutoff. Normalize aware timestamps to UTC before comparison. An exchange date, close, file creation timestamp, or post-cutoff retrieval alone cannot establish earlier publication. A trustworthy pre-cutoff receipt can establish availability of its exact version by the receipt time. A later record with a different version remains unverified even if the earlier key is identical.

| Status | Treatment |
| --- | --- |
| `known_eligible` | Completed event or session and exact record version proven public before cutoff |
| `known_late` | Documented late release or incomplete event/session at the cutoff |
| `unverified_timing_or_version` | Key or purported release available, with insufficient evidence for that version |
| `scheduled_absence` | Official calendar confirms no eligible event/session |
| `incomplete_source_coverage` | Missing selected row, listing, archive or completeness evidence |
| `invalid_record` | Invalid values or ambiguous keys |
| `acquisition_failure` | Request, file, or response failure |

Unknown coverage remains missing. For N1-MOPS, zero requires verified complete coverage and zero eligible distinct events in the window. New late or revised rows never fill missing inputs retroactively. For M1-Lag, the selected prior exchange session is fixed even if its row is missing. Keep the original target keys and evidence metadata out of the model features.
