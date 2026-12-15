# M1 TAIFEX overnight data pilot

This pilot audits the official 2020–2025 Taiwan Stock Exchange Capitalization Weighted Stock Index futures (TX) archive and checks when overnight TX summaries become available for five prospective stock trading dates. The morning cutoff is 08:30 Asia/Taipei, exclusive. The pilot collects session summaries and does not run any models.

## Set up the five-day capture

Run these commands in Windows PowerShell from the `final_project` directory. The wrapper uses the project's `.venv\Scripts\python.exe`. All scripts use the Python standard library.

```powershell
$pilot = '.\members\zhenci\external_information\m1\pilot'
& "$pilot\scripts\run_capture.ps1" -ClockOnly
& "$pilot\scripts\schedule.ps1" -Action Preview
```

The clock check should report `zone=Taipei Standard Time clock=verified`. The check requires Windows Time status access, a synchronized clock, and a supported status format. Use a Windows PowerShell session with permission to query that status. If the wrapper cannot verify the clock, it records that fact and the response cannot count as pre-cutoff evidence.

The preview lists one task per slot for November 30 through December 4, 2026. To enable the five-day capture, run the following before the first scheduled slot. Keep the machine awake, your Windows session signed in, and internet access available at the listed times. Inspect the logs if a task fails or runs late.

```powershell
& "$pilot\scripts\schedule.ps1" -Action Install
```

Installation skips past slots and already-registered tasks. The job timeout is two minutes. The collector timestamps the completed body receipt and independently checks the cutoff and slot lateness. To remove only the tasks defined by this pilot, run:

```powershell
& "$pilot\scripts\schedule.ps1" -Action Remove
```

## Capture manually

Run each line at its stated Taipei time on its target date. Repeat with the corresponding date on the remaining pilot sessions. The four morning checks use the live OpenAPI report. The 16:00 check uses the official dated download for comparison. A missed check stays missed.

```powershell
& "$pilot\scripts\run_capture.ps1" -Date 2026-11-30 -At 05:15 -Source live -Mode morning
& "$pilot\scripts\run_capture.ps1" -Date 2026-11-30 -At 06:30 -Source live -Mode morning
& "$pilot\scripts\run_capture.ps1" -Date 2026-11-30 -At 07:30 -Source live -Mode morning
& "$pilot\scripts\run_capture.ps1" -Date 2026-11-30 -At 08:25 -Source live -Mode morning
& "$pilot\scripts\run_capture.ps1" -Date 2026-11-30 -At 16:00 -Source dated -Mode archive
```

The Python collector also accepts `--output` for an isolated diagnostic run. Use `-Mode diagnostic` for a wrapper smoke test outside a planned slot. Diagnostic captures are excluded from the five-day gate. The first valid eligible receipt per source is the observation used for reconciliation. Subsequent snapshots are retained for checking revisions. If the 16:00 archive check fails, rerun that line once the dated archive is available.

## Reproduce the audit and update the report

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m unittest discover -s "$pilot\tests" -v
& $python "$pilot\scripts\download.py"
& $python "$pilot\scripts\calendar_data.py"
& $python "$pilot\scripts\audit.py"
& $python "$pilot\scripts\reconcile.py"
```

Rerun `reconcile.py` after the next capture or evening comparison to update the report. The historical downloader reuses verified cached files and caps annual ZIP downloads at 100 MiB each and 600 MiB total. It requires 1 GiB of free storage. Network requests and retries are bounded.

| Path | Contents |
|---|---|
| `config/pilot.json` | Fixed sources, dates, contract and capture schedule |
| `scripts/` | Acquisition, historical audit, prospective collection, reconciliation, and Windows scheduling |
| `tests/` | Parser, calendar, availability and reconciliation tests |
| `data/`, `manifests/`, `logs/` | Local raw data, request and integrity evidence, and run logs. These paths are ignored by Git. |
| `outputs/` | Coverage and gate reports, plus local detailed logs and comparisons |

[Pilot report](outputs/M1_PILOT_REPORT.md) · [Historical archive audit](outputs/M1_HISTORICAL_ARCHIVE_AUDIT.md) · [Availability evidence](outputs/M1_AVAILABILITY_EVIDENCE.md) · [License audit](outputs/M1_LICENSE_AUDIT.md)
