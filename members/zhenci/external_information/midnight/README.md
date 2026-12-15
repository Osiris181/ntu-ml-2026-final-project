# Midnight external-information pilot

The external-only cutoff is **00:00 Asia/Taipei on the prediction date**. M1-Lag checks the previous official TX trade date. N1-MOPS audits the historical supply of company announcements. Both branches are research pilots. The later model comparison would use the existing L2-A/B recipe, F0, folds and scorer. [Cutoff policy](policy/MIDNIGHT_AVAILABILITY_POLICY.md) · [Decision report](outputs/MIDNIGHT_EXTERNAL_INFORMATION_REPORT.md)

Run the following from `final_project` in PowerShell. The project Python environment needs the Asia/Taipei timezone database (verified in the existing `.venv`).

```powershell
$pilot = '.\members\zhenci\external_information\midnight'
$python = '.\.venv\Scripts\python.exe'
& $python "$pilot\m1_lag\audit_history.py"
& $python -m unittest discover -s "$pilot\tests" -v
```

The historical audit reuses the original pilot ZIPs, settlement files, date audit and cached boundary data. On a fresh checkout without the new December 30, 2019 listing evidence, run `audit_history.py --download-boundary` to fetch that small dated report once. The other old inputs are reproduced using the [original pilot commands](../m1/pilot/README.md). The tests use the saved coverage output.

## One-shot M1-Lag data check

After midnight and before 09:00, use the official target date. The following is the example for November 30, 2026. It checks data and records a manifest. It does not run an inference model.

```powershell
& $python "$pilot\m1_lag\collector.py" --target 2026-11-30 --mode live --source dated
```

The dated route requests the selected prior date only if an eligible local snapshot was not retained. The exact saved observation is used when available. A fresh fetch after midnight by itself leaves the block missing. The supported 2026 target sessions run November 25 through December 4. Extend that scope using the exchange's official calendar and listing verification before testing a later date. `--source live` is an explicit diagnostic alternative for checking the latest-only report against the same exact key.

The following optional command observes the row for that target during normal computer use **before** its cutoff. Use the clock attestation only after verifying synchronization and Taipei time. The PowerShell clock check only queries the clock.

```powershell
& .\members\zhenci\external_information\m1\pilot\scripts\run_capture.ps1 -ClockOnly
if ($LASTEXITCODE -eq 0) {
    & $python "$pilot\m1_lag\collector.py" --target 2026-11-30 --mode observe --source dated --clock-verified
}
```

Explicit replay is available at any hour. A cached historical run does not use the network. A fixture can use the canonical dated CSV or live JSON layout, and always remains diagnostic.

```powershell
& $python "$pilot\m1_lag\collector.py" --target 2025-12-31 --mode replay --source cache
& $python "$pilot\m1_lag\collector.py" --target 2026-11-30 --mode replay --source dated --fixture .\path\to\fixture.csv
```

The default local manifests and raw responses are Git-ignored. The availability and licensing gates apply before training or deployment. [Actual manual probes](m1_lag/outputs/M1_LAG_MANUAL_SMOKE_TEST.md) · [Historical audit](m1_lag/outputs/M1_LAG_AVAILABILITY_AUDIT.md)

## N1-MOPS feasibility

The bounded disclosure probe saves response metadata, date ranges and coverage status. Use an alternate output path for subsequent probes to preserve the original evidence.

```powershell
& $python "$pilot\n1_mops\probe.py" --output "$pilot\n1_mops\local\latest_probes.csv"
& $python "$pilot\n1_mops\probe.py" --output "$pilot\n1_mops\local\latest_probes.csv" --add-month-samples
```

[MOPS source assessment](n1_mops/outputs/MOPS_SOURCE_FEASIBILITY.md) · [Saved probe results](n1_mops/outputs/MOPS_COVERAGE_PROBES.csv)
