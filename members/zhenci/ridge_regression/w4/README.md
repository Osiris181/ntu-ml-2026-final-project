# W4 local experiment

Run from `final_project` in PowerShell using the repository environment. The experiment consumes the existing W3 October dataset, the L3 and W3 frozen artifacts, the saved W3 replay and historical files, and the same local market-data bundles. Use fresh output paths on repeat runs. [Experiment results](W4_EXPERIMENT_REPORT.md)

```powershell
$w4 = '.\members\zhenci\ridge_regression\w4'
$py = '.\.venv\Scripts\python.exe'
$r = "$w4\local\reproduction"

& $py "$w4\train.py" --output "$r\frozen"
& $py "$w4\score.py" historical --output "$r\historical"
& $py "$w4\generate_predictions.py" replay --models "$r\frozen" --output "$r\predictions"
& $py "$w4\score.py" replay --predictions "$r\predictions" --output "$r\scores"
& $py -m unittest discover -s $w4 -v
```

`train.py` verifies W3-2 parity and fits the two final models. `generate_predictions.py replay` uses the W3 stock-session correction and frozen artifacts. `score.py historical` runs the six fixed historical fits. `score.py replay` joins already frozen predictions to complete adjusted prices. The executed experiment is under `local/frozen`, `local/historical`, `local/predictions` and `local/scores`.

## Shorter half-life extension

The extension reuses the existing W4 dataset, archived controls and replay keys. Its default outputs are under `local/extension`. Use a fresh path via `--output` for an already executed step. [Extension results](W4_EXTENSION_REPORT.md)

```powershell
& $py "$w4\train.py" --extension
& $py "$w4\score.py" historical --extension
& $py "$w4\generate_predictions.py" replay-extension
& $py "$w4\score.py" replay --extension
```

Verify byte-identical repeat fits and predictions with separate directories.

```powershell
$extension = "$w4\local\extension"
& $py "$w4\train.py" --extension --output "$extension\frozen_repeat"
& $py "$w4\generate_predictions.py" replay-extension `
  --extension-models "$extension\frozen_repeat" --output "$extension\predictions_repeat"
& $py -m unittest discover -s $w4 -v
```

## Optional manual shadow workflow

Use the same actual dated Phase 2 template and market bundle as the production run. Supply the actual previous completed trading session. The following example uses old inputs for a retrospective smoke test. For a live record, substitute the day's paths and session date and run after midnight but before 09:00 Taipei. The command automatically tags the folder by whether both the template date and completion time qualify. Any file already recorded for a prospective day stays in place.

```powershell
& $py "$w4\generate_predictions.py" shadow `
  --template '.\updated_data_1_Dec\sample_submission (3).csv' `
  --update '.\updated_data_1_Dec' --previous-session 2026-11-30
```

The command writes seven exact-template prediction files and an as-of manifest under `local/shadow`. It reproduces the original F0 path for L3-B-original and uses the corrected importer for the other arms. The additional models load from `local/extension/frozen` by default. Use the existing L3-B workflow for the counted submission. Failures are logged under `local/shadow/failures`. Use `--output "$w4\local\extension\shadow_smoke"` with the archived example to run the extension ledger test without adding a live record.

After all 50 adjusted open and close prices are available, supply the prospective template date and the path to the later bundle's `data` directory. The scorer verifies the saved pre-deadline record and appends a date-specific result under `local/shadow/scored`. The console shows cumulative score, worst day and paired differences versus L3-B-original across completed records.

```powershell
& $py "$w4\score.py" shadow --date $predictionDate --outcomes $completedBundleData
```

Review after at least five complete common prospective sessions. The retrospective folders are excluded from the prospective summary. All inputs and predictions stay local.
