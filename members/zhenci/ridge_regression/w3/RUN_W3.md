# Run W3 locally

Run from `final_project` with the project environment and the prepared W3 data, original L3 artifacts, and archived EN1 replay in place. `train.py` uses only the prepared fitting data. `generate_predictions.py replay` constructs as-of inputs and saves predictions with frozen models. `score.py` attaches realized prices and fits the six historical diagnostic updates. Keep output paths fresh on repeated runs.

```powershell
$w3 = '.\members\zhenci\ridge_regression\w3'
$py = '.\.venv\Scripts\python.exe'
$r = "$w3\local\rerun"
& $py "$w3\train.py" --output "$r\frozen"
& $py "$w3\generate_predictions.py" replay --models "$r\frozen" --output "$r\predictions"
& $py "$w3\score.py" --predictions "$r\predictions" --output "$r\scores"
& $py -m unittest discover -s $w3 -v
```

## Manual Phase 2 inference

Use a dated official sample template, the local bundle with the latest completed session, and a new output folder. `--arm` selects the frozen W3 fit and inference uses its predefined B decision. Run once after midnight and before 09:00 Taipei for the template day. The example uses the archived December 1 template. Omitting `--models` loads the verified original experiment output in `local/frozen`.

```powershell
& $py "$w3\generate_predictions.py" phase2 --arm W3-1 `
  --template '.\updated_data_1_Dec\sample_submission (3).csv' `
  --update '.\updated_data_1_Dec' --previous-session 2026-11-30 `
  --output "$r\dec1_manual"
```

The command checks the frozen artifacts, slices stock and global inputs before the template date, removes known stock closure placeholders, and validates exactly 50 binary predictions in template order. It writes an exploratory local CSV and a hashed input and prediction manifest. The production L3-B path is separate. [Experiment results](W3_EXPERIMENT_REPORT.md)
