# EN0 and EN1 run commands

`train.py` verifies archived constituent fits, freezes their training-only scales and scores historical validation. `generate_predictions.py` applies the frozen models and scales. `score.py` joins realized outcomes to the frozen prediction files.

Run from `final_project` in Windows PowerShell with the original L2, L3 and E3 artifacts and prior Phase 2 replay files in place.

```powershell
$e = '.\members\zhenci\ensemble\en1'
$py = '.\.venv\Scripts\python.exe'

& $py "$e\train.py"
& $py "$e\generate_predictions.py" phase1
& $py "$e\generate_predictions.py" phase2
& $py "$e\score.py"
& $py -m unittest discover -s $e -v
```

Run each command after the preceding one succeeds. The executed run is saved under `local/`. Use fresh directories for another run. For example, use `train.py --output "$e\local\new_study"`, then pass `--training "$e\local\new_study"` and separate `--output` directories to the two prediction runs. Pass those directories via `--phase1` and `--phase2` to `score.py`, with a new `--output` directory. The Phase 1 command writes four exploratory template CSVs inside its output directory. The default Phase 2 command reuses the archived date-specific F0 and writes long-form replay predictions.

To generate an exploratory CSV for a single supplied Phase 2 template, run the frozen predictor with the template, its local market and global history ending at the prior completed session, and a new output directory. Here is the verified November 23 example.

```powershell
& $py "$e\generate_predictions.py" phase2 --arm EN1-L2L3 --template '.\updated_data_21_Nov\sample_submission (3).csv' --update '.\updated_data_21_Nov' --previous-session 2026-11-20 --output "$e\local\nov23_repeat"
```

The dated command loads only the selected ensemble's constituent artifacts and writes an exploratory 50-stock file. Each constituent hash and the frozen scale are checked. A one-session prediction requires the actual official template. The replay's original four- and ten-day scopes are read from the prior replay tables. If a newer complete local outcome bundle covers November 30, pass `--outcomes <bundle-data-directory>` to `score.py` with a new output path to obtain the separate extension.

[Results, data coverage and limitations](EN0_EN1_REPORT.md)
