# NM1, NM2 and November Phase 2 replay

**Train with `train.py`. Generate predictions with `generate_predictions.py`. Score frozen predictions with `score.py`.**

Run in Windows PowerShell from `final_project` using the project environment. The original L2 artifacts, M1-Lag TX archive, and stored MOPS matrices are inputs. [M1-Lag inputs](../m1_lag/outputs/M1_LAG_EXPERIMENT_REPORT.md) · [MOPS setup and checkpoint](../n1_mops/N1_N2_RUNBOOK.md)

```powershell
$m = '.\members\zhenci\external_information\midnight'
$py = '.\.venv\Scripts\python.exe'

# Fit historical folds and freeze final models through 2025
& $py "$m\combined\train.py"

# Generate Phase 1 predictions from the frozen models
& $py "$m\combined\generate_predictions.py" phase1

# Acquire and prepare the dated Phase 2 replay inputs
& $py "$m\phase2_replay\acquire_replay.py"
& $py "$m\phase2_replay\prepare_inputs.py"

# Generate Phase 2 predictions from the same frozen models
& $py "$m\combined\generate_predictions.py" phase2

# Join realized outcomes after both prediction files are frozen
& $py "$m\combined\score.py"
```

Run each command after the preceding one succeeds. Phase 1 writes two exploratory CSVs under `submissions/`. Phase 2 writes long-form offline predictions. The scoring command saves daily means and their cumulative sum, with separate exact-template and roster-proxy scopes. Source download and preparation precede prediction. Prediction commands fit no models.

Pass `--templates <folder>` to preparation for additional official dated templates, and `--outcomes <data-folder>` to scoring for a later realized-price bundle. The 11 scheduled November target dates are fixed.

The default run already exists in this workspace. Repeat using fresh paths and the existing prepared replay inputs.

```powershell
$r = "$m\combined\local\repeat"
& $py "$m\combined\train.py" --output "$r\training"
& $py "$m\combined\generate_predictions.py" phase1 --training "$r\training" --output "$r\phase1" --submissions "$r\submissions"
& $py "$m\combined\generate_predictions.py" phase2 --training "$r\training" --output "$r\phase2"
& $py "$m\combined\score.py" --phase1 "$r\phase1" --phase2 "$r\phase2" --output "$r\scores"
```

To rebuild the prepared inputs as well, pass `prepare_inputs.py --output "$r\inputs"` and add `--inputs "$r\inputs"` to Phase 2 prediction and scoring.

[Historical and Phase 1 results](outputs/COMBINED_ABLATION_SUMMARY.md) · [Phase 2 replay report](../phase2_replay/outputs/PHASE2_REPLAY_REPORT.md)
