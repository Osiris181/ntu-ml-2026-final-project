# N3 market news and N4 numerical regime experiment

This directory contains a bounded market-news feasibility probe, a November diagnosis, and the N4 Ridge experiment. N3 stopped at source feasibility. N4 fits L3's Ridge recipe with four trailing TAIEX fields. The active Phase 2 model remains L3-B.

[N3 and N4 results](outputs/N3_N4_EXPERIMENT_REPORT.md) · [D0 November diagnosis](outputs/D0_NOVEMBER_DIAGNOSTIC.md) · [News source assessment](outputs/N3_SOURCE_AND_COVERAGE.md)

## Reproduce the experiment

Run from `final_project` in PowerShell using the repository's `.venv`. The training command requires the original L3 artifacts plus archived L2 validation predictions. The diagnosis and replay commands also require the original EN1 and midnight replay artifacts and the existing market bundles. The diagnosis reads the saved N1/N2 frozen files and requires read permission on those files. All outputs use fresh directories. Use `uv run python` in place of the venv executable on other platforms.

```powershell
$e = '.\members\zhenci\external_information\market_news'
$py = '.\.venv\Scripts\python.exe'
$r = "$e\local\reproduction"

& $py "$e\diagnose_november.py" --output "$r\diagnostics"
& $py "$e\train.py" --d0 "$r\diagnostics" --output "$r\training"
& $py "$e\generate_predictions.py" phase1 --training "$r\training" --output "$r\phase1"
& $py "$e\generate_predictions.py" phase2 --training "$r\training" --output "$r\phase2"
& $py "$e\score.py" --phase1 "$r\phase1" --phase2 "$r\phase2" --output "$r\scores"
& $py -m unittest discover -s $e -v
```

`train.py` reproduces historical L3 predictions before fitting and saving N4. `generate_predictions.py` uses the frozen artifact and emits predictions and feature source dates. `score.py` attaches local adjusted prices to evaluate predictions. Its optional `--outcomes` accepts a later outcome bundle's `data` directory to check whether additional complete dates can be scored. The original scopes remain tied to the archived matched outcomes.

The source probe is separate. It makes 29 bounded public requests without a cloud account and saves only probe metadata and hashes. The recorded source assessment uses [the original probe manifest](outputs/source_probe.json).

```powershell
& $py "$e\probe_news.py" --output "$r\source_probe_repeat.json"
```

## Manual one-session inference

The exploratory workflow uses one official session template, the local stock and global data bundle through the preceding completed session and the frozen artifact. Run once after midnight and before 09:00 Taipei. The example reproduces the November 23 exploratory files alongside L3-B for a manual comparison.

```powershell
& $py "$e\generate_predictions.py" phase2 --training "$r\training" `
  --template '.\updated_data_21_Nov\sample_submission (3).csv' `
  --update '.\updated_data_21_Nov' --previous-session 2026-11-20 `
  --output "$r\nov23_check"
```

`N4-B_exploratory.csv` and `L3-B_exploratory.csv` have 50 checked predictions each. Prospective shadow collection is contingent on a separate decision to run it. The command writes local files for the supplied date with no fitting or upload.
