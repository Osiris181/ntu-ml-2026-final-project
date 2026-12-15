# C1 decomposed return regression

C1 separates a forecast of the 50 target stocks’ average intraday return from forecasts of each stock’s return relative to that basket. The experiment tests whether a one-year recency half-life helps either component. [Results and recommendation](C1_EXPERIMENT_REPORT.md).

## Run the historical and Phase 2 replays

Run from the `final_project` directory in PowerShell using the project’s existing `uv` environment. The commands require the original competition data and F0, the prepared W3 October dataset, and the archived W4 historical and Phase 2 replay files. The scripts check the required keys, cutoffs and artifact hashes.

```powershell
$r = '.\members\zhenci\cross_sectional\c1'
uv run python "$r\train.py" --output "$r\local\frozen"
uv run python "$r\generate_predictions.py" replay --models "$r\local\frozen" --output "$r\local\predictions"
uv run python "$r\score.py" replay --predictions "$r\local\predictions" --output "$r\local\scores"
```

- [config.json](config.json) records the four weight combinations, cutoffs, C1 primary arm and bootstrap settings.
- [train.py](train.py) fits and freezes the two market regressors, two stock regressors and two unweighted preprocessors for each cutoff. It writes training keys, coverage, coefficients, timings and hashes.
- [generate_predictions.py](generate_predictions.py) loads the frozen fits and produces A/B binary predictions, expected returns, market forecasts and raw and centered relative forecasts. The replay maintains full-roster forecasts separately from historical rows with scored outcomes.
- [score.py](score.py) joins completed outcomes on stock and date, checks the archived control scores and writes daily, paired and aggregate score tables.
- [c1_model.py](c1_model.py) defines the training targets, market and stock representations, restoration of pre-open snapshots, preprocessing and decision rules. [c1_common.py](c1_common.py) defines paths, roster validation and key checks.
- [test_c1.py](test_c1.py) covers training, availability, score reconciliation, inference and the combined shadow writer.

The three replay commands require unused output directories to protect existing artifacts. The local artifacts are ignored by Git. With dependencies already installed, you can use `.\.venv\Scripts\python.exe` in place of `uv run python`. To verify identical results from repeated fits and run the regression tests, use fresh repeat output directories and the archived December 1 template.

```powershell
uv run python "$r\train.py" --output "$r\local\frozen_repeat"
uv run python "$r\generate_predictions.py" replay --models "$r\local\frozen_repeat" --output "$r\local\predictions_repeat"
uv run python "$r\generate_predictions.py" shadow --template '.\updated_data_1_Dec\sample_submission (3).csv' --update '.\updated_data_1_Dec' --previous-session 2026-11-30
uv run python -m unittest discover -s "$r" -v
uv run python -m unittest discover -s '.\members\zhenci\ridge_regression\w4' -v
```

## Save shadow predictions before 09:00 Taipei time

Use the real single-date official template and the latest organizer bundle available by the cutoff. Set the previous date to the last completed Taiwanese trading session. Run by hand on the template date, allowing time for the files to finish writing before 09:00 Asia/Taipei.

```powershell
uv run python "$r\generate_predictions.py" shadow --template $officialTemplate --update $organizerBundle --previous-session $priorSession
```

The command builds one corrected F0 snapshot and produces 50 binary calls in template order for each of the seven existing W4 shadow arms and four C1 B arms. It saves the timestamp, model and input hashes, training cutoffs, template order, per-arm CSVs and continuous C1 forecasts in `local/shadow/prospective/<date>/`. Late runs go to the separate retrospective ledger. Failures are recorded in `local/shadow/failures/`. The active competition workflow continues to use L3-B. W4-1-B is the primary shadow candidate and C1-1-B is the primary arm within C1.

When all 50 genuine outcomes for a prospective date arrive in an organizer bundle, score the frozen files:

```powershell
uv run python "$r\score.py" shadow --date $predictionDate --outcomes $completedOrganizerBundle
```

The scorer verifies the stored predictions and writes separate local scores. The shadow workflow runs manually and saves files locally.
