# N1 and retrospective N2 offline workflow

N1 tests historic company disclosure counts. N2 adds a fixed local classifier to the same versions of the same announcements. Both follow the exclusive 00:00 Asia/Taipei external cutoff. Historical statement timestamps and report coverage are used as exploratory proxies. N2's checkpoint was released during 2023, so the entire sentiment arm is retrospective. [Midnight policy](../policy/MIDNIGHT_AVAILABILITY_POLICY.md) · [Experiment prompt](../../../experiment_context/N1_N2_MOPS_Codex_Prompt.md)

Run from the `final_project` directory in PowerShell. Data and checkpoint acquisition use the official public MOPS search and the pinned model repository, respectively. Cache directories under `n1_mops/local/` are ignored by Git.

```powershell
$root = '.\members\zhenci\external_information\midnight'
$m = "$root\n1_mops"
$py = '.\.venv\Scripts\python.exe'
$env:UV_CACHE_DIR = '.uv-cache'
uv pip install --target "$m\local\nlp_dependencies" --python $py -r "$root\n2_mops\requirements_nlp.txt"
& $py "$root\n2_mops\sentiment.py" download
& $py "$root\n2_mops\sentiment.py" sanity
& $py "$m\corpus.py"
& $py "$m\build_mops.py" --sentiment
& $py "$m\experiment.py" baseline-replay
& $py "$m\experiment.py" historical
& $py "$m\experiment.py" phase1
& $py "$m\report.py"
& $py -m unittest discover -s "$root\tests" -v
```

The issuer-year route supports blank day fields for whole-year requests. It is checked against an overlapping month on each exchange. The fixed plan covers 950 issuer ranges with annual history, late-2019 warm-up, and the Phase 1 months including late May. Rerunning acquisition validates and reuses completed cache entries. `--max-new` bounds additional requests for a partial run. The command stops on access/rate-limit responses, with one request at a time and bounded retry behavior.

`build_mops.py` records incomplete windows separately from zero events. No-match ranges require both calibrated application semantics and independent issuer-activity evidence. A version conflict with stable event time keeps the count and clears the affected title sentiment. The optional `--warm-cache` computes text scores on complete windows in the existing cache without reading stock outcomes. The model training command requires the fixed collection plan to be populated and checks all original stock-date keys. If N2 is unavailable, omit `--sentiment` and run N1. If materializing sentiment was interrupted, `--resume-sentiment` verifies the frozen N1 matrix and resumes from the title cache. To replay a completed run in alternate paths, use `--output` for the matrices and corresponding `--matrix`, `--history`, `--phase1`, and `--submissions` options for experiment commands.

The experiment fits one new model per representation per fold. Phase 1 runs only the predefined B rules from a final fit through December 31, 2025. All CSVs are exploratory and require source review before any official use. The repository's existing frozen Phase 2 workflow is separate.

[Acquisition results](outputs/MOPS_ACQUISITION_REPORT.md) · [Checkpoint audit](../n2_mops/outputs/NLP_MODEL_AND_TEMPORAL_AUDIT.md) · [Ablation results](../outputs/MOPS_ABLATION_SUMMARY.md)
