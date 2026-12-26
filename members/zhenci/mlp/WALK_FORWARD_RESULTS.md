# Monthly walk-forward results, 2022–2025

The registered monthly comparison completed all 48 months and 970 trading dates, with 480 neural fits and 48 Ridge fits. The disclosure-count MLP did not satisfy the pre-registered improvement rule against either comparator. Monthly W4-4-B achieved the highest full-period mean, while the disclosure-count MLP led during 2025.

## Official scores by year

All scores are means in basis points per trading day. The five MLP seeds are averaged within each trading date. The deterministic Ridge result is counted once.

| Model | 2022 | 2023 | 2024 | 2025 | Full period | Positive months |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-baseline | 1.64 | 1.17 | 9.40 | 7.35 | 4.89 | 34/48 |
| MLP-counts | 2.60 | 0.89 | 8.60 | 7.98 | 5.02 | 35/48 |
| W4-4-B-monthly | 7.48 | 5.65 | 15.47 | 4.75 | 8.34 | 39/48 |

The full-period standard deviations of daily scores are 44.43, 43.84 and 52.31 bps, respectively. The worst months are −10.61, −13.25 and −16.73 bps. The 727-session 2022–2024 means were 4.07, 4.03 and 9.54 bps; the 243-session 2025 means were 7.35, 7.98 and 4.75 bps. These are previously inspected historical periods, recorded as retrospective rather than an untouched replication set.

## Registered paired tests

| MLP-counts compared with | Mean difference (bps) | 20-day block 95% interval (bps) | Positive difference months | Holm-adjusted p | Qualifies |
| --- | ---: | ---: | ---: | ---: | --- |
| MLP-baseline | +0.13 | [−0.77, +0.98] | 22/48 | 0.7671 | No |
| W4-4-B-monthly | −3.32 | [−6.97, +0.12] | 18/48 | 0.1316 | No |

Both 5-day and 60-day circular block sensitivity intervals also include zero. The test uses 10,000 draws and resamples complete trading dates. Monthly W4-4-B uses all eligible preceding dates, while the neural models reserve 120 preceding trading dates for early stopping. The Ridge comparison measures the competing monthly policies; the primary MLP feature contrast has identical fitting and validation keys.

## Early stopping

Both neural variants selected a median of one epoch. Average selected epochs were 2.18 for the baseline and 2.13 for the count-enhanced arm. This is a substantial change from the earlier fixed 20-epoch experiments. The result suggests that the stopping objective and monthly training window deserve separate investigation. The registered MSE stopping rule is retained in this experiment.

## Reproduction

The design was saved in [WALK_FORWARD_PROTOCOL.md](WALK_FORWARD_PROTOCOL.md) and its registration file before execution. All monthly cutoffs and output file hashes were verified. Complete results are in `local/walk_forward_v1`. To reproduce in a fresh output directory from `final_project`:

```powershell
& .\.venv\Scripts\python.exe members/zhenci/mlp/walk_forward.py --output members/zhenci/mlp/local/walk_forward_repeat --workers 3
```

The run supports `--resume` to recover completed months under identical registered settings. The output includes row-level predictions, selected epoch traces, daily and monthly scores, and the paired tests. The missing 2026 MOPS training coverage prevented the complete 2026 monthly policy replay in this run.
