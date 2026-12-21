# Pooled MLP and genetic hyperparameter search

The original MLP from Jianxuan's Stage 6 remains the preferred MLP configuration in this experiment. The first genetic and random searches selected the same initial candidate, which performed worse on subsequent evaluation periods.

## Design

All arms use the 21 F0 fields, the original training-only preprocessing and plain adjusted intraday returns clipped at the training 1st and 99th percentiles. The MLP trains on returns multiplied by 100 and predicts up when the forecast is strictly positive. The baseline is the original `(64, 32)` ReLU MLP with Adam, learning rate 0.001, L2 penalty 0.001, batch size 512 and 20 epochs.

Both optimization methods evaluate 12 distinct configurations using the same four initial candidates. The GA evolves a population of four over three generations. The search covers layer sizes, L2 penalty, learning rate, batch size and epoch count. Activation and optimizer remain fixed. The original scikit-learn implementation has no dropout parameter. Each candidate is evaluated with seed 42 on expanding 2021 and 2022 validation years. Fitness is 75% of the equal-year mean plus 25% of the lower yearly score. The winning configuration is then fixed for evaluation on the standard 2023, 2024 and 2025 folds with all five shared seeds. Search uses no 2023–2026 outcomes. The evaluation years have already been inspected in previous studies, so the comparison remains exploratory.

The Phase 2 diagnostic fits each fixed configuration on the corrected W3 October dataset through October 30, 2026 (165,646 stock-date rows, seed 42), then scores the same 26 sessions from November 16 through December 21. E3 retains its original older fit. The previous Phase 2 scores are reproduced on identical keys. No file is submitted externally.

## Results

All scores below are mean official scores in basis points. Historical variability is the population standard deviation of the three annual means, each averaged over the five seeds.

| Arm | 2023 | 2024 | 2025 | Historical mean | Historical variability | Phase 2 mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original MLP | 4.86 | 6.67 | 6.99 | 6.17 | 0.94 | 3.10 |
| Random-search MLP | 4.18 | 6.42 | 6.73 | 5.78 | 1.14 | −9.02 |
| GA MLP | 4.18 | 6.42 | 6.73 | 5.78 | 1.14 | −9.02 |
| E3 | 6.11 | 3.91 | 9.19 | 6.40 | 2.16 | −20.79 |
| W4-4-B | — | — | — | — | — | 6.57 |
| Always down | — | — | — | — | — | 57.82 |

The two searches selected the same initial three-layer `(64, 32, 16)` model, with learning rate 0.001, L2 penalty 0.00001, batch 256 and ten epochs. Its inner fitness was 5.35 bps versus the original MLP's 3.45 bps. It lost on all three outer year means and won only six of the 15 paired seed/fold cells. The historical paired difference was −0.40 bps with a descriptive 95% interval of [−1.53, +0.72] bps. The Phase 2 difference was −12.11 bps with interval [−48.17, +24.23] bps. The limited search establishes no additional benefit from the GA.

The original MLP reproduced the reported Stage 6 values to their published precision and had lower Phase 2 daily standard deviation than E3 and W4-4-B (89.04, 103.18, and 110.70 bps respectively). Its Phase 2 score is positive and ranks second among the evaluated trained variants. The small, reused evaluation windows and paired intervals leave future superiority unresolved.

## Reproduction

From `final_project`, using the project environment, run the following command with a fresh output directory.

```powershell
& .\.venv\Scripts\python.exe members/zhenci/mlp/experiment.py --output members/zhenci/mlp/local/ga_repeat
```

The completed output is in `local/ga_v1`. It includes the search trials, selected configurations, 15 seed/fold metrics per MLP arm, historical scored predictions, Phase 2 daily and weekly comparisons, date-block paired intervals and the frozen October model artifacts. The output manifest records file hashes and the experimental design.
