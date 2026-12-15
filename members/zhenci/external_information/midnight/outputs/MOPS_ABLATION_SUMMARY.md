# MOPS ablation summary

N1 uses six disclosure-frequency and coverage fields. N2 uses the identical N1 fields and nine title-sentiment and coverage fields. Both are offline. N2 additionally uses a postdated checkpoint and is outside point-in-time model recommendations. M1-Lag is separate and was excluded from the inputs.

The archived L2 recipe uses mean-normalized absolute adjusted intraday-return weights, C=1, pure L2, lbfgs, unchanged F0, the original train-fitted median/scaling and one-hot encoding, and fixed rules A and B. January–May 2026 supplied no fitting or selection labels. The official scorer evaluates identical stock-date keys.

Evaluator regression reproduced all six archived L2 fold scores and the hashed L2-B CSV's local Phase 1 score +0.00065930. This matches the recorded +0.000659 at six decimal places. The official server receipt was unavailable.

## N1-MOPS controlled results

| Arm | 2023 | 2024 | 2025 | Equal-year | Worst four months |
| --- | --- | --- | --- | --- | --- |
| L2-A | -0.00002591 | +0.00079906 | +0.00086422 | +0.00054579 | -0.00049846 |
| L2-B | +0.00010668 | +0.00093735 | +0.00060358 | +0.00054920 | -0.00011757 |
| N1-MOPS-A | +0.00005653 | +0.00074030 | +0.00080078 | +0.00053254 | -0.00041198 |
| N1-MOPS-B | +0.00011485 | +0.00091302 | +0.00054971 | +0.00052586 | -0.00012061 |

| Arm | Comparison | Period | Delta | Paired 95% CI |
| --- | --- | --- | --- | --- |
| N1-MOPS-A | L2-A | 2023 | +0.00008244 | [-0.00000237, +0.00016938] |
| N1-MOPS-A | L2-A | 2024 | -0.00005876 | [-0.00016032, +0.00003758] |
| N1-MOPS-A | L2-A | 2025 | -0.00006344 | [-0.00016549, +0.00003786] |
| N1-MOPS-A | L2-A | equal_year | -0.00001325 | [-0.00006829, +0.00004241] |
| N1-MOPS-B | L2-B | 2023 | +0.00000818 | [-0.00008189, +0.00009337] |
| N1-MOPS-B | L2-B | 2024 | -0.00002434 | [-0.00011440, +0.00006133] |
| N1-MOPS-B | L2-B | 2025 | -0.00005386 | [-0.00014190, +0.00003828] |
| N1-MOPS-B | L2-B | equal_year | -0.00002334 | [-0.00007462, +0.00002837] |

| Arm | Direction accuracy | ROC AUC | Predicted up | Market component | Stock selection |
| --- | --- | --- | --- | --- | --- |
| L2-A | 50.14% | 0.5182 | 59.71% | +0.00014700 | +0.00039879 |
| L2-B | 50.01% | 0.5182 | 60.69% | +0.00019305 | +0.00035616 |
| N1-MOPS-A | 50.14% | 0.5181 | 59.85% | +0.00014394 | +0.00038860 |
| N1-MOPS-B | 49.89% | 0.5181 | 60.87% | +0.00018381 | +0.00034205 |

## N2-MOPS-retrospective controlled results

| Arm | 2023 | 2024 | 2025 | Equal-year | Worst four months |
| --- | --- | --- | --- | --- | --- |
| L2-A | -0.00002591 | +0.00079906 | +0.00086422 | +0.00054579 | -0.00049846 |
| L2-B | +0.00010668 | +0.00093735 | +0.00060358 | +0.00054920 | -0.00011757 |
| N2-MOPS-retrospective-A | +0.00004578 | +0.00076233 | +0.00087531 | +0.00056114 | -0.00040580 |
| N2-MOPS-retrospective-B | +0.00021782 | +0.00093583 | +0.00062264 | +0.00059210 | -0.00012089 |

| Arm | Comparison | Period | Delta | Paired 95% CI |
| --- | --- | --- | --- | --- |
| N2-MOPS-retrospective-A | L2-A | 2023 | +0.00007168 | [-0.00005306, +0.00019967] |
| N2-MOPS-retrospective-A | L2-A | 2024 | -0.00003673 | [-0.00017408, +0.00009331] |
| N2-MOPS-retrospective-A | L2-A | 2025 | +0.00001109 | [-0.00015608, +0.00018452] |
| N2-MOPS-retrospective-A | L2-A | equal_year | +0.00001535 | [-0.00006971, +0.00009529] |
| N2-MOPS-retrospective-B | L2-B | 2023 | +0.00011114 | [+0.00001473, +0.00020710] |
| N2-MOPS-retrospective-B | L2-B | 2024 | -0.00000153 | [-0.00012803, +0.00012950] |
| N2-MOPS-retrospective-B | L2-B | 2025 | +0.00001907 | [-0.00010930, +0.00014084] |
| N2-MOPS-retrospective-B | L2-B | equal_year | +0.00004290 | [-0.00002643, +0.00011206] |
| N2-MOPS-retrospective-A | N1-MOPS-A | 2023 | -0.00001076 | [-0.00010301, +0.00007688] |
| N2-MOPS-retrospective-A | N1-MOPS-A | 2024 | +0.00002203 | [-0.00007343, +0.00011561] |
| N2-MOPS-retrospective-A | N1-MOPS-A | 2025 | +0.00007453 | [-0.00006325, +0.00020811] |
| N2-MOPS-retrospective-A | N1-MOPS-A | equal_year | +0.00002860 | [-0.00003475, +0.00009192] |
| N2-MOPS-retrospective-B | N1-MOPS-B | 2023 | +0.00010297 | [+0.00000203, +0.00020132] |
| N2-MOPS-retrospective-B | N1-MOPS-B | 2024 | +0.00002281 | [-0.00010118, +0.00013975] |
| N2-MOPS-retrospective-B | N1-MOPS-B | 2025 | +0.00007293 | [-0.00004665, +0.00018952] |
| N2-MOPS-retrospective-B | N1-MOPS-B | equal_year | +0.00006624 | [-0.00000000, +0.00012993] |

| Arm | Direction accuracy | ROC AUC | Predicted up | Market component | Stock selection |
| --- | --- | --- | --- | --- | --- |
| L2-A | 50.14% | 0.5182 | 59.71% | +0.00014700 | +0.00039879 |
| L2-B | 50.01% | 0.5182 | 60.69% | +0.00019305 | +0.00035616 |
| N2-MOPS-retrospective-A | 50.13% | 0.5191 | 59.94% | +0.00013509 | +0.00042605 |
| N2-MOPS-retrospective-B | 50.04% | 0.5191 | 60.84% | +0.00018412 | +0.00040797 |

The date-paired intervals use 3,000 circular five-trading-day blocks within each year, seed 42. The official return-weighted score splits into the product of daily mean signed predictions and mean returns, plus the within-day population covariance. Metrics aggregate all required stock-date rows.

| Arm | Fold | Fit seconds | Inference seconds | Iterations |
| --- | --- | --- | --- | --- |
| N1-MOPS | 2023 | 1.91 | 0.090 | 89 |
| N2-MOPS-retrospective | 2023 | 2.33 | 0.090 | 119 |
| N1-MOPS | 2024 | 1.84 | 0.086 | 73 |
| N2-MOPS-retrospective | 2024 | 2.00 | 0.084 | 74 |
| N1-MOPS | 2025 | 1.78 | 0.077 | 67 |
| N2-MOPS-retrospective | 2025 | 1.92 | 0.080 | 63 |

| B comparison | Control | Official mean delta | Market delta | Stock-selection delta |
| --- | --- | --- | --- | --- |
| N1-MOPS-B | L2-B | -0.00002334 | -0.00000923 | -0.00001411 |
| N2-MOPS-retrospective-B | L2-B | +0.00004290 | -0.00000892 | +0.00005182 |
| N2-MOPS-retrospective-B | N1-MOPS-B | +0.00006624 | +0.00000031 | +0.00006593 |

N1-MOPS-B beat L2-B in 1 of the three validation years. Its paired equal-year interval includes zero.

N2-MOPS-retrospective-B beat L2-B in 2 of the three validation years. Its paired equal-year interval includes zero.

N2-MOPS-retrospective-B beat N1-MOPS-B in 3 of the three validation years. Its paired equal-year interval includes zero.

## Phase 1 local replay

| Candidate | Official score | Delta vs L2-B | Stock selection | Market component |
| --- | --- | --- | --- | --- |
| L2-B | +0.00065930 | +0.00000000 | +0.00088064 | -0.00022134 |
| N1-MOPS-B | +0.00069810 | +0.00003880 | +0.00081893 | -0.00012083 |
| N2-MOPS-retrospective-B | +0.00047359 | -0.00018571 | +0.00062826 | -0.00015467 |

Retrospective N2-B minus N1-B was -0.00022450.

Each predefined B candidate uses the final fit through December 31, 2025. The official template was validated at 50 stocks, 84 dates and 4,200 binary predictions per candidate. Outcomes came from original adjusted market prices and the supplied November 7 update. Phase 1 is previously examined development data and was scored after freezing.

## Recommendation

Keep L2-B as the reference and interpret these arms as offline evidence. Before considering official use, verify history completeness, original publication versions and historical retention terms. Retrospective N2 is a diagnostic of this checkpoint.

[Daily scores](../n1_mops/local/experiment_v1/history/daily_scores.csv) · [Monthly scores](../n1_mops/local/experiment_v1/history/monthly_scores.csv) · [Pooled metrics](../n1_mops/local/experiment_v1/history/pooled_metrics.csv) · [Full paired results](../n1_mops/local/experiment_v1/history/paired_intervals.csv) · [Coefficients and coverage](../n1_mops/local/experiment_v1/history/coefficients.csv) · [Block logit contributions](../n1_mops/local/experiment_v1/history/block_logit.csv)

[Data acquisition and coverage](../n1_mops/outputs/MOPS_ACQUISITION_REPORT.md) · [Sentiment checkpoint audit](../n2_mops/outputs/NLP_MODEL_AND_TEMPORAL_AUDIT.md) · [Run commands](../n1_mops/N1_N2_RUNBOOK.md)

The local 24-test midnight suite passed, including MOPS query-boundary, event identity, version, sentiment, preprocessing, scoring and template checks.
