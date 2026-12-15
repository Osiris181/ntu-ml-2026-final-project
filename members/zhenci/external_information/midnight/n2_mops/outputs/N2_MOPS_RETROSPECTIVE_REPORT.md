# N2-MOPS-retrospective controlled results

The archived disclosure timestamp and query coverage are exploratory proxies. The sentiment checkpoint was released after validation began.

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

Probability scores come from return-weighted fitting. See the ablation summary for runtime, coverage, uncertainty and Phase 1 replay.