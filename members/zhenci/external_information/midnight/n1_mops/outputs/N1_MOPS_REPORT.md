# N1-MOPS controlled results

The archived disclosure timestamp and query coverage are exploratory proxies. 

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

Probability scores come from return-weighted fitting. See the ablation summary for runtime, coverage, uncertainty and Phase 1 replay.