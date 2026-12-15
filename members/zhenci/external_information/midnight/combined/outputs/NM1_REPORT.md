# NM1 results

NM1 combines the original lagged TX and disclosure-count blocks into 31 logical fields. 

| Decision | 2023 | 2024 | 2025 | Equal-year | Worst four months |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | +0.00023309 | +0.00134714 | +0.00054047 | +0.00070690 | −0.00035555 |
| B | +0.00038609 | +0.00123960 | +0.00043203 | +0.00068591 | −0.00008534 |

| B reference | Equal-year difference | Paired 95% interval |
| --- | ---: | ---: |
| L2-B | +0.00013671 | [−0.00020178, +0.00043530] |
| M1-Lag-B | +0.00004913 | [+0.00000012, +0.00009822] |
| N1-MOPS-B | +0.00016005 | [−0.00018151, +0.00044802] |

NM1-B's historical gain over L2-B came from market direction and was partly offset by weaker stock selection. Its gain over M1-Lag-B was mostly stock selection. The paired interval against M1-Lag-B is just above zero on reused exploratory folds.

Local Phase 1 B was **+0.00050469**. Phase 2 B accumulated **−0.03072161** over four exact-template dates.

[Yearly score, accuracy, AUC and up rate](../local/training/fold_metrics.csv) · [All paired A/B estimates](../local/training/paired_uncertainty.csv) · [Coefficients and missingness](../local/training/coefficients.csv) · [Block logits](../local/training/block_logit.csv) · [Runtime](../local/training/runtime.csv)
