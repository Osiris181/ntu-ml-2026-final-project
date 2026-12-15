# Retrospective NM2 results

NM2 appends N2's frozen sentiment block to NM1, for 40 logical fields. The sentiment model's July 2023 release makes historical NM2 results retrospective.

| Decision | 2023 | 2024 | 2025 | Equal-year | Worst four months |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | +0.00027159 | +0.00139262 | +0.00053893 | +0.00073438 | −0.00043719 |
| B | +0.00046979 | +0.00124554 | +0.00048067 | +0.00073200 | −0.00000191 |

| B reference | Equal-year difference | Paired 95% interval |
| --- | ---: | ---: |
| NM1-B | +0.00004609 | [−0.00000965, +0.00010271] |
| N2-MOPS-B | +0.00013990 | [−0.00020103, +0.00042508] |
| L2-B | +0.00018280 | [−0.00015405, +0.00048009] |
| M1-Lag-B | +0.00009522 | [+0.00002901, +0.00016032] |

Most of the historical improvement over NM1-B came from stock selection. The interval against NM1-B includes zero.

Local Phase 1 B was **+0.00038853**. Phase 2 B accumulated **−0.03011232** over four exact-template dates.

[Yearly score, accuracy, AUC and up rate](../local/training/fold_metrics.csv) · [All paired A/B estimates](../local/training/paired_uncertainty.csv) · [Coefficients and missingness](../local/training/coefficients.csv) · [Block logits](../local/training/block_logit.csv) · [Runtime](../local/training/runtime.csv)
