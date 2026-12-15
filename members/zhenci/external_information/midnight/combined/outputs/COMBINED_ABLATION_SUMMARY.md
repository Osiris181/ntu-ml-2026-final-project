# Combined external-feature results

NM1 and retrospective NM2 improved historical mean B scores relative to L2-B. Both lost to L2-B in 2025, on the local Phase 1 replay and on the November Phase 2 replay. L2-B leads the six November research candidates.

| Arm | Historical mean A | Historical mean B | Local Phase 1 B | Phase 2 cumulative B, 4 exact-template days | Phase 2 average B, same 4 days | Phase 2 cumulative B, 10-day diagnostic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2 | +0.00054579 | +0.00054920 | +0.00065930 | **+0.00480378** | **+0.00120095** | **−0.07412825** |
| M1-Lag | +0.00070096 | +0.00063678 | +0.00056841 | −0.03033149 | −0.00758287 | −0.08961802 |
| N1-MOPS | +0.00053254 | +0.00052586 | **+0.00069810** | +0.00120444 | +0.00030111 | −0.07762233 |
| N2-MOPS, retrospective | +0.00056114 | +0.00059210 | +0.00047359 | −0.01065162 | −0.00266290 | −0.09166644 |
| NM1 | +0.00070690 | +0.00068591 | +0.00050469 | −0.03072161 | −0.00768040 | −0.10672715 |
| NM2, retrospective | +0.00073438 | **+0.00073200** | +0.00038853 | −0.03011232 | −0.00752808 | −0.09825164 |

Phase 1 matched 4,200 stock-date outcomes per arm. Frozen inference reproduced the four saved control CSVs exactly. L2-B's score rounds to the recorded +0.000659 at six decimals. The official receipt was unavailable. [Local Phase 1 scores](../local/scores/PHASE1_LOCAL_SCORES.csv)

Historical training used the L2 recipe, the original return weights, 100 training stocks, 50 evaluation stocks and three expanding folds. A and B reuse the same fit. All MOPS frequency columns matched the stored N2 frequency block, including missing values. The original audited row hashes validated the TX block. Inaccessible original M1-Lag fold and final files were recreated locally from the fixed recipe. All six yearly M1-Lag scores reproduced the published values at displayed precision, and its Phase 1 calls matched the archived CSV.

The Phase 2 primary comparison covers 4 dates and 200 keys per arm. The roster diagnostic covers 10 dates and 500 keys per arm. November 30 needs the official daily template and complete local prices. Historical publication versions, retention terms and official receipt reconciliation remain unresolved. NM2 inherits the sentiment checkpoint's post-2023-validation-start chronology.

[NM1 report](NM1_REPORT.md) · [NM2 report](NM2_REPORT.md) · [Paired historical estimates](../local/training/paired_uncertainty.csv) · [Training manifest](../local/training/manifest.json) · [Phase 2 coverage](../../phase2_replay/outputs/PHASE2_REPLAY_REPORT.md) · [Run commands](../README.md)
