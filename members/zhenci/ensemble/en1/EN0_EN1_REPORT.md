# EN0 and EN1 results

**Keep L3-B as the Phase 2 reference.** The predefined EN1-L2L3 averaged below both linear constituents historically. It led the four exact-template Phase 2 dates by a small margin over L3-B, then lagged L3-B in the ten-day roster diagnostic. Track EN1-L2L3 as a fixed prospective shadow if running it alongside L3-B is practical. The results do not support replacing L3-B or prioritizing an E3 blend for live use.

## Historical validation and local Phase 1

| Arm | 2023 | 2024 | 2025 | Equal-year | Worst four months | Local Phase 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2-B | +0.00010668 | +0.00093735 | +0.00060358 | +0.00054920 | −0.00011757 | **+0.00065930** |
| L3-B | +0.00016773 | +0.00096069 | +0.00056415 | +0.00056419 | +0.00001377 | −0.00002880 |
| E3 | +0.00061150 | +0.00039108 | +0.00091892 | +0.00064050 | +0.00028673 | −0.00006194 |
| EN1-L2L3 | +0.00009730 | +0.00091078 | +0.00056420 | +0.00052409 | −0.00007700 | +0.00034042 |
| EN1-L2E3 | +0.00041453 | +0.00084178 | +0.00075374 | +0.00067002 | +0.00001833 | −0.00023843 |
| EN1-L3E3 | +0.00040111 | +0.00073102 | +0.00083869 | +0.00065694 | +0.00013030 | −0.00025355 |
| EN1-L2L3E3 | +0.00031455 | +0.00102924 | +0.00085249 | **+0.00073209** | −0.00003717 | +0.00005864 |

EN1-L2L3 lost to L2-B in all three folds. Its mean differences versus L2-B and L3-B were −0.00002511 and −0.00004010. Both paired 95% intervals cross zero. EN1-L2E3 and EN1-L3E3 each beat both linear controls in two years and on the equal-year mean. Their intervals against both linear controls include zero. EN1-L2L3E3 beat both linear controls in each year, with equal-year gains of +0.00018289 versus L2-B and +0.00016790 versus L3-B. Paired intervals for those gains were [+0.00001880, +0.00035251] and [+0.00002620, +0.00031055]. Its interval versus E3 crosses zero, and its worst four-month result deteriorated versus L3-B and E3. The intervals use 3,000 paired five-session circular block draws within years, seed 42. All folds were previously inspected.

All three reconstructed Phase 1 controls matched the original CSVs cell for cell on the 50-stock × 84-date template. The local L2 and E3 scores round to the reported +0.000659 and −0.000062. Official receipts were unavailable. Local returns came from the original data through August and the supplied November 7 update for September. All four EN1 Phase 1 CSVs passed the same key, order and binary checks. [Phase 1 metrics](local/scores/phase1_scores.csv) · [Exploratory CSVs](local/phase1) · [Paired historical intervals](local/study/historical_paired_ci.csv) · [Yearly accuracy, AUC, up rate and decomposition](local/study/historical_fold_scores.csv)

## EN0 diversity and frozen scales

The two linear models had historical signed-margin Pearson correlations of 0.938–0.953, agreed on 91.2–92.1% of calls and had daily-score correlations of 0.879–0.966. E3 correlated less with each linear constituent (margin Pearson 0.237–0.292, binary agreement 52.9–57.6%). That diversity was useful historically in the three-way blend and came with weaker Phase 2 results. The disagreement tables distinguish conditional per-row score from contribution to the whole sample. Daily tables retain rank correlation, undefined cases, date-level agreement, common direction and the fraction both missed.

All 12 model/preprocessor pairs were reused. The study verified 36,189 held-out predictions per member. L2 used the archived return-weighted L2 logistic model. L3 used the unweighted alpha=1 Ridge fit with delta equal to 5% of the training mean absolute return. E3 reused the original 100-round F0 binary-logistic booster and TAIEX rule. Signed margins reproduced all archived historical calls. The final mean absolute training-margin scales were 0.05935431, 0.00194602 and 0.12042098 for L2, L3 and E3. Each scale was calculated on that fit's training keys only. E3's held-out absolute margins averaged 74–86% of its corresponding training scales across folds. Normalized margins have no probability or return calibration.

[Diversity and disagreement table](local/study/EN0_diversity.csv) · [Per-date diversity](local/study/EN0_daily_diversity.csv) · [Scale, verified inference and runtime](local/study/constituent_verification.csv) · [Frozen scale manifest](local/study/frozen_scales.json)

## Matched November Phase 2 replay

| Arm | Four exact-template dates, cumulative | Same dates, daily average | Ten roster dates, cumulative | Same dates, daily average |
| --- | ---: | ---: | ---: | ---: |
| L2-B | +0.00480378 | +0.00120095 | −0.07412825 | −0.00741283 |
| L3-B | +0.01580994 | +0.00395248 | **−0.03740734** | **−0.00374073** |
| E3 | −0.03046082 | −0.00761521 | −0.04409544 | −0.00440954 |
| EN1-L2L3 | **+0.01672445** | **+0.00418111** | −0.05370336 | −0.00537034 |
| EN1-L2E3 | −0.03724622 | −0.00931155 | −0.10360074 | −0.01036007 |
| EN1-L3E3 | −0.02343824 | −0.00585956 | −0.06432083 | −0.00643208 |
| EN1-L2L3E3 | −0.01992729 | −0.00498182 | −0.07560031 | −0.00756003 |

The exact-template dates are November 18 and 23–25, with 200 keys per arm. The roster diagnostic covers November 16–20 and 23–27, with 500 keys per arm. November 30 has verified F0 and frozen predictions. The local outcome bundle still ends November 27, so the extension has zero additional scorable days. All three saved L3-B files for November 23–25 matched the replay calls exactly on 150 keys. Official counted-upload status is unverified.

The primary blend beat L3-B by +0.00091451 cumulatively across four days and trailed it by −0.01629602 over ten. Its worst daily result over ten days was −0.02972963, slightly above L3-B's −0.03046227, with three positive days versus four for L3-B. Both E3 pairs lost to L3-B in each replay scope. Cumulative scores sum complete daily means.

The replay reused the hashed F0 matrices from the November 29 data bundle. Each day's F0 excluded target-date stock outcomes and followed the existing pre-09:00 prior-session and global lag rules. Archive publication times, historical adjustments and revisions remain unverified. Phase 1 and Phase 2 were retrospective, with outcomes attached only after predictions were frozen. No scores were filled for missing outcomes.

[Daily scores, up rates and decomposition](local/scores/phase2_daily.csv) · [Paired daily deltas](local/scores/phase2_paired_daily_deltas.csv) · [Coverage](local/scores/phase2_coverage.csv) · [Four-day cumulative plot](local/scores/phase2_official_template_keys.png) · [Ten-day cumulative plot](local/scores/phase2_roster_diagnostic.png) · [Saved L3-B reconciliation](local/scores/phase2_saved_l3_reconciliation.csv)

Seven automated EN1 tests passed. Repeated frozen inference produced the same Phase 2 prediction file hash, and a single supplied official template produced 50 checked EN1-L2L3 predictions. [Run commands](README.md)
