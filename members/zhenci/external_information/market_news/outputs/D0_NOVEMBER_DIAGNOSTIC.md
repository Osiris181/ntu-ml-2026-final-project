# D0 November replay diagnostic

L3-B's losses in the ten-session roster replay were largely directional. Its cumulative market-direction contribution was −0.06054, partly offset by +0.02314 from stock selection. It predicted up for 84% of stocks on November 19 when only 6% rose, 100% on November 25 when 28% rose, and 6% on November 26 when 74% rose. November 19 was L3-B's largest daily loss at −0.03046. Across the ten sessions, mean intraday returns were negative on seven dates and actual up rates averaged 31.6%. On November 24 the mean overnight gap was +7.88% and mean close-to-close return was +7.50%, yet mean open-to-close return was −0.33%. Overnight and close-to-close conditions can give the opposite answer to the prediction target.

| Replay arm | Four template dates, cumulative | Ten roster dates, cumulative | Ten-date direction | Ten-date stock selection |
| --- | ---: | ---: | ---: | ---: |
| L3-B | +0.01581 | −0.03741 | −0.06054 | +0.02314 |
| L2-B | +0.00480 | −0.07413 | −0.08350 | +0.00937 |
| E3 | −0.03046 | −0.04410 | −0.02850 | −0.01559 |
| EN1-L2L3 | +0.01672 | −0.05370 | −0.07782 | +0.02411 |
| M1-Lag-B | −0.03033 | −0.08962 | −0.09548 | +0.00586 |
| N1-MOPS-B | +0.00120 | −0.07762 | −0.08536 | +0.00774 |
| N2-MOPS-retrospective-B | −0.01065 | −0.09167 | −0.08783 | −0.00384 |
| NM1-B | −0.03072 | −0.10673 | −0.10768 | +0.00095 |
| NM2-retrospective-B | −0.03011 | −0.09825 | −0.09825 | +0.00000 |
| Always-Up | −0.00494 | −0.11085 | −0.11085 | 0 |
| Always-Down | +0.00494 | +0.11085 | +0.11085 | 0 |
| Previous stock direction | −0.02998 | +0.00770 | +0.00907 | −0.00137 |
| Previous eligible TAIEX direction | −0.02790 | −0.10681 | −0.10681 | 0 |

The full table includes all 12 learned arms. Previous-stock and previous-TAIEX signs were available for every scored key. A missing sign would produce a down call. These outcome summaries are descriptive, including the always-down result and the previous-stock candidate, which has no verified identity with the competition's Previous day baseline.

The previously frozen four saved-template dates were November 18 and 23–25, with 200 keys. The separate roster replay covered November 16–20 and 23–27, with 500 keys. November 30 had 50 frozen feature rows and zero local realized rows. The three saved L3-B CSVs and one E3 CSV matched all 200 corresponding replay calls. The saved CSVs' counted-upload status remains unverified. Local scores use the November 29 market bundle. [Coverage](../local/diagnostics/D0_coverage.csv) · [Saved-file reconciliation](../local/diagnostics/D0_saved_submission_reconciliation.csv)

The audit rebuilt F0 from predated raw slices for all 550 keys. Stock lags, global source dates, template order and archived weighted calls reproduced. All 11 dates had complete F0 and no stale global inputs under the five-calendar-day rule. The TX features used the prior trading date and a scheduled session end before midnight across the 11 dates. Actual archive release and historical versions remain unverified. The 1-day MOPS sentiment inputs had 33–50 missing target-stock values on the ten complete dates. The frozen preprocessors filled missing sentiment inputs and retained the associated availability flags. [Input audit](../local/diagnostics/D0_input_audit.csv)

The futures block contributed −1.362 to M1-Lag-B's logit on November 26. Its actual prediction was 0% up, while removing just that additive term with frozen weights held fixed would have produced 62% up. On November 25 removing the same block would have moved the M1-Lag-B up rate from 100% to 96%. In N2, removing the sentiment block on November 26 would have moved the up rate from 20% to 8%. These calculations describe the fitted logits. The relative value of external information over future sessions remains uncertain. [Block diagnostics](../local/diagnostics/D0_external_block_diagnostics.csv)

[Daily scores, rates and return statistics](../local/diagnostics/D0_daily.csv) · [Complete cumulative results](../local/diagnostics/D0_summary.csv) · [Disagreements vs L2-B and L3-B](../local/diagnostics/D0_disagreements.csv) · [Lineage](../local/diagnostics/D0_manifest.json)
