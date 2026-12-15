# November Phase 2 replay

**L2-B led both November replay scopes among the six research candidates.** The active L3-B was outside that six-arm comparison. The small windows and source uncertainties make this evidence insufficient to justify a deployment switch.

| Scope | Dates | Keys per arm | L2-B cumulative | Next-highest cumulative |
| --- | ---: | ---: | ---: | ---: |
| Saved official templates | 4 of 11 | 200 of 550 | +0.00480378 | N1-MOPS-B +0.00120444 |
| Top50 roster diagnostic | 10 of 11 | 500 of 550 | −0.07412825 | N1-MOPS-B −0.07762233 |

Exact official keys were verified for November 18 and 23–25. November 16, 17, 19, 20, 26 and 27 had complete local outcomes and roster-based keys. November 30 had 50 frozen predictions per candidate. Its saved official template and complete local outcomes were unavailable. The administrator's scored-session and counted-upload status could not be verified from local files.

| Exact-template date | L2-B | M1-Lag-B | N1-B | Retrospective N2-B | NM1-B | Retrospective NM2-B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nov 18 | +0.003874 | −0.007330 | +0.002987 | +0.001103 | −0.007720 | −0.007111 |
| Nov 23 | +0.007270 | −0.013194 | +0.005295 | −0.005893 | −0.013194 | −0.013194 |
| Nov 24 | +0.006774 | +0.003306 | +0.006037 | +0.007252 | +0.003306 | +0.003306 |
| Nov 25 | −0.013114 | −0.013114 | −0.013114 | −0.013114 | −0.013114 | −0.013114 |

Each day is the mean signed adjusted intraday return over all 50 stocks. Cumulative score sums complete daily scores. The tables below preserve paired differences, cumulative paths, decomposition, winning and losing days, worst days and leave-one-date-out sensitivity.

The three saved L3-B CSVs scored **+0.00313270** locally over November 23–25. L2-B's frozen replay scored **+0.00092954** on the same three dates. The L3-B files are local copies with unverified upload or counted status. This three-day comparison is too small to establish a deployment winner.

## Inputs and limitations

The November 29 bundle supplied stock and global history. Each F0 reconstruction used strictly prior dates with blank target-day stock placeholders. The original stock and institutional lags and independent global staleness rules were applied. Scoring separately used the bundle's adjusted opens and closes through November 27. Overlapping adjusted opens and closes agreed across the local updates checked. Historical predictor availability and the effect of corporate-action or indicator revisions remain uncertain.

On November 24, 22 of 50 stocks have equal adjusted opening and closing prices, including 20 with all four OHLC fields equal. Earlier and later local bundles agree on those observations. The date meets the specified local price checks and remains in the replay. Omitting it as a sensitivity check still leaves L2-B first in both scopes.

Dated official TX files supplied all 11 eligible preceding overnight rows. The 50 historical MOPS issuer queries yielded complete five-day counts for the 50 stocks on each replay date under the documented coverage proxy. Five-day sentiment was available for 23–37 stocks per date. The July 2023 checkpoint existed before each replay date. Its corpus cutoff remains unverified, and both the historical report versions and the exact pre-midnight disclosure state remain uncertain. [TAIFEX calendar](https://www.taifex.com.tw/file/taifex/eng/eng4/2026Calendar_en.pdf) · [Pinned checkpoint model card](https://huggingface.co/bardsai/finance-sentiment-zh-base)

The 28-test midnight suite passed. Repeating frozen inference produced an identical Phase 2 predictions CSV hash.

[Daily scores and cumulative curve](../../combined/local/scores/PHASE2_REPLAY_DAILY_SCORES.csv) · [Summary and leave-one-out ranges](../../combined/local/scores/PHASE2_REPLAY_SUMMARY.csv) · [Paired comparisons](../../combined/local/scores/PHASE2_REPLAY_PAIRED.csv) · [Coverage and exclusions](../../combined/local/scores/PHASE2_REPLAY_COVERAGE.csv) · [Predictions](../../combined/local/scores/PHASE2_REPLAY_PREDICTIONS.csv) · [Scoring-only outcomes](../../combined/local/scores/PHASE2_SCORING_OUTCOMES.csv) · [Saved CSV reconciliation](../../combined/local/scores/PHASE2_ACTUAL_SUBMISSION_RECONCILIATION.csv) · [Run commands](../../combined/README.md)
