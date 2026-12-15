# W3 updated training period experiment

**Keep the current L3-B deployment.** The October refit, W3-2-B, improved the 12-day roster replay by +0.02894572 cumulative versus corrected L3-B. It fell short by −0.00108269 on the five completed dates with saved official templates. The analogous October update lost to the previous year-end fit under rule B in all three historical years. If one candidate is tracked prospectively, W3-2-B is the one to compare alongside corrected L3-B. The current evidence is too mixed for a switch. W3-1-B trailed corrected L3-B on Phase 1 and in both original and extended Phase 2 scopes.

## Frozen configurations

Both refits used the shared 21 F0 features, all 100 stocks, uniform weights, decimal adjusted open-to-close returns, and Ridge `alpha=1.0`, `fit_intercept=True`, `solver=auto`. Each fit learned its own numeric medians, population-standardized values and categorical one-hot encoding. Both rules reuse each fit's continuous predictions. A predicts up strictly above zero. The predefined primary rule B uses threshold `+delta` for negative prior eligible TAIEX, `−delta` for nonnegative, and zero for missing. The original model is frozen through 2025 and its threshold delta is 0.00068498.

| Fit | Inclusive cutoff | Last training observation | Training rows | B delta |
| --- | --- | --- | ---: | ---: |
| W3-1 | 2026-05-31 | 2026-05-29 | 155,347 | 0.00070084 |
| W3-2 | 2026-10-31 | 2026-10-30 | 165,646 | 0.00072079 |

The fits consumed the hashed W3 training exports. The May export ends before the organizer update window. The October export excludes the 500 September–October closure placeholders from stock history, keeps genuine global observations on Taiwan closures, and omits 3665's suspended June 10 observation. The cutoff check ran before fitting the preprocessor. The corrected inference path slices raw stock and global inputs strictly before each prediction date. The historical organizer adjustment recipe, exact indicator definitions, publication times, and the vintage of retrospective corrections remain partly unverified. [Prepared-data evidence](../data_compatibility/W3_TRAINING_EXTENSION_REPORT.md) · [W3-1 manifest](local/frozen/W3-1/manifest.json) · [W3-2 manifest](local/frozen/W3-2/manifest.json)

## Phase 1 on the 4,200 official keys

| Arm | Local official score | Direction accuracy | Predicted up | Agreement with corrected L3-B |
| --- | ---: | ---: | ---: | ---: |
| L3-B-original | −0.00002880 | 49.67% | 47.21% | 100.00% |
| L3-B-corrected | −0.00002880 | 49.67% | 47.21% | 100.00% |
| W3-1-B | −0.00021424 | 49.33% | 43.31% | 95.33% |
| W3-1-A | −0.00005802 | 50.33% | 41.93% | 86.57% |

Actual up rate was 47.17%. Both controls matched the saved original L3-B CSV. The original Phase 1 data vintage (`updated_data_7_Nov`) had no stock closure placeholders inside the Phase 1 window, so the importer correction alone changed zero F0 cells. W3-1-B's −0.00018544 paired loss was mainly from stock selection. The November 7 bundle supplied September outcomes and the original ZIP supplied June–August outcomes. W3-2 overlaps the Phase 1 period in fitting, so it has no Phase 1 forecasts or scores in this experiment. Phase 1 is an already inspected development benchmark. [Validated Phase 1 CSV](local/predictions/phase1_W3-1-B_exploratory.csv) · [Daily scores](local/scores/phase1_daily.csv) · [Paired comparison](local/scores/phase1_paired_summary.csv)

## Matched Phase 2 replay

| Arm | Original four template dates | Original ten roster dates | Extended five template dates | Extended twelve roster dates |
| --- | ---: | ---: | ---: | ---: |
| L3-B-original | +0.01580994 | −0.03740734 | +0.02145342 | −0.03578769 |
| L3-B-corrected | +0.01580994 | −0.03703697 | +0.02145342 | −0.03541732 |
| W3-1-B | −0.00414622 | −0.04770518 | −0.00075732 | −0.04957034 |
| W3-2-B | +0.01491906 | −0.00859192 | +0.02037073 | −0.00647160 |
| W3-1-A | +0.01664013 | −0.01934079 | +0.02286127 | −0.01668559 |
| W3-2-A | +0.01819660 | +0.00104599 | +0.02078704 | +0.00054952 |

The table sums official daily means. The exact-template scope covers November 18 and 23–25. The roster scope covers November 16–20 and 23–27. The extension adds November 30 (roster proxy) and December 1 (saved official template). December 2 is retained as a frozen roster forecast with zero locally available outcomes and no score. All scorable dates have the same 50 stocks for each arm. Original November prices were reproduced from the later bundle before retaining the immutable evaluation outcomes. The original inference path matched all 550 archived November binary calls and the saved December 1 and 2 files. The scores are retrospective local calculations. Competition counted-upload status is unverified. [Day coverage and data vintage](local/scores/phase2_coverage.csv) · [Frozen prediction lineage](local/predictions/manifest.json)

### Extended roster metrics

| Arm | Mean daily | Worst day | Accuracy | Predicted up | Direction sum | Stock-selection sum | Agreement with corrected L3-B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3-B-original | −0.00298231 | −0.03046227 | 45.17% | 48.83% | −0.06024681 | +0.02445912 | 99.83% |
| L3-B-corrected | −0.00295144 | −0.03046227 | 45.33% | 48.67% | −0.05841595 | +0.02299863 | 100.00% |
| W3-1-B | −0.00413086 | −0.02798635 | 46.33% | 43.67% | −0.05652016 | +0.00694982 | 95.00% |
| W3-2-B | −0.00053930 | −0.02429496 | 47.50% | 39.17% | −0.03021587 | +0.02374427 | 87.83% |
| W3-1-A | −0.00139047 | −0.02372767 | 49.00% | 40.67% | −0.03563753 | +0.01895194 | 90.33% |
| W3-2-A | +0.00004579 | −0.02159339 | 48.83% | 38.50% | −0.01578779 | +0.01633730 | 77.50% |

Actual up rate was 35.67%. Holding the original model fixed, the importer correction flipped one call and added +0.00037037 to the roster score. Holding the corrected importer fixed, the W3-1-B refit lost −0.01415302 over the extended roster (30 disagreements), and W3-2-B gained +0.02894572 (73 disagreements). For W3-2-B, +0.02820008 of the paired improvement was the market-direction component, and November 16 alone contributed +0.02219046. Both facts limit how much to infer from the improvement. The A results are secondary, with B predefined as the candidate rule. [Daily scores, rates and components](local/scores/phase2_daily.csv) · [Full summaries](local/scores/phase2_summary.csv) · [Paired daily deltas](local/scores/phase2_paired_daily.csv) · [Pair summary](local/scores/phase2_paired_summary.csv)

## Historical update robustness

In 2023, 2024 and 2025, a May update was evaluated June–December and an October update November–December. Every updated fit used original data through that year's cutoff and independently refit preprocessing and delta. Each was compared against the archived preceding-year-end L3 on exactly the same subsequent target-stock rows. The table reports paired official-score changes per row. Historically absent stock sessions remain absent in both arms. These years were already used for model development.

| Year | May A | May B | October A | October B |
| --- | ---: | ---: | ---: | ---: |
| 2023 | +0.00004750 | +0.00002991 | −0.00017989 | −0.00014428 |
| 2024 | −0.00001059 | +0.00016537 | +0.00000029 | −0.00012885 |
| 2025 | +0.00003693 | −0.00010220 | +0.00000207 | −0.00011900 |

Neither update showed a consistent advantage. The May rule B beat the frozen fit twice, with equal-year mean delta +0.00003103. The October rule B lost in all years, with mean delta −0.00013071. The shorter November–December windows and reused years make this an exploratory stability check. The historical comparison used the fixed cutoff schedule without optimizing it on November 2026. [Historical cutoffs](local/scores/historical_windows.csv) · [Historical scores](local/scores/historical_summary.csv) · [Matched deltas](local/scores/historical_paired_summary.csv)

## Coefficients and reproducibility

The largest standardized shifts for W3-1 included stock indicators `8046` (+0.000864) and `3037` (+0.000862). W3-2's largest were `3037` (+0.000911), `8046` (+0.000854) and `6415` (+0.000668). Its `relative_amount_20d` coefficient fell from +0.004132 to +0.003484 in standardized units. The table also divides numerical coefficients by each fit's own feature scale for an input-unit comparison. Changes are descriptive and combine refitting the scale and the Ridge weights. [All coefficient changes](local/frozen/coefficient_changes.csv)

Four W3 automated tests passed. Repeated fitting produced byte-identical models and preprocessing files. The one-session December 1 example reproduced all 50 W3-1-B calls in the stored replay. Both frozen models, snapshots, generated prediction CSVs and evaluation tables live under this experiment. The active model and its inference entry point were preserved. [Commands and manual inference](RUN_W3.md)
