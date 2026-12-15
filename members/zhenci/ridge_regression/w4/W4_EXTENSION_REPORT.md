# W4 extension — Six-month and three-month recency

**Keep L3-B active and W4-1-B as the predefined primary shadow candidate.** Both shorter half-lives improved on uniform W3-2-B in the historical mean, but both trailed the one-year W4-2-B. Three months led the 12-date Phase 2 roster replay. Its gain over uniform W3-2 disappeared after excluding November 19. Neither shorter fit beat uniform W3-2 or corrected L3-B on the five saved-template dates. The evidence supports tracking these fixed variants together and gives no reason to switch deployment.

## Identical fit and comparison inputs

The extension changed the half-life to 0.5 years for W4-3 and 0.25 for W4-4. It used W4's unchanged 365.25-day convention, positive mean-one row weights, Ridge alpha 1.0, the October 31 training cutoff, and 165,646 rows across the original 100 stocks. The last training session was October 30. The corrected importer, 21 F0 fields, adjusted decimal return target, and unweighted preprocessing remained fixed. Both preprocessing artifacts are byte-identical to W3-2, and the A/B rules reuse a single fit per half-life. The unweighted B delta remained 0.0007207877662251433. Uniform-weight parity reproduced all 650 archived W3-2 forecast values and calls. Phase 1 overlaps training and has no score or export in this extension. [Final artifact manifests](local/extension/frozen/manifest.json) · [Uniform parity](local/extension/frozen/uniform_parity.json)

## Historical October policy, B rule

The archive-defined November–December windows contain 2,150, 2,150 and 2,098 keys in 2023, 2024 and 2025. W4-3 and W4-4 fit only through October 31 of each year and used their corresponding training-only preprocessing and threshold. The archived prior-year and October controls and both original W4 predictions reproduced their saved scores on those same keys.

| Arm | 2023 | 2024 | 2025 | Equal-year mean | Worst year |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous year-end L3-B | +0.00050346 | +0.00019151 | +0.00024667 | +0.00031388 | +0.00019151 |
| Uniform October W3-2-B | +0.00035918 | +0.00006266 | +0.00012766 | +0.00018317 | +0.00006266 |
| W4-1-B, two years | +0.00032929 | +0.00020343 | +0.00031726 | +0.00028333 | +0.00020343 |
| W4-2-B, one year | +0.00045050 | +0.00009665 | +0.00084034 | +0.00046250 | +0.00009665 |
| W4-3-B, six months | +0.00016028 | +0.00038725 | +0.00059181 | +0.00037978 | +0.00016028 |
| W4-4-B, three months | +0.00041189 | +0.00020755 | +0.00056550 | +0.00039498 | +0.00020755 |

### Paired equal-year score difference and 95% interval

| Reference | W4-3-B | W4-4-B |
| --- | ---: | ---: |
| Previous year-end | +0.00006590 [−0.00049226, +0.00081927] | +0.00008111 [−0.00053642, +0.00082169] |
| Uniform October | +0.00019661 [−0.00023158, +0.00063068] | +0.00021182 [−0.00033631, +0.00070434] |
| W4-1-B | +0.00009645 [−0.00022852, +0.00039381] | +0.00011165 [−0.00037156, +0.00050579] |
| W4-2-B | −0.00008272 [−0.00034180, +0.00007994] | −0.00006751 [−0.00051799, +0.00022158] |

The intervals use 10,000 paired five-session moving-block resamples within year, seed 42, and equal-year aggregation. Removing the most favorable individual historical date against uniform October leaves mean gains of **+0.00011633** and **+0.00013050**. Removing the most favorable date against W4-2 leaves declines of −0.00011914 and −0.00012291. The historical mean peaked at one year among the tested B rules, while three months had the best worst year. These short, reused windows leave substantial uncertainty. The A-rule equal-year means were +0.00045307 and +0.00040887 for W4-3 and W4-4, compared with +0.00056501 for W4-2-A. [Historical metrics](local/extension/historical/historical_summary.csv) · [Per-year and pooled intervals](local/extension/historical/paired_intervals.csv) · [Historical day exclusion](local/extension/historical/leave_one_date_out.csv)

## Phase 2 retrospective replay

All arms used the same W4 scopes and saved date-specific F0. The five template dates contained 250 keys and the twelve roster dates 600. December 2 had 50 forecast keys and no locally available adjusted outcomes. The archive scores were reproduced and no dates were added. Results are local replay scores. Counted competition results remain unverified.

| B rule | Five templates, sum | Mean per template day | Twelve roster dates, sum | Mean per roster day | Worst roster day |
| --- | ---: | ---: | ---: | ---: | ---: |
| L3-B-original | +0.02145342 | +0.00429068 | −0.03578769 | −0.00298231 | −0.03046227 |
| L3-B-corrected | +0.02145342 | +0.00429068 | −0.03541732 | −0.00295144 | −0.03046227 |
| W3-2-B | +0.02037073 | +0.00407415 | −0.00647160 | −0.00053930 | −0.02429496 |
| W4-1-B | +0.00577929 | +0.00115586 | +0.01191025 | +0.00099252 | −0.01610668 |
| W4-2-B | +0.00482068 | +0.00096414 | +0.02887531 | +0.00240628 | −0.01420249 |
| W4-3-B | +0.00898291 | +0.00179658 | +0.02760534 | +0.00230045 | −0.01567481 |
| W4-4-B | +0.01254139 | +0.00250828 | +0.03665321 | +0.00305443 | −0.01712850 |

### Daily influence and score decomposition

| Roster comparison | Full cumulative difference | Largest favorable date | Difference without that date |
| --- | ---: | --- | ---: |
| W4-3-B vs uniform W3-2-B | +0.03407694 | Nov 19, +0.03028065 | +0.00379629 |
| W4-4-B vs uniform W3-2-B | +0.04312480 | Nov 19, +0.04320055 | −0.00007574 |
| W4-3-B vs W4-2-B | −0.00126997 | Nov 23, +0.01396884 | −0.01523880 |
| W4-4-B vs W4-2-B | +0.00777790 | Nov 25, +0.02622810 | −0.01845020 |

The 12-day paired three-date block intervals for mean daily improvements over uniform were [−0.00135956, +0.01129046] for six months and [−0.00453487, +0.01478893] for three months. The intervals versus W4-1-B and W4-2-B also cross zero. The five-template scope is too short for the roster interval procedure. The daily tables report every date and contrast, including the original controls.

Roster actual up rate was 35.67%. W3-2-B predicted 39.17% up, W4-2-B 29.17%, W4-3-B 29.67%, and W4-4-B 24.67%. The three-month score came from **+0.04385059 market direction and −0.00719738 stock selection**. The six-month split was +0.00980119 and +0.01780416. W4-4-B similarly had negative stock selection on the saved-template dates (−0.01239613), even with a positive directional component. Its roster result came with fewer up calls and greater reliance on getting the broad market direction right. This is an attribution of observed score, with no causal claim about the weighting or individual coefficients.

Under the secondary A rule, six and three months scored −0.00583746 and +0.01543854 on templates and +0.03537068 and +0.04435537 on the roster. The choice of B stays fixed. [Daily scores and contribution breakdown](local/extension/scores/phase2_primary_daily.csv) · [All primary metrics](local/extension/scores/phase2_primary_summary.csv) · [Secondary A](local/extension/scores/phase2_secondary_A_summary.csv) · [Paired intervals](local/extension/scores/phase2_descriptive_intervals.csv) · [Every day exclusion](local/extension/scores/leave_one_date_out.csv)

## Weight concentration and coefficient stability

| Cutoff fit | Row ESS | Date ESS | Weight in 2026 | 2026 Q3 | 2026 Q4 through Oct 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 165,646 | 1,657.0 | 11.95% | 3.80% | 1.15% |
| W4-1 | 115,958 | 1,159.9 | 27.21% | 9.24% | 2.96% |
| W4-2 | 68,717 | 687.3 | 43.65% | 15.73% | 5.33% |
| W4-3 | 34,987 | 349.9 | 67.86% | 27.07% | 10.28% |
| W4-4 | 17,586 | 175.9 | 89.72% | 41.07% | 19.47% |

ESS measures concentration. All 165,646 rows remain in the objective at each half-life. The six-month fit's final standardized Nasdaq, S&P 500 and VIX coefficients were approximately −0.002530, +0.003184 and −0.000832. At three months they were −0.002023, +0.001327 and −0.002823, and the intercept moved from −0.000935 to −0.001147. Across the three historical fits, six months had a negative Nasdaq and positive S&P coefficient in all three years. At three months the S&P coefficient switched sign in one year and its between-year standard deviation rose from 0.001477 to 0.002231. Nasdaq and TAIEX coefficient dispersion also increased. These are descriptive comparisons across separately scaled historical folds. [Yearly weight totals and shares](local/extension/frozen/all_yearly_weights.csv) · [Quarterly weight totals and shares](local/extension/frozen/all_quarterly_weights.csv) · [Effective sample sizes](local/extension/frozen/all_effective_sample_size.csv) · [Final coefficients](local/extension/frozen/coefficients.csv) · [Historical coefficient stability](local/extension/historical/coefficient_stability.csv)

## Reproducibility and prospective use

Both new model and preprocessor files and their repeat replay predictions match byte for byte. All 11 tests passed, including checks for matched keys, weight mass, cutoffs and artifact hashes. The smoke test used an archived December 1 template, matched all 50 calls for each of seven arms, and is tagged retrospective. No future official templates and eligible snapshots were supplied for prospective generation. The manual workflow now records L3-B-original, L3-B-corrected, W3-2-B and all four W4 B arms together, with dates, completion times, input hashes and artifact identities. Each future record still needs that day's official template and completed prior-session bundle before the deadline.

Exact organizer indicator definitions and historical publication/revision timing remain partly unverified. The W4-1-B primary convention, original experiment artifacts and active deployment remain in place. [Run and shadow commands](README.md) · [Extended Phase 2 forecasts](local/extension/predictions/phase2_predictions.csv)
