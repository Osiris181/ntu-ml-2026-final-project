# N3 market news and N4 numerical regime results

**Keep L3-B in Phase 2.** Full-text news remains untested because the N3 source gate failed. The fixed N4 numerical regime block scored below L3-B in every historical year, in local Phase 1, and on the four saved-template November dates. It improved the broader ten-session roster diagnostic. Two large date-level gains accounted for more than the net ten-session gain, and the reused windows provide exploratory evidence. The original deployment and all existing artifacts were preserved.

## N3 data feasibility

The 29 bounded probes retrieved historical metadata and recent descriptions or leads. They established no comparable versioned full-history article corpus or complete daily monitored windows. N3a counts, N3b headlines, N3c body/excerpt sentiment, and optional GKG tone were all deferred. This leaves the question of whether detailed daily news helps unresolved. No checkpoint inference or news model fit was performed. [Source results and exact reasons](N3_SOURCE_AND_COVERAGE.md) · [Source manifest](source_probe.json)

## N4 design and historical performance

The four inputs were TAIEX 5- and 20-session cumulative returns, 20-session population return volatility, and 20-session drawdown. Source levels stayed on expected Taiwan sessions and strictly before the prediction date. Each feature required a complete window and a valid anchor within five calendar days. The existing 21 F0 features and L3 thresholds were carried over. VIX level already appears in F0 as `vix_normalized`. The supplied wide CSV does not identify a continuous native VIX session series, so the 5-observation VIX change was omitted before model scoring. [Frozen definitions](../n4_config.json)

L3-A and L3-B reproduced their frozen scores and all original calls on 36,189 held-out stock-date keys. N4 fitted one Ridge model per fold, with original L3 parameters and uniform weights, and applied both A and B rules to that model's scores. Preprocessors fit only on each 100-stock training period. Validation used the same ordered 50-stock keys. The shared F0 scaler and one-hot encoder reproduced the archived training state. The four extras used training-only median imputation and population-standard-deviation scaling. Every fold and the frozen final model had 25 logical fields and 128 encoded columns. The final fit used 145,847 eligible rows through December 31, 2025, with a frozen B delta of 0.0006849778819740211. No 2026 values entered a fit, preprocessing estimate or threshold.

| Arm | 2023 | 2024 | 2025 | Equal-year | Worst four-month |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2-B | +0.00010668 | +0.00093735 | +0.00060358 | +0.00054920 | −0.00011757 |
| L3-A | +0.00004784 | +0.00080576 | +0.00078321 | +0.00054560 | −0.00025995 |
| L3-B | +0.00016773 | +0.00096069 | +0.00056415 | +0.00056419 | +0.00001377 |
| N4-A | −0.00000545 | +0.00069007 | +0.00069279 | +0.00045914 | −0.00012207 |
| N4-B | +0.00006734 | +0.00081759 | +0.00054558 | +0.00047684 | −0.00009417 |

N4-B's difference versus L3-B was −0.00008736, with a paired 95% interval from −0.00020144 to +0.00002852. Its market-direction component fell by 0.00005015 and stock-selection by 0.00003721. N4-A's matched difference was −0.00008646 with interval [−0.00020535, +0.00003333]. Intervals use 3,000 paired five-session circular blocks within each year, with equal-year aggregation and seed 42. The negative point estimates persisted in each year under both matched rules, and the intervals leave the true magnitude uncertain. N4-B's mean accuracy was 49.48%, predicted-up rate 62.22%, and signed-margin AUC 0.50952. For L3-B these were 50.04%, 58.90% and 0.51147. Raw pre-threshold expected-return AUCs were 0.51004 and 0.51247, respectively. [Yearly metrics](../local/training/yearly.csv) · [Paired intervals](../local/training/paired_ci.csv) · [Daily](../local/training/daily.csv) · [Monthly](../local/training/monthly.csv) · [Four-month blocks](../local/training/four_month.csv)

The original global CSV lacked positive TAIEX levels on 104 of 1,459 independently matched Taiwan stock/TX regular dates from 2020–2025. Validation missingness was 37.7–46.3% for five-session momentum, 85.2–91.7% for 20-session returns and volatility, and 83.1–90.9% for drawdown. All features remained estimable from the training folds. Missing windows were left as missing until train-fitted imputation, with no stock-date exclusions. Phase 1 observed the 20-return inputs on 9 of 84 dates. During the ten-date roster replay all four values were observed on November 25–27, with partial windows on the other dates. These gaps limit what the experiment says about a complete index history. On the local CPU fit times were 0.51–0.72 seconds per validation fold and 0.97 seconds for the final fit, measured after inputs were loaded. [Missingness](../local/training/missingness.csv) · [Historical coverage and source dates](../local/training/historical_regime.csv) · [Coefficients](../local/training/coefficients.csv) · [Runtime](../local/training/runtime.csv) · [Frozen manifests](../local/training/manifest.json)

## Local Phase 1 and Phase 2

| Arm | Phase 1 score, 4,200 keys | Four saved-template dates, sum | Ten roster dates, sum |
| --- | ---: | ---: | ---: |
| L2-B | +0.00065930 | +0.00480378 | −0.07412825 |
| L3-B | −0.00002880 | +0.01580994 | −0.03740734 |
| N4-B | −0.00010782 | −0.00372717 | +0.00025666 |

N4-B's local Phase 1 score was 0.00007903 below L3-B. Its binary file matched all official template headers, IDs, column order and 4,200 keys. In the ten-day diagnostic N4-B gained +0.03766400 over L3-B, including +0.02085143 on November 16 and +0.03249362 on November 26. Its score declined by −0.02309981 on November 23, which dominated the four-date comparison. It predicted up for 51.0% of stocks in the ten-day scope versus L3-B's 46.4%, and for 34.0% in the four-date scope versus 42.5%. N4-B had four positive roster sessions, the same as L3-B. The ten-day difference came from +0.04400044 in market-direction contribution and −0.00633644 in stock selection. The November scope is matched to EN1's immutable outcomes. November 30 still lacks local realized adjusted prices and was excluded from scoring. [D0 diagnosis and counted-upload status](D0_NOVEMBER_DIAGNOSTIC.md) · [Phase 1 scores](../local/scores/phase1_scores.csv) · [Validated exploratory Phase 1 CSV](../local/phase1/N4-B_exploratory.csv) · [Phase 2 summary](../local/scores/phase2_summary.csv) · [Paired daily deltas](../local/scores/phase2_paired_daily.csv) · [Coverage](../local/scores/phase2_coverage.csv) · [Four-date plot](../local/scores/official_template_keys.png) · [Ten-date plot](../local/scores/roster_diagnostic.png)

The historical screen for prospective shadow evaluation required a positive equal-year improvement, wins in two years and a worst four-month result at least as high as L3-B. N4-B missed all three. The current index block does not warrant a switch or a new shadow ledger. The November replay is retrospective, and upstream global observation and revision timestamps remain unverified.

Eight automated tests passed. Rerunning the frozen November prediction script yielded the same predictions SHA-256 `2ba353884a4b8157561bcf28d9e9b8c3a75bb7b72533a6f95ae10b4691ab7c52`. A manual replay with the saved November 23 template produced 50 valid N4-B and 50 L3-B calls. All 50 N4-B calls matched the archived roster replay for that date. [Reproduction commands](../README.md)
