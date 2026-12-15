# W3 training extension

Prepared two isolated datasets using the original F0 implementation and organizer-supplied values. They support controlled exploratory training. The original 2026 evaluation assignments remain in force, and the evidence does not establish point-in-time equivalence or justify switching the active L3-B deployment.

## Closure-row correction

The original competition files contain **zero** full-row placeholders across 161,746 stock-date rows. The organizer's later bundle contains 500 stock rows with all values `−1` on five market closures, September 25 and 28 and October 9, 23 and 26. The existing update loader drops `y` and retains those stock rows. Shared F0 calculates per-stock lags and rolling windows from the ordered rows, so a closure row counted like a completed trading session. The code uses neither calendar-day shifts nor an independent exchange calendar.

The isolated importer removes the confirmed all-field stock placeholders before calling the original F0 builder. It preserves genuine global observations independently on those dates, since overseas markets can trade while Taiwan is closed. It rejects an unexpected all-field placeholder, invalid real-day OHLC, or a partially populated confirmed closure. It never inserts a candle, including for 3665's June 10 suspension. F0 continues to use the latest available per-stock sessions and the existing strict prior-date and five-calendar-day stale limit for global fields. The auditor uses common stock-date keys and hides target-day completed observations when constructing Phase 2 features. [Importer](w3_import.py) · [Coverage and closure evidence](F0_DATA_COMPATIBILITY_REPORT.md)

| Comparison using frozen L3-B | Matched keys | Rows with changed F0 | Binary predictions changed |
| --- | ---: | ---: | ---: |
| Original 2025–August 2026 target-stock history | 20,090 | 0 | 0 |
| Genuine September–October organizer sessions, same 50 target stocks | 1,950 | 1,050 | 124 |
| Four prior Phase 2 template dates | 200 | 100 | 0 |
| Ten prior Phase 2 roster dates | 500 | 300 | 1 |
| Five saved L3-B files, November 23–25 and December 1–2 | 250 | 50 | 0 |

All 15 stock-derived F0 numerical features changed at least once in September–October. The affected families included prior intraday and close-to-close returns, momentum, range, 20-session trading activity, institutional values and denominators, and lagged technicals. An old-path predicted return differed from the corrected return by as much as 839.93 when a sentinel had been used in price ratios. Neither the four global features nor the two categorical features changed. In November only `relative_volume_20d`, `relative_amount_20d` and `trade_size_ratio_20d` changed. They were affected through November 23 and matched the corrected inputs starting November 24. This explains why the defect could affect the deployed entry point earlier in November while the five saved files had identical final calls.

The only November replay flip was stock 2912 on November 16, from up to down. Local cumulative score across the ten roster dates moved from −0.03740734 to −0.03703697. The four-template result stayed at +0.01580994. The additional November 30 roster date can now be scored from the December 2 bundle, and its calls and score agreed between arms. December 2 had frozen calls and no completed local outcomes. All 550 original-path November calls reproduced the archived replay. The five original-path saved-file checks also matched every existing CSV call. These are replay outcomes. Counted-upload status was outside the audit. [Per-date comparisons](local/w3_audit/daily_comparison.csv) · [Feature-by-feature comparison](local/w3_audit/feature_comparison.csv) · [Stock-level November calls](local/w3_audit/phase2_november_predictions.csv)

## Organizer compatibility

The November 29 and December 2 bundles matched exactly on every September–October raw market field, including indicators and institutions, and every global field on the 44 shared raw dates. They match the original file schema. All 3,900 eligible September–October labels also agreed with the sign of their adjusted intraday returns. The original ZIP ends August 31, and the earliest date in each daily bundle is September 1. There are no dates on which the original and daily bundles can be compared directly. An identical column name establishes schema compatibility. Stable values across update vintages provide a separate check on their consistency.

| Field group | Evidence for reusing the organizer fields | Remaining information to obtain |
| --- | --- | --- |
| Adjusted open and close | For 2330, 2454, 6488 and 3293, the ratio of supplied to independently observed open and close stayed constant per stock on August 31 and September 1, within floating-point tolerance. The prior audit also matched 792 sampled 2026 intraday returns. | Vendor and adjustment basis, factor history, corporate-action treatment, and historical revision policy across the complete universe. |
| Technical indicators | All 3,900 September–October SMA values match a 30-session mean carried across the splice. Five-session Bollinger fingerprints matched 97%. Wilder-14 RSI, Wilder-14 ATR and a 12/26/9 MACD histogram matched 95.7%, 95.1% and 94.8%, respectively. These checks support retaining the organizer fields and reveal remaining residuals. | Exact library and version, initialization, handling of missing or suspended sessions, adjustment mode, and all indicator parameters. The fingerprints did not replace any supplied values. |
| Trading activity and institutions | Raw names, units implied by the schema, and values match across organizer updates. The prior 2025 probe matched the sampled raw ownership and both net flows, with volume discrepancies in the independent feed. W3 keeps the organizer's share denominators. | Exchange session and block-trade conventions, units confirmed by the exporter, and each field's final publication schedule. |
| Global levels and availability | Four F0 series retain their supplied names and values across the two full update vintages. W3 preserves global rows on Taiwan closure dates and retains shared lagging. | Vendor per series, which session close maps to each CSV date, time zones, holidays and forward fills, release timestamps and correction policy. Earlier exports differ in global date coverage. |

Ask the organizer for an overlapping same-recipe export, ideally at least one 2025 window across both exchanges and a corporate action, plus sufficient raw warm-up for indicator comparisons. It should include the raw field dictionary and dates as seen at the forecast cutoff, or the pipeline version and snapshot/revision metadata. That would resolve source-vintage equivalence in a way field-name and splice tests cannot. [Boundary price factors](local/w3_audit/adjustment_seam.csv) · [Diagnostic indicator tests](local/w3_audit/indicator_fingerprints.csv)

## Prepared datasets

| Inclusive cutoff | Last completed session | Stocks | Trading dates | Rows | Files |
| --- | --- | ---: | ---: | ---: | --- |
| May 31, 2026 | May 29 | 100 | 1,554 | **155,347** | [F0](local/w3_training/may/f0.csv) · [Targets](local/w3_training/may/targets.csv) · [Manifest](local/w3_training/may/manifest.json) |
| October 31, 2026 | October 30 | 100 | 1,657 | **165,646** | [F0](local/w3_training/october/f0.csv) · [Targets](local/w3_training/october/targets.csv) · [Manifest](local/w3_training/october/manifest.json) |

Each dataset has date plus the same 21 logical F0 fields, and a separate key-aligned target table with decimal `realized_return` and binary `y`. Both were built from source rows at or before their own cutoff. The October dataset's prefix through May is exactly identical to the May dataset, including targets and missing values. No preprocessor was fitted, no model was trained, and no submission was written or uploaded. Keep the original January–May holdout and Phase 1 evaluation role intact for prior experiments. A new W3 fit that trains on those dates requires a separately agreed evaluation period and an explicit decision before deployment.

## Reproduce

From `final_project`, using the local historical and replay archives and the earlier public probe cache. Each output path must be new. The audit writes matched feature/prediction matrices. `prepare` verifies its input hashes and writes only the two datasets. Four importer and temporal-boundary tests passed.

```powershell
$w3 = '.\members\zhenci\ridge_regression\data_compatibility'
$py = '.\.venv\Scripts\python.exe'
& $py "$w3\w3.py" audit --output "$w3\local\w3_audit_repeat"
& $py "$w3\w3.py" prepare --audit "$w3\local\w3_audit_repeat" --output "$w3\local\w3_training_repeat"
& $py -m unittest discover -s $w3 -v
```
