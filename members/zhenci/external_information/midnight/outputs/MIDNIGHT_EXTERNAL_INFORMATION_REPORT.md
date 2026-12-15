# Midnight external-information feasibility

Use **00:00 Asia/Taipei on the prediction date** as the external cutoff. Manual checks run after that boundary and before the 09:00 Phase 2 deadline. The course brief permits public inputs that classmates can reasonably reproduce. This pilot does not change shared F0's availability rules. [Cutoff policy](../policy/MIDNIGHT_AVAILABILITY_POLICY.md) · [Course brief, pp. 1 and 4](../../../../../final_project.pdf)

| Branch | Decision | Evidence |
| --- | --- | --- |
| M1-Lag | Conditional | All 1,459 historical target dates map to a structurally valid prior TX night row. Historical availability of the exact versions is unverified. One weekend-boundary sample was captured before midnight and matched the public dated report and OpenAPI. |
| N1-MOPS | Conditional on a verified complete history | The official history form returned both TWSE and TPEx disclosures, with sampled records in every year from 2020 through 2026. The pilot has not established historical completeness, first-public timestamp and version semantics, or an after-midnight route that proves complete windows through 00:00. |
| M1 target-date overnight | Suspended | The overnight row attributed to the target date is outside this branch's fixed preceding-trade-date rule. |
| FinMind N1, sentiment N2 and NM1 | Deferred | The previous feasibility constraints remain. MOPS frequency is a separate source and experiment. |

The six original 2020–2025 ZIPs, 59 exact annual/daily comparisons, 13 original tests and two M1 diagnostic captures were verified from the previous pilot. A read-only Windows Task Scheduler check found zero `Zhenci-M1-TX-*` tasks. The revised collector runs once per invocation. [Original report](../../m1/pilot/outputs/M1_PILOT_REPORT.md)

The fixed modeling reference remains archived L2. The artifact records pure L2 penalty (`l1_ratio=0.0` in the installed scikit-learn 1.9.1), C=1, lbfgs, max_iter=1000, tol=1e−4, intercept, no class weighting and seed 42. Training weights are absolute adjusted intraday returns divided by their training-fold mean. A uses score > 0.5. B uses 0.525 after a negative eligible prior TAIEX return, 0.475 after a nonnegative one, and 0.5 when missing. The weighted score is tied to the weighted loss. L2-B's archived equal-year historical score is +0.00054920 and its reported Phase 1 result is +0.000659. [L2 artifact](../../../logistic_regression/l2/phase1/artifact/manifest.json) · [L2 report](../../../logistic_regression/l2/outputs/L2_report.md)

## Before advancing

- Ask TAIFEX to confirm that the lag-selected public overnight fields and versions could be obtained before the next target midnight during 2020–2025, how later corrections are marked, and what reproduction terms apply to the annual, dated and OpenAPI routes. The precise source questions are drafted for review. [M1-Lag audit](../m1_lag/outputs/M1_LAG_AVAILABILITY_AUDIT.md) · [Manual smoke test](../m1_lag/outputs/M1_LAG_MANUAL_SMOKE_TEST.md)
- Ask MOPS for a reproducible complete historical query or export, versioning rules and the terms for this research. Verify instant and revision semantics before interpreting a zero-event result. [MOPS source assessment](../n1_mops/outputs/MOPS_SOURCE_FEASIBILITY.md)
- If a gate clears, predeclare the comparison on identical stock-date keys against matched L2-A/B, with identical folds, cutoff, training-fitted preprocessing and official scoring. A shorter usable history needs a matching F0-only control before score review. Reserve the approved frozen L2-B fallback for any future external-feature deployment; the team currently uses its separately recorded model. [Current Phase 2 note](../../../ridge_regression/l3/PHASE2_MODEL.md)

No models were fitted and no competition files were generated during this pilot. [Reproduction commands](../README.md)
