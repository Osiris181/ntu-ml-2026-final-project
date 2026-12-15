# External data feasibility

**Decision as of November 29, 2026. Proceed with a small TAIFEX timing and coverage pilot. Defer model fitting and competition use.** M1 has a practical public acquisition route. N1 and N2 lack a reproducible news history at the proposed cutoff, so NM1 is blocked as well.

| Experiment | Technical feasibility | Competition readiness |
| --- | --- | --- |
| M1, overnight TX futures | Conditional. Public files returned separate overnight TX rows back to 2020, and the current OpenAPI includes the required fields. | Confirm complete date coverage, exact historical and live field equivalence, the applicable archive terms, and pre-08:30 availability. |
| N1, news frequencies | Full FinMind backfill is impractical at the documented free quota. Sparse responses and undocumented timestamp semantics prevent a reliable count history. | Hold. Official MOPS disclosures are the better source to audit next as a separate announcement-frequency experiment. |
| N2, sentiment | Local CPU or GPU inference is plausible. A Chinese financial checkpoint is available, with open questions about its historical cutoff and Traditional Chinese performance. | Hold. Both the news source and checkpoint require validation. |
| NM1, combined | Depends on N2 and M1. | Hold until both blocks qualify. |

The [course brief, pp. 1 and 4](../../../../final_project.pdf) permits public, reasonably reproducible features and sets the Phase 2 close at 09:00 Taipei time. The proposed 08:30 cutoff applies to this external feature track, subject to source verification. Data access, availability at decision time, and permission to share reproducibility inputs are separate checks.

## Matched comparison

The [L2 artifact summary](../../logistic_regression/l2/outputs/summary.json) confirms return-weighted Logistic Regression with pure L2 regularization, C=1.0, lbfgs, and seed 42. The loss weights are absolute adjusted intraday returns divided by their training-fold mean. L2-B's archived equal-year score is **+0.00054920**. Its reported Phase 1 result **+0.000659** is consistent with the existing local replay. L3-B's archived historical mean is **+0.00056419**. The proposal reports a Phase 1 score of **−0.000029** for L3-B. This audit did not verify that figure against a server receipt. [Archived L2 scores](../../logistic_regression/l2/outputs/equal_year_scores.csv) · [L3 report and earlier Phase 1 audit](../../ridge_regression/l3/outputs/L3_report.md)

The supplied original panel has **100 training IDs, 50 target IDs**, and **1,459 distinct trading dates** across 2020–2025. For any later approved experiment, compare A with L2-A and B with L2-B on the same stock-date keys and folds. Preserve L2, F0, and the official score. An abbreviated source history would require its own matched F0-only control under the proposal. The temporary Phase 2 deployment choice is recorded separately. [Stock universe](../../../../data/info.json) · [Current Phase 2 model note](../../ridge_regression/l3/PHASE2_MODEL.md)

## What would reopen the gate

1. **M1.** Establish that the exact public OHLCV fields reach a user before 08:30. Capture short timestamped prospective samples across a normal session, a weekend boundary, and a rollover where possible. Align archive and live fields and audit the 1,459 historical target session dates and exchange exceptions. Seek documented historical publication or version evidence before treating a retrospective result as point-in-time.
2. **N1.** Verify a free, repeatable source of complete company-event windows across both exchanges, with first-public times and revision handling. Assess MOPS on its own terms using a matched control.
3. **N2 and NM1.** Clear the news gate first. Audit the checkpoint's chronology, licensing, Chinese language suitability, and actual local inference before using its scores.

Stage 0 used documentation, bounded public requests, and repository checks. Experiment training and new competition submissions require the later review described in the proposal.

[News audit](NEWS_SOURCE_AUDIT.md) · [TAIFEX audit](TAIFEX_SOURCE_AUDIT.md) · [Sentiment audit](SENTIMENT_MODEL_AUDIT.md) · [Availability policy](DATA_AVAILABILITY_POLICY.md)
