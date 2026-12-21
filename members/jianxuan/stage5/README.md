# Stage 5: follow-ups from the course slides (started 2026-11-16)

The slides (`Financial_Prediction_with_SDAI_Motivation.pdf`, not in the repository) recommend walk-forward evaluation and rolling updates under concept drift, and define two fields the team had marked as undocumented:
- `TX_OI`: foreign and mainland investors' TAIEX-futures long minus short open interest, in contracts.
- `MACD`: the MACD line minus the signal line.

## 5-A. How much does a year-old model lose? (measurement; no model changed)

[`s5_a_staleness.py`](s5_a_staleness.py) → `results/jianxuan_stage5_a_v1/` (about 15 min).

- **Question:** the frozen models are trained through 2025-12-31 and used in Nov–Dec 2026. Is refitting on later data worth proposing to the team?
- **Design:** same validation rows and scorer as the locked folds, three training windows per validation year Y, both configurations, 5 seeds.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| regressor, fresh (2020..Y−1) | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | recorded CV |
| regressor, same size but recent (2021..Y−1) | +0.000372 | +0.000985 | +0.000793 | +0.000717 | 0.000256 | 0.500 | measurement |
| regressor, one year stale (2020..Y−2) | +0.000290 | +0.000996 | +0.000882 | +0.000723 | 0.000309 | 0.500 | measurement |
| α, fresh (2020..Y−1) | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | recorded CV |
| α, same size but recent (2021..Y−1) | +0.000400 | +0.001362 | +0.000769 | +0.000844 | 0.000396 | 0.500 | measurement |
| α, one year stale (2020..Y−2) | +0.000343 | +0.001307 | +0.000803 | +0.000818 | 0.000393 | 0.500 | measurement |

For Y = 2023 the stale window is 2020–2021 and the same-size window is 2021–2022.

**Paired differences (mean of the three year means; wins out of 15):**

| Difference | Meaning | regressor | α |
|---|---|---:|---:|
| fresh − stale | Total cost of a model one year older | +0.000062 (11/15) | −0.000006 (6/15) |
| same size − stale | Recency alone, equal data | −0.000006 (7/15) | +0.000026 (9/15) |
| fresh − same size | One more (old) year of data | +0.000068 (11/15) | −0.000032 (5/15) |

**Score of the fresh models by quarter of the validation year (×1e−6, mean of 3 years):**

| | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| regressor | 970 | 1092 | 512 | 603 |
| α | 958 | 1082 | 622 | 608 |

**Reading:**
- A model that is one year older loses nothing for α and about 0.00006 for the regressor.
- The regressor's loss comes from having less data, not from age: with equal data, recent and stale windows score the same (−0.000006), and most of the loss is in 2023, where the stale model had only two years.
- The second half of each validation year scores lower than the first half. This is not model ageing: a model 12–24 months old scores as well as one 0–12 months old. It is more likely seasonal or market-related (three years cannot tell).
- **Conclusion:** there is no evidence that the frozen models decay with age. Refitting through 2026-08-31 would add eight months of data, with an expected gain of at most a few 1e−5 for the regressor and none for α. It is not worth the risk of changing the model during the competition.
- **Expectation for Phase 2:** the competition is in a fourth quarter, where these models averaged about 0.0006 per prediction, below their full-year mean.

## 5-D. WHAT-IF: institutional fields at lag t−1 (not protocol-compliant; nothing deployed)

[`s5_d_institutional_t1.py`](s5_d_institutional_t1.py) → `results/jianxuan_stage5_d_v1/` (about 13 min).

**The team protocol locks institutional values at t−2. This run is evidence for a team decision only.**

- **Hypothesis (Stage 0, Stage 3-1):** foreign net buying relates to the next intraday return stably at lag t−1 (rank IC −0.030 in 2020–22, −0.021 in 2023–25) but not at t−2 (−0.027, +0.005).
- **Change:** `foreign_ownership`, `foreign_net_buy_ratio`, `trust_net_buy_ratio` use session t−1 (denominator volume[t−1]); α's `rank_foreign_net_buy_ratio` is recomputed. Nothing else changes. The script first checks that lag 2 reproduces the shared F0 exactly.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| `regressor__top_half` (t−2) | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half`, institutional t−1 | +0.000449 | +0.000992 | +0.000894 | +0.000779 | 0.000236 | 0.500 | Drop by the rule |
| `alpha__top_half` (t−2) | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half`, institutional t−1 | +0.000474 | +0.001341 | +0.000797 | +0.000871 | 0.000358 | 0.500 | **Keep by the rule; not deployable** |

- **Paired vs t−2:** regressor −0.000007, 6/15 wins; α **+0.000059, 11/15 wins**, worst year −0.000018.

**Reading:**
- α with t−1 is the only change in Stages 1–5 that passes all three conditions. Most of the gain is in 2023 (+0.000154).
- The regressor does not benefit. A plausible reason: α also has the same-date cross-stock rank of foreign buying, which is where a fresher value matters; the regressor has only the raw ratio.
- Caution on chance: this is one pass among about fifteen experiments on the same three years, and it passes for one of two configurations. A gain of 0.00006 is small next to the year-to-year spread (0.0004).
- **It cannot be used as is.** Two things are required first: (1) a team decision to change the locked t−2 rule; (2) evidence that session t−1's institutional figures are published, and present in the course data service, before 09:00 on t. Neither is established here.
