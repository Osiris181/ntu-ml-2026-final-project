# Core method specifications (2026-12-05)

All scores use the official metric, `mean((2ŷ−1)·(c−o)/o)`, over 50 target stocks per day.

- **CV:** three expanding annual folds (2023, 2024, 2025) with a 5-day embargo (the last 5 trading days are purged from the end of each training window). Scores are averaged per year, then the three years are weighted equally.
- **5 seeds (42, 64, 128, 256, 512):** deploy-first evaluation, i.e. average the continuous scores across seeds first, then threshold to 0/1.
- **Phase 2 window replay:** 15 trading days, 11/16–12/04, rolling daily retraining on data up to t−1.
- **No method has read the 2026/1–5 holdout.**

> **Protocol deviation:** all methods below build on retail α RF, which uses institutional data at t−1 (the protocol requires t−2), so **none of these are results under the E1/E2 protocol**. See [`findings_for_team.md`](findings_for_team.md) §2.

## 1. Baseline: retail α RF (natural)

| Item | Specification |
|---|---|
| Training data | All stock-days of 100 stocks from 2020 up to t−1 |
| Target | α = stock (close−open)/open minus the same-day mean over 100 stocks (cross-sectional de-meaning), clipped to ±0.04 |
| Features (about 41) | F0 without `vix_normalized`, `nasdaq_return`, `sp500_return`, `taiex_return`, `day_of_week`; plus 12 candlestick and price-volume patterns (body ratio, shadows, VSA, distance to the 20-day high/low, excess return, etc.), 3 same-day cross-sectional ranks (intraday return, relative volume, foreign net buying at t−1), 6 margin-trading and 4 day-trading features (FinMind); institutional fields at t−1 |
| Model | `RandomForestRegressor(n_estimators=300, min_samples_leaf=100, max_features="sqrt", max_depth=None)`, averaged over 5 seeds |
| Decision rule | Predict 1 if the mean α > 0 |
| CV | **0.000968** |
| 15-day window total | **+0.0769** (positive on 12/15 days) |
| Code | `stage9/common9.py` (`BASE`), `final/model.py`, `stage8/daily_retail.py`, `shadow/daily/gate_shrink_daily.py --rule natural` |

## 2. Recommended: gate_shrink (retail α RF with a bear-market gate)

**Same model and same scores** as the baseline, plus one decision rule fixed in advance:

```text
bear = TAIEX close < EMA21  AND  ((EMA21 slope < 0 AND rejection candle) OR mean of (close/open−1) over the last 5 days < 0)    # data up to t−1
predict 1  ⇔  mean α > 0.0005 × bear, with at least 3 longs every day (the 3 highest α)
```

- The 0.0005 threshold and the 3-long floor were fixed before seeing any results ([`../shadow/PREREG.md`](../shadow/PREREG.md) (Chinese)); they were never searched.
- On non-alert days it is **identical** to the baseline whenever at least 3 stocks have α > 0 (this held on every non-alert day in CV), so any divergence is confined to alert days.

| Metric | gate_shrink | Baseline |
|---|---:|---:|
| CV | **0.0010107** | 0.0009680 |
| Paired 95% confidence interval vs RF | [−0.000047, +0.000133] | — |
| Per-year difference vs RF | +0.000022 / +0.000049 / +0.000056 (3/3 years) | — |
| Seed×year cells beating RF (of 15) | 13/15 (Keep) | — |
| Phase 1 (June–September) total score | 0.1209 | 0.1238 |
| 15-day window total | **+0.1191** (+0.1208 if 12/04 was an alert day) | +0.0769 |

**Daily commands** (run from the repository root; `data_new/` must already contain the course data for the training end date):

```bash
.venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily fetch   --day 2026-12-08
.venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily gate    --day 2026-12-08   # only check whether today is an alert day
.venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily predict --day 2026-12-08 \
    --prev-inputs results/jianxuan_daily/2026-12-05/inputs --template <official_session_template.csv>
```

- This script merges the three one-off scripts of 12/02, 12/03 and 12/04 that existed only in `/tmp`.
- Rerunning 12/03 with it: the maximum difference in the 5-seed mean α against the original file is 6.5e-19 and the submission file is bit-for-bit identical; the 12/02 and 12/03 alert decisions also match the original `gate.json` files exactly.
- `--prev-inputs` is the `inputs/` folder left by the previous session's run (cumulative margin-trading and day-trading files). For runs before 12/05 it is `results/jianxuan_stage11_1204/inputs`.

## 3. Best CV: diverse_vote (majority vote of three heterogeneous models)

| Voter | Model |
|---|---|
| cluster_lgbm | LightGBM (`LGBM_B`: 800 trees, learning rate 0.02, 7 leaves, at least 1000 samples per leaf) on BASE + 2 KMeans cluster features (1-day within-cluster residual, 5-day cluster momentum); target is the clipped α |
| retail α RF | The baseline |
| A2_gap | LightGBM (`LGBM_B`) on BASE + 4 chip/price-volume ranks + 3 EMA21 trendline features + 2 gap-reversal ranks; at least 3 longs per day |

Predict 1 only if at least two of the three voters predict 1. The third voter was selected using 2023–24 out-of-fold predictions only ([`../shadow/votes/PREREG_diverse_vote.md`](../shadow/votes/PREREG_diverse_vote.md) (Chinese)), so 2025 is a comparatively clean out-of-sample year.

| Metric | diverse_vote | top3_vote (cluster + A2_gap + A2_ema) | cluster_lgbm alone | Baseline |
|---|---:|---:|---:|---:|
| CV | **0.0011094** | 0.0011038 | 0.0010867 | 0.0009680 |
| vs RF on bear-alert days (207 days) | +0.000242 | +0.000262 | +0.000295 | — |
| vs RF on non-alert days (517 days) | **+0.000101** | +0.000085 | +0.000048 | — |
| vs RF on market-down days (361 days) | −0.000237 | −0.000423 | −0.000340 | — |
| 15-day window total | +0.0335 | +0.0202 | +0.0261 | +0.0769 |

- Paired 95% confidence interval of diverse_vote vs RF over 2023–2025: [+0.000033, +0.000250]. The lower bound is above zero, **but this is not confirmed superiority**: the interval includes the 2023–24 years used to select the third voter; on 2025 alone it is [−0.000020, +0.000423]; and it is not adjusted for the many methods compared.
- top3_vote is the top three picked on the same CV, so its CV is optimistically biased; treat it as an exploratory comparison only.
- The code in `../shadow/votes/` consists of the original scripts run on those days, with hard-coded dates; it is a research record only.

## 4. Negative results and risk controls

| Item | Conclusion | Evidence |
|---|---|---|
| **rf_0005** (unconditional α > 0.0005) | CV 0.001054, beats RF in 3/3 years, highest 15-day total (+0.1262). But it simply buys less every day: it averages **0.0011 below** RF on market-up days and 0.0013 above on down days, which amounts to a market-timing bet on declines | [`../results_summary/cv_dual/`](../results_summary/cv_dual/), [`../results_summary/ranking_1205.md`](../results_summary/ranking_1205.md) |
| **Round 1: A_ridge** | Purged D +0.00007, but the positive value comes from market timing while the stock-selection contribution is −0.000121; only 2024 is positive → eliminated | [`../results_summary/round1/`](../results_summary/round1/round1_ab_report.md) (Chinese) |
| **Round 1: B1–B4** | All D < 0 in the 2×2 design | Same as above |
| **Stage 12: 12B overseas exposure** | The screening IC of 0.048 (t 5.2) is real, but the raw IC shows signal decay in the RF evaluation years (2023 0.045 → 2025 0.015) and all 5 seeds are negative in 2025 → eliminated (E5, E6) | [`../results_summary/stage12/`](../results_summary/stage12/stage3_audit_verdict.md) (Chinese) |
| **Stage 12: 12C peer money flow** | Best screening t 1.99 < 2 → not run, as pre-registered | Same as above |
| **Stage 12: 12D chip liquidity** | Feature collinearity: `amihud_20d` correlates about −0.26 with `margin_utilization` and `foreign_ownership`, and its incremental IC over the outer RF is about 0 → eliminated | Same as above |
| **Score decomposition** | Most CV gains of the "improvements" fall within seed noise (about 5e-5); after splitting the score into market timing and stock selection, most of the difference comes from net long/short exposure, not selection | [`../shadow/stage12/eval_core.py`](../shadow/stage12/eval_core.py) |

## Why gate_shrink is recommended over the other methods

1. **Lowest risk:** no new model, no new data source, only the final step changes; identical to the baseline on non-alert days.
2. **Beats RF in all three years, stable across seeds** (13/15), and also ahead in the 15-day window.
3. **diverse_vote** has a higher CV, but needs three models retrained daily, a much more complex pipeline. It loses to RF on market-down days, and the current window has more down days than up days, leaving it 0.043 behind. Its CV advantage over RF is not confirmed (see §3).
4. **rf_0005** is an unconditional short bias and would clearly lag once the market rebounds.
5. Among the top 10, only diverse_vote has a paired 95% lower bound above zero, with the selection and multiple-comparison caveats in §3; the other nine are all ≤ 0. gate_shrink is therefore a "robust small improvement", not a proven win.
