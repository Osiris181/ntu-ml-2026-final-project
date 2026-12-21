# Stage 0: audit and error analysis (2026-11-15)

[`diagnose.py`](diagnose.py) trains nothing. It audits timing, scans data quality, and analyses where the two frozen models (`final/`) lose, using the saved E4 validation scores (3 folds × 5 seeds). Labels and returns are read only up to 2025-12-31; the Jan–May 2026 holdout is untouched. Same-day quantities (opening gap, market move) are used for diagnosis only.

```text
uv run python -m members.jianxuan.stage0.diagnose      # about 1 min -> results/jianxuan_stage0_v1/
```

Two follow-up checks were run as one-off commands on the same inputs: the sentinel-day impact, and the naive / volatility-neutral table (saved as `naive_and_vol_neutral_diagnostic.csv`).

## 1. Timing

| Check | Result | Verdict |
|---|---|---|
| F0 lags recomputed from raw data | `intraday_return_1d` = r[t−1], `foreign_net_buy_ratio` = raw[t−2], `rsi_normalized` = RSI[t−1]/100; max difference ≤ 1e−16 | F0 implements the locked policy exactly |
| Supplied RSI | corr(ΔRSI[d], close-to-close return d) = +0.85; with return d+1 = +0.006 | RSI[d] uses data through d only; using [t−1] is causal |
| Supplied SMA | Equals the 30-session mean of adjusted close ending on d (relative error 7e−16) | No look-ahead; the undocumented window is **30** |
| US series, original file | Row dated t vs Taiwan's opening gap on t: corr +0.60 (`^IXIC`), +0.59 (`^GSPC`), −0.50 (`^VIX`). The previous row (what F0 uses): −0.08 | Row t holds the US session that closed before Taiwan's open on t. **F0's US features are one session stale.** Not leakage |
| `^TWII`, original file | Row t vs same-day close-to-close of the 100 stocks: +0.92 | Row t is the same Taiwan day; strict-prior is required and F0 does it |
| US series, updated file (Sep–Nov 2026, n=45) | Row t vs gap t: −0.09; previous row vs gap t: +0.35 | Dated by US date. Strict-prior gives the *fresh* session, so there is a train/serve mismatch. Using "row dated t" on this file would be look-ahead |
| Institutional lag | Daily rank IC of `foreign_net_buy_ratio` with r[t]: t−1 = −0.026 (t-stat −6.7); t−2 = −0.011 (t-stat −2.9) | The locked t−2 policy keeps under half of the signal. Changing it needs a team decision and a publication-time check |

**New data defect:** in `updated_data_7_Nov`, the row dated **2026-10-23 is −1 in every column for all 100 stocks**, and `^TWII` and `TX_OI` are −1 in the global file. The shared loader keeps it as a real session.
- Effect on features built after that day:
  - `daily_return_1d`, `taiex_return`, `excess_return_1d`: wrong for 2 sessions.
  - `momentum_5d`: wrong for 5 sessions.
  - 20-session volume ratios: about 5% too high for 20 sessions.
  - α's `dist_20d_low`: about −500 instead of +0.05, for 20 sessions (to about 2026-11-23).
- Effect on predictions (flips out of 50), comparing raw vs cleaned inputs:
  - Regressor: 16, 10, 4, 2, 2, 4 on the first six sessions, then 0.
  - α: 20, 14, 0, 6, 6, 4, 6, 2 on the first eight sessions, then 0.
- Phase 1 dates (≤ 9/30) are not affected.

## 2. Data quality (100 stocks, 2020–2025, 145,847 rows)

| Item | Count | Reading |
|---|---:|---|
| Missing `r` / `y ≠ (close > open)` / volume = 0 | 0 / 0 / 0 | Clean |
| F0 missing cells | 1.37% for the worst features | 60% of them are in each stock's first 20 sessions |
| `r = 0` (flat) | 10,811 (7.4%) | Labelled `y = 0` but contributes 0 to the score. Biases plain classifiers toward 0; harmless for regression |
| `\|r\|` > 5% / 7% / 10% | 4,879 / 1,604 / 183 | Range −16.4% to +19.5% |
| Close-to-close move beyond the 10% limit | **0** | No ex-dividend or mispricing artifacts. The extreme `r` values are real limit-to-limit moves |
| One-price days (high = low) | 217 (168 in 2025) | All are locked-limit days. `r = 0`, so they do not affect the score |
| Open at the limit (`\|gap\|` > 9.5%) | 421 (257 in 2025) | — |
| Weight concentration | Top 1% / 5% / 10% of `\|r\|` rows hold 6% / 22% / 35% of Σ`\|r\|` | A few rows decide the score |

## 3. Error analysis (validation 2023–2025, 50 targets; contribution averaged over 5 seeds)

Baselines: All-1 = +0.000045 / −0.000338 / −0.000447; All-0 is the negative.

**Worst 100 rows (0.28% of rows):**

| | `alpha__top_half` | `regressor__top_half` |
|---|---:|---:|
| Their sum as a share of the total score | −29% | −30% |
| Predicted 0 and rose / predicted 1 and fell | 94 / 6 | 95 / 5 |
| All five seeds on the same side | 100% | 100% |
| Median `\|r\|` | 8.2% | 8.2% |
| In the day's top-20% ATR stocks | 66% | 65% |
| Median `\|previous-day intraday return\|` (all rows: 0.8%) | 2.0% | 1.8% |
| Share of `\|r\|` explained by the market move (median) | 8% | 8% |
| On top-10% `\|market move\|` days | 31% | 28% |
| Median day-dispersion percentile | 0.89 | 0.88 |
| `\|gap\|` > 2% (all rows: 7%) | 26% | 24% |
| Gap up and continued / gap down and reversed | 28 / 26 | 30 / 23 |
| Distinct dates / stocks | 81 / 28 | 81 / 29 |

**What the model actually does:**

| Finding | Evidence |
|---|---|
| It is long quiet stocks and short volatile ones | Up-pick share by ATR quintile (quiet → volatile): 94%, 82%, 46%, 15%, 13% (α) |
| That tilt alone earns most of the score | Naive rule "25 lowest-ATR stocks = 1", no ML: **0.000627** (0.000363 / 0.001028 / 0.000490) |
| Its stock selection *within* volatility groups is worth about half | `top_half` applied inside each ATR quintile: α 0.000418, regressor 0.000369. Year std 0.00009–0.00010, versus 0.00024–0.00040 |
| It is not beta-neutral | Slope of daily contribution on the market move: −0.28 (regressor), −0.31 (α); corr −0.45 to −0.49 |
| It earns on down days and pays on up days | Mean contribution (α) by market move: < −1%: +0.0065; −1 to −0.3%: +0.0029; flat: +0.0005; +0.3 to 1%: −0.0015; > +1%: −0.0035 |
| Its worst days are up days led by volatile stocks | 2023-07-21 (market +1.8%): −0.0175; 2023-07-03; 2023-09-22 |
| P&L is concentrated | Worst 20 days: −30% of the total. Best 20 days: +44% to +46% |
| The gap is not usable | The gap is known only at 09:00. The one losing gap bucket is gap < −2% (mean r +0.47%, up-pick 30–35%, contribution −0.0007 to −0.0012) |

**Reading:**
- The losses are not from market direction (market explains 8% of the worst rows' moves) and not noise (all seeds agree).
- They are single volatile stocks that surge intraday while the model is structurally short them.
- More seeds or bigger forests will not fix this.

## Already tested before Stage 0 (do not repeat)

| Stage item | Experiment | Result |
|---|---|---|
| Clip target p1/p99, p5/p95, ±4% | E2/E3 | 0.000583 / 0.000584 / 0.000572 (`> 0` rule): no difference |
| Classifier + `\|r\|` weight | E2 | 0.000561 |
| √`\|r\|` or clipped weights + weighted-base threshold | E3 | 0.000655–0.000674 |
| Regression on clipped r | E2 | 0.000583; with `top_half` 0.000785 |
| De-meaned (alpha) target; beta model blended in | E3/E4 | α `> 0` 0.000781; α `top_half` 0.000812; beta alone 0.00023–0.00026 (direction accuracy 47–55%) |
| Threshold from training base rate | E2 | `t_base` 0.000509 |
| Rank within day | E4 | +0.0002, 14/15 wins |
| No `stock_id` / code prefix | E2 | 0.000480 / 0.000509 vs 0.000509 control |
| `max_depth`, `min_samples_leaf`, `max_features` | E2 grid | `sqrt` best; depth/leaf flat |
| Ranks, previous gap, ΔVIX, foreign + trust sum | E2 `derived_features` | +0.000007 |
| Candlestick/VSA, choppiness | E2/E3 | +0.000037 / −0.000024 |
| Industry, US sectors, recency weighting | E5/E6/E7 | +0.000017 / −0.000025 / −0.000054 or worse |
