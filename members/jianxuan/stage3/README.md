# Stage 3: domain features (started 2026-11-15)

Same rules as [`../stage1/README.md`](../stage1/README.md): one change, the fixed Keep/Drop rule in `stage1/common.py`, holdout never read.

## 3-1. Five-session cumulative institutional flow: **Drop** (both configurations)

[`s3_1_institutional_5d.py`](s3_1_institutional_5d.py) → `results/jianxuan_stage3_1_v1/` (about 13 min). Leakage test: `tests/test_jianxuan_stage3.py`.

- **Hypothesis:** one day of institutional net buying is noisy; a week's accumulated direction is more informative.
- **Change:** two added fields under the locked t−2 lag, over sessions t−6..t−2: `foreign_net_buy_ratio_5d` and `trust_net_buy_ratio_5d` = Σ net-buy shares / Σ volume.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + institutional 5d | +0.000429 | +0.000996 | +0.000862 | +0.000762 | 0.000242 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + institutional 5d | +0.000338 | +0.001293 | +0.000839 | +0.000823 | 0.000390 | 0.500 | **Drop** |

- **Paired vs previous best:** regressor −0.000023, 6/15 wins, worst year −0.000059; α +0.000012, 9/15 wins (one short of the 10-win rule), worst year −0.000007.

**Why it does not help (descriptive check, mean daily rank IC with the intraday return, 100 stocks):**

| Field | 2020–2022 | 2023–2025 |
|---|---:|---:|
| Foreign ratio, t−2 (F0) | −0.027 | +0.005 |
| Foreign ratio, 5 sessions to t−2 (new) | −0.021 | +0.020 |
| Trust ratio, t−2 (F0) | +0.003 | +0.011 |
| Trust ratio, 5 sessions to t−2 (new) | +0.003 | +0.018 |
| Foreign ratio, **t−1** (not allowed by the locked policy) | −0.030 | −0.021 |

- At lag t−2 the foreign-flow relation changed sign between the training years and the validation years, so a model trained on the past cannot use it. Accumulating five sessions does not fix that.
- At lag t−1 the relation is stable in both periods. This supports raising the institutional-lag question with the team; it stays locked at t−2 here.
- The 2023–2025 column uses validation-year returns. It is description only and was not used to choose anything.

## 3-2. Risk profile (beta, idiosyncratic volatility, MAX, intraday volatility): **Drop** (both configurations)

[`s3_2_risk_profile.py`](s3_2_risk_profile.py) → `results/jianxuan_stage3_2_v1/` (about 13 min). Leakage test: `tests/test_jianxuan_stage3.py`.

- **Hypothesis:** volatility is the one stable signal (Stage 0, Stage 2-1), so describing risk from several angles should sharpen the ranking.
- **Change:** four added fields, each from sessions t−1 and earlier. The market return of a past date is the equal-weight mean close-to-close return of all stocks that day.

| Field | Definition | Motivation |
|---|---|---|
| `beta_60d` | cov(stock, market) / var(market), close-to-close returns, t−60..t−1 | Betting against beta (Frazzini & Pedersen, 2014) |
| `idio_vol_20d` | std of (stock − market) return, t−20..t−1 | Idiosyncratic volatility (Ang et al., 2006) |
| `max_return_20d` | largest close-to-close return, t−20..t−1 | MAX / lottery effect (Bali et al., 2011) |
| `intraday_vol_20d` | std of close/open − 1, t−20..t−1 | Volatility of the target itself |

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + risk profile | +0.000425 | +0.000934 | +0.000781 | +0.000713 | 0.000213 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + risk profile | +0.000368 | +0.001291 | +0.000766 | +0.000808 | 0.000378 | 0.500 | **Drop** |

All-0 / All-1 as in 3-1.

- **Paired vs previous best:** regressor −0.000072, 3/15 wins, worst year −0.000139; α −0.000003, 9/15 wins, worst year −0.000049.
- **Spearman correlation with `atr_normalized` (2020–2022 training rows):** `intraday_vol_20d` 0.95, `idio_vol_20d` 0.89, `max_return_20d` 0.82, `beta_60d` 0.77.

**Reading:** the four fields mostly repeat what ATR already says. With `max_features="sqrt"`, five volatility fields make the forest split on volatility more often, which strengthens the low-volatility tilt rather than adding selection skill. The regressor gets clearly worse; α is unchanged.

## Stage 3 conclusion so far

Neither added feature group is adopted. Together with E2/E3 (candlestick, ranks), E5 (industry) and E6 (US sectors), every feature built from the supplied price/volume/institutional data under the locked lags has been within noise or worse. The one stable unused signal found is foreign flow at t−1, which the locked policy excludes.

## 3-3. Dealer net buying: **Drop** (both configurations)

[`s3_3_dealer_flows.py`](s3_3_dealer_flows.py) → `results/jianxuan_stage3_3_v1/`. Shared runner: [`added_fields.py`](added_fields.py). Leakage test in `tests/test_jianxuan_stage3.py`.

- **Hypothesis:** the two dealer columns of the supplied data are not in F0; proprietary and hedging trades may carry stock-level information.
- **Change:** `dealer_self_net_buy_ratio` and `dealer_hedge_net_buy_ratio` = net-buy shares[t−2] / volume[t−2].

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + dealer flows | +0.000342 | +0.001005 | +0.000899 | +0.000749 | 0.000291 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + dealer flows | +0.000318 | +0.001280 | +0.000746 | +0.000781 | 0.000394 | 0.500 | **Drop** |

- **Paired vs previous best:** regressor −0.000036, 5/15 wins; α −0.000030, 7/15 wins.
- **Mean daily rank IC with the intraday return, 2020–2022:** proprietary +0.005, hedging −0.004. Both are about a sixth of the foreign-flow IC at the same lag (−0.027).

**Reading:** dealer flows two sessions old carry almost no information about the next intraday return.

## 3-4. Foreign futures positioning (`TX_OI`) and KOSPI: **Drop** (both configurations)

[`s3_4_futures_kospi.py`](s3_4_futures_kospi.py) → `results/jianxuan_stage3_4_v1/`. Leakage test in `tests/test_jianxuan_stage3.py`.

- **Hypothesis:** the two global series not in F0 describe market state that changes which stocks do well.
- **Change:** three market-wide fields under the locked global rule (latest nonmissing value dated strictly before t, at most five calendar days old): `kospi_return`, `tx_oi` (contracts), `tx_oi_change`.
- **Timing check (2020–2022, no stock returns):** KOSPI's row-t return correlates +0.75 with TAIEX's row-t return and +0.03 with the next row, so `^KS11` rows are same-day values and strict-prior is the right rule.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `regressor__top_half` + TX_OI + KOSPI | +0.000318 | +0.001038 | +0.000917 | +0.000758 | 0.000315 | 0.500 | **Drop** |
| `alpha__top_half` | +0.000320 | +0.001301 | +0.000815 | +0.000812 | 0.000401 | 0.500 | previous best |
| `alpha__top_half` + TX_OI + KOSPI | +0.000338 | +0.001292 | +0.000849 | +0.000826 | 0.000389 | 0.500 | **Drop** |

- **Paired vs previous best:** regressor −0.000027, 6/15 wins, worst year −0.000124 (2023); α +0.000015, 7/15 wins.

**Reading:** these fields are the same for every stock on a date, so under `top_half` they can only act through interactions, and none is found. Every column of the supplied data has now been tried.
