# E4: rank-within-day decision rule

[`train_e4.py`](train_e4.py) turns the post-hoc E3 diagnostic into an explicit, fixed rule:

> **`top_half`**: each day, predict 1 for the `floor(n/2)` highest model scores among that day's 50 target stocks, and 0 for the rest.

**The rule has no tuned threshold or share.** Ties are broken by row order (date, stock_id).

**The rule is market-neutral.** With exactly half predicted up, the daily contribution is (sum of top-half returns − sum of bottom-half returns) / n. So any move common to all stocks cancels, and the model only has to order the stocks.

**Inputs and paired references:**
- The rule is applied to two score sources, fitted exactly as in E2/E3:
  - `regressor`: the E2 RF regressor.
  - `alpha`: the E3 stock-alpha RF. It drops the global features and `day_of_week`, and adds the E3 candlestick/VSA and relative features.
- Each source is also scored with its usual `> 0` rule as the paired reference.
- Folds, seeds, keys and scorer are the same as E1–E3. The holdout is not read.

```text
uv run python -m unittest tests.test_jianxuan_e4 -v
uv run python -m members.jianxuan.e4.train_e4        # about 10 min; writes results/jianxuan_rf_e4_v1/
```

## Results (`results/jianxuan_rf_e4_v1`)

| Config | CV | 2023 | 2024 | 2025 | pred_pos_rate | Days with positive contribution | Wins vs same source `> 0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `alpha__top_half` | **0.000812** | 0.000320 | 0.001301 | 0.000815 | 50% | 57.8% | 9/15 |
| `regressor__top_half` | 0.000785 | 0.000442 | 0.000992 | 0.000921 | 50% | 57.6% | **14/15** |
| `alpha__gt_0` | 0.000781 | 0.000540 | 0.001221 | 0.000581 | 60% | 58.3% | — |
| `regressor__gt_0` (= E2) | 0.000583 | 0.000436 | 0.000566 | 0.000747 | 46% | 54.1% | — |

Paired seed×fold differences:
- **`regressor__top_half` − `regressor__gt_0`: +0.000202, 14/15 wins.** By year: 2023 +0.000006, 2024 +0.000427, 2025 +0.000173.
- `alpha__top_half` − `alpha__gt_0`: +0.000031, 9/15 wins. 2023 is −0.000220.
- `alpha__top_half` − `regressor__top_half`: +0.000026, 7/15 wins, with signs mixed across years.

**Reading:**
- The rank rule reliably improves the E2 regressor: +0.0002, 14 of 15 wins, and no year worse.
- With the rank rule, the two score sources are indistinguishable. The alpha model needs 15 extra features and all-stock daily means, so `regressor__top_half` is the simpler candidate.
- **Caveat:** the rule was found by looking at these same three years in E3. Only the one-time Jan–May 2026 holdout can confirm it.

## Finer split: decile returns and number of "up" predictions (post hoc, saved `regressor` scores only)

Each day the 50 stocks are ranked by the regressor score and cut into 10 groups of 5 (group 1 = highest score). The table gives each group's mean realized open-to-close return (%), averaged over 5 seeds:

| Group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 0.020 | 0.089 | 0.069 | 0.034 | 0.032 | −0.006 | −0.020 | −0.044 | −0.071 | −0.057 |
| 2024 | 0.175 | 0.075 | 0.057 | 0.020 | −0.000 | −0.029 | −0.088 | −0.081 | −0.167 | −0.300 |
| 2025 | 0.052 | 0.096 | 0.052 | 0.027 | 0.012 | −0.109 | −0.090 | −0.151 | −0.167 | −0.169 |
| Mean | 0.082 | 0.087 | 0.059 | 0.027 | 0.015 | −0.048 | −0.066 | −0.092 | −0.135 | −0.175 |

The table below predicts 1 for the top `k` stocks each day:

| k | 5 | 10 | 15 | 20 | **25** | 30 | 35 | 40 | 45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CV | 0.000411 | 0.000584 | 0.000703 | 0.000757 | **0.000786** | 0.000690 | 0.000557 | 0.000374 | 0.000103 |

**Reading:**
- Returns fall almost monotonically with rank. The ranking is informative at both ends and strongest at the bottom.
- The sign change falls between groups 5 and 6. Because every stock must receive 0 or 1 (there is no abstaining), `k = 25` is the best choice: it is highest in 2023 and 2025 and ties `k = 20` in 2024.
- The fixed rule therefore stays at `k = 25`.
- This table is a sensitivity check on reused CV years, not a tuning step.
