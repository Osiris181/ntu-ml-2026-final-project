# Phase 1 submissions (Random Forest, top two CV configurations)

[`make_phase1.py`](make_phase1.py) refits each configuration once and writes two upload-ready files to `submissions/` (gitignored). Nothing is uploaded.

**Refit:**
- Training data: all 100 stocks, 2020-01-01 to 2025-12-31 (145,847 rows), seed 42.
- No 2026 labels are used, and the Jan–May 2026 holdout is not read.

**Prediction rows:**
- The 50 × 84 keys of `sample_submission.csv`.
- Features are built with the shared F0 formulas from the original data plus `updated_data_7_Nov` (labels in the update are dropped).
- Each date's 50 scores are ranked, and the top 25 get 1.

| File | Configuration | CV (2023–25, 5 seeds) | Notes |
|---|---|---:|---|
| `jianxuan_rf_alpha_top_half_phase1.csv` | E4 `alpha__top_half` | 0.000812 | RF on return minus training-day mean (clip ±0.04); no globals or weekday; + E3 candlestick/VSA + relative features |
| `jianxuan_rf_industry_top_half_phase1.csv` | E5 `industry_onehot__top_half` | 0.000802 | E2 RF regressor + TWSE industry one-hot |

**Checks:**
- Header and id order are identical to the template.
- All values are 0/1, with exactly 25 ones per date.
- No missing features on the template dates.
- The two files agree on 74.7% of cells.

```text
uv run --with requests --with lxml python -m members.jianxuan.e5.fetch_industry   # if tw_stock_industry.csv is absent
uv run python -m members.jianxuan.phase1.make_phase1                             # about 1 min; refuses to overwrite
```

**Caveats:**
- The CV difference between the two configurations (0.00001), and between them and `regressor__top_half` (0.000785), is within noise.
- Phase 1 feedback must not be used to choose among them for later work.

## Leakage audit (2026-11-13)

Every feature for a Phase 1 date `t` is required to be public before 09:00 on `t`. Each source was checked against the combined original and updated data.

| Source | Data used for date `t` | Check | Result |
|---|---|---|---|
| Price, volume, candlestick/VSA | session `t−1` and earlier, per stock | unit tests overwrite `t` and later with 99999; features up to `t` are unchanged | no leakage |
| Supplied SMA/RSI/MACD/ATR/BBANDS | row `t−1` | ΔSMA on row d correlates with the return on d (+0.20), not on d+1 (+0.01): the indicators use data through d only | no leakage |
| Institutional ratios | session `t−2` | shared F0 rule | conservative |
| ^TWII | latest row dated strictly before `t` | row d is Taiwan's close on d in both files | no leakage |
| ^GSPC/^IXIC/^VIX | latest row dated strictly before `t` | see note below | no leakage |
| Training labels | 2020–2025 only | `TRAIN_END = 2025-12-31`; no 2026 labels, including the June–August answers in the supplied file | no leakage |
| Original → update seam (8/31 → 9/1) | — | overnight-gap distribution at the seam matches June–August (median absolute gap 0.71% vs 0.87%) | no adjustment-basis jump |
| Industry labels | TWSE list downloaded 2026-11-12 | applied to all dates | small look-ahead if a stock was reclassified |

**Note on the global file in `updated_data_7_Nov`:** it dates US series differently from the original file. In the original, row `d` holds the US close of the previous US session; its correlation with Taiwan's gap on `d` is +0.57. In the update, row `d` holds the US close of US date `d`; its correlation with Taiwan's gap on the next row is +0.27, and with the gap on `d` it is −0.04.

With the strict-prior rule, September features therefore get *fresher* US values than training did. These values were still public before 09:00, so this is a train/serve **inconsistency, not leakage**. It can only make September predictions less accurate, not inflate them.

- It affects `industry_top_half`, which uses the F0 US features.
- It does not affect `alpha_top_half`, which drops all global features.
- Every team model built on F0 shares the issue, and Phase 2 live data must follow one convention consistently.
