# E5: official TWSE industry classification

[`fetch_industry.py`](fetch_industry.py) downloads the public TWSE ISIN pages for listed (`strMode=2`) and OTC (`strMode=4`) stocks. It needs no API key.
- It keeps 4-digit codes that have an industry and writes `data/processed/tw_stock_industry.csv` (UTF-8-SIG; columns `stock_id, stock_name, market, industry`).
- The 2026-11-12 download has 1,986 rows.
- All 100 project stocks matched: 91 listed and 9 OTC, in 24 industries. The largest are 半導體業 (19 stocks), 金融保險業 (16), 電腦及週邊設備業 (12) and 電子零組件業 (12). Eleven industries have a single stock.

[`train_e5.py`](train_e5.py) makes one change at a time to the E2 regressor. Each arm is scored with `gt_0` and with the E4 `top_half` rule.
- `industry_onehot`: adds a one-hot of the industry.
- `industry_relative`: adds six features:
  - five lagged F0 fields minus their same-date industry mean (over all 100 stocks): `intraday_return_1d`, `daily_return_1d`, `momentum_5d`, `relative_volume_20d`, `foreign_net_buy_ratio`;
  - the industry's mean lagged intraday return.

```text
uv run --with requests --with lxml python -m members.jianxuan.e5.fetch_industry   # requests/lxml only for this command
uv run python -m unittest tests.test_jianxuan_e5 -v
uv run python -m members.jianxuan.e5.train_e5                                     # about 8 min; results/jianxuan_rf_e5_v1/
```

## Results (`results/jianxuan_rf_e5_v1`)

Δ and wins are paired against the control with the **same** decision rule.

| Config | CV | 2023 | 2024 | 2025 | Δ vs control | Wins /15 |
|---|---:|---:|---:|---:|---:|---:|
| `industry_onehot__top_half` | 0.000802 | 0.000424 | 0.001020 | 0.000962 | +0.000017 | 9 |
| `industry_relative__top_half` | 0.000790 | 0.000479 | 0.001013 | 0.000878 | +0.000005 | 7 |
| `control__top_half` (= E4) | 0.000785 | 0.000442 | 0.000992 | 0.000921 | 0 | — |
| `industry_onehot__gt_0` | 0.000692 | 0.000381 | 0.000778 | 0.000917 | +0.000109 | 10 |
| `industry_relative__gt_0` | 0.000630 | 0.000530 | 0.000523 | 0.000836 | +0.000046 | 12 |
| `control__gt_0` (= E2) | 0.000583 | 0.000436 | 0.000566 | 0.000747 | 0 | — |

**Reading:**
- **With the `top_half` rule, industry information adds nothing measurable:** +0.000005 to +0.000017, and 7–9 wins out of 15.
- **With `gt_0`, the industry one-hot adds +0.000109,** but only in 2024–2025; 2023 is −0.000055. Even so, it stays below every `top_half` configuration.
- **Look-ahead caveat:** the industry labels are those on the download date, applied to all history, so a reclassification would be a small look-ahead.

**Conclusion:** keep `regressor__top_half` without industry features.
