# E6: last night's US sector moves and candle shapes

**Data.** [`fetch_us_sectors.py`](fetch_us_sectors.py) downloads adjusted daily OHLC from Yahoo Finance (public, no key) for five tickers: `^SOX`, `XLK`, `XLF`, `IYT` and `SPY`. It writes `data/processed/us_sector_daily.csv` (2019-11-01 to 2026-09-04; 1,719 sessions per ticker). The download date was 2026-11-12.

**Mapping.** Each Taiwan stock gets one US proxy through its official industry (E5 file). The mapping is in [`features_e6.py`](features_e6.py):

| Taiwan industry | US proxy |
|---|---|
| 半導體業 | `^SOX` |
| Electronics industries | `XLK` |
| 金融保險業 | `XLF` |
| 航運業 | `IYT` |
| Everything else | `SPY` |

**Timing.** Taiwan date `t` uses the latest US session dated **strictly before** `t`, at most five days old. That session closes around 04:00–05:00 Taipei time, before the 09:00 open.
- Check: TSMC on 2025-07-03 gets the US 07-02 session (SOX +1.88%), and TSMC opened +1.84%.
- Across 2020–2025, the correlation of the matched US sector return with the Taiwan opening gap is +0.46. With the Taiwan open-to-close return it is −0.045.

**Arms.** [`train_e6.py`](train_e6.py) adds these to the E2 regressor:
- `us_sector_returns`: the sector's overnight return, its open-to-close return, and its return minus SPY.
- `us_sector_kline`: the three return features plus signed body, upper and lower shadow, and high–low range.

```text
uv run --with yfinance python -m members.jianxuan.e6.fetch_us_sectors   # yfinance only for this command
uv run python -m unittest tests.test_jianxuan_e6 -v
uv run python -m members.jianxuan.e6.train_e6                           # about 8 min; results/jianxuan_rf_e6_v1/
```

## Results (`results/jianxuan_rf_e6_v1`)

Δ and wins are paired against the control with the same decision rule.

| Config | CV | 2023 | 2024 | 2025 | Δ vs control | Wins /15 |
|---|---:|---:|---:|---:|---:|---:|
| `control__top_half` (= E4) | **0.000785** | 0.000442 | 0.000992 | 0.000921 | 0 | — |
| `us_sector_returns__top_half` | 0.000760 | 0.000449 | 0.000863 | 0.000968 | −0.000025 | 7 |
| `us_sector_kline__top_half` | 0.000700 | 0.000493 | 0.000683 | 0.000925 | −0.000085 | 6 |
| `us_sector_returns__gt_0` | 0.000646 | 0.000531 | 0.000498 | 0.000910 | +0.000063 | 11 |
| `control__gt_0` (= E2) | 0.000583 | 0.000436 | 0.000566 | 0.000747 | 0 | — |
| `us_sector_kline__gt_0` | 0.000538 | 0.000464 | 0.000295 | 0.000854 | −0.000045 | 9 |

**Reading:**
- **US sector information does not help the `top_half` model.** The candle-shape features hurt, mostly in 2024 (−0.00031).
- The US move is largely absorbed by Taiwan's **opening** gap, while the score uses the open-to-close return.
- Under `gt_0`, sector returns add +0.000063 (11/15 wins), but the result stays well below `top_half`.
- Using these features in Phase 2 would also require downloading US data every morning before 09:00.

**Conclusion:** not adopted.
