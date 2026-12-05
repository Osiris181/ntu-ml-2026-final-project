# Stage 8: retail positioning from FinMind (started 2026-11-19)

Same rules as [`../stage1/README.md`](../stage1/README.md): fixed Keep/Drop rule in `stage1/common.py`, holdout never read.

## 8-A. Margin trading (融資融券) and day trading (當沖): **Keep** (both groups together)

```text
uv run python -m members.jianxuan.stage8.fetch_finmind        # ~5 min -> data_finmind/ (FinMind v4 free, no token)
uv run python -m members.jianxuan.stage8.s8_a_retail_flows    # ~20 min -> results/jianxuan_stage8_a_v1/
```

- **Base:** the deployed daily model's inputs, `alpha__top_half` with institutional fields at t−1 (reproduces Stage 5-D: 0.000871). NOT protocol-compliant, like that model.
- **Hypothesis:** retail positioning is stock-level information the model does not have yet.
- **Timing:** every new field uses session t−1 per stock (TWSE publishes these statistics on the evening of t−1; not independently verified). Missing share 0.5–2%.
- **Fields:** see the script docstring (6 margin, 4 day-trade, incl. two same-date ranks).

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| [top_half] base | +0.000474 | +0.001341 | +0.000797 | +0.000871 | 0.000358 | 0.500 | base |
| [top_half] + margin | +0.000501 | +0.001368 | +0.000828 | +0.000899 | 0.000357 | 0.500 | Keep (10/15) |
| [top_half] + daytrade | +0.000531 | +0.001396 | +0.000890 | +0.000939 | 0.000355 | 0.500 | Keep (14/15) |
| [top_half] + both | +0.000565 | +0.001499 | +0.000867 | **+0.000977** | 0.000389 | 0.500 | **Keep (14/15)** |
| [natural] base | +0.000661 | +0.001263 | +0.000597 | +0.000840 | 0.000300 | 0.589 | base |
| [natural] + margin | +0.000699 | +0.001251 | +0.000696 | +0.000882 | 0.000261 | 0.586 | Keep (11/15) |
| [natural] + daytrade | +0.000661 | +0.001207 | +0.000649 | +0.000839 | 0.000260 | 0.599 | Drop (8/15) |
| [natural] + both | +0.000692 | +0.001313 | +0.000795 | **+0.000933** | 0.000272 | 0.594 | **Keep (12/15)** |

- `both` beats base in every year under both rules and in every seed's CV (+0.000054 to +0.000142).
- Six variant/rule comparisons were run; `both` was defined before running, but some of its margin may be selection luck.
- Not yet applied to the daily model; that needs a daily FinMind download before 09:00.

## 8-A on Phase 1 (2026-06-01..09-30, scored with supplied prices; report only)

[`phase1_frozen_retail.py`](phase1_frozen_retail.py): frozen `alpha__top_half` setup (train once 2020–2025, institutional t−2, top_half), with and without the 10 fields.

| Variant | seed 42 | 5-seed mean | min–max |
|---|---:|---:|---:|
| frozen `alpha__top_half` (reproduces the submitted file) | +0.001487 | +0.001216 | +0.000970 – +0.001487 |
| + margin + day trade | **+0.002357** | **+0.002237** | +0.001951 – +0.002373 |

Monthly-retrain variant (`phase1_retail.py`, institutional t−1): +0.001934 with top_half (+0.001255 without the fields); +0.001267 with the natural rule (+0.000544).

## 8-B. TWSE OpenAPI groups via FinMind history, one at a time: **sbl Keep**, others Drop

[`s8_b_twse_groups.py`](s8_b_twse_groups.py) → `results/jianxuan_stage8_b_v1/` (~40 min). Base = deployed daily inputs (α + institutional t−1 + 8-A); reproduces 8-A `both`.
Not testable with free history: 處置/注意股, 鉅額交易 (FinMind sponsor tier), 重大訊息 (one day per request).

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | Pred=1 | 決策 (wins/15) |
|---|---:|---:|---:|---:|---:|---|
| [natural] base | +0.000692 | +0.001313 | +0.000795 | +0.000933 | 0.594 | base |
| [natural] + sbl (借券賣出) | +0.000708 | +0.001342 | +0.000921 | **+0.000990** | 0.577 | **Keep (13)** |
| [natural] + valuation (PER/PBR/殖利率) | +0.000691 | +0.001315 | +0.000835 | +0.000947 | 0.592 | Drop (9) |
| [natural] + no_sab (暫停先賣後買) | +0.000694 | +0.001310 | +0.000784 | +0.000930 | 0.593 | Drop (9) |
| [natural] + ex_div (除權息) | +0.000725 | +0.001316 | +0.000784 | +0.000942 | 0.593 | Drop (9) |
| [top_half] base | +0.000565 | +0.001499 | +0.000867 | +0.000977 | 0.500 | base |
| [top_half] + sbl | +0.000576 | +0.001574 | +0.000936 | **+0.001028** | 0.500 | **Keep (11)** |
| [top_half] + valuation | +0.000544 | +0.001493 | +0.000902 | +0.000980 | 0.500 | Drop (8) |
| [top_half] + no_sab | +0.000513 | +0.001437 | +0.000858 | +0.000936 | 0.500 | Drop (5) |
| [top_half] + ex_div | +0.000567 | +0.001474 | +0.000818 | +0.000953 | 0.500 | Drop (5) |

- `sbl` improves every year under both rules (+0.000057 natural, +0.000051 top_half). Eight comparisons were run, so part of it may be luck.
- `ex_div` fires on 0.5% of rows and `no_sab` on 4.5%; with `min_samples_leaf=100` the forest can barely use such rare flags.

## 8-C. Wyckoff multi-session candle context (8 fields): Keep on frozen configs, mixed on the daily model

[`s8_c_wyckoff.py`](s8_c_wyckoff.py) → `results/jianxuan_stage8_c_frozen_v1/`, `results/jianxuan_stage8_c_daily_v1/`. Fields and formulas in the docstring; a perturbation check confirmed row t changes only with sessions ≤ t−1.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 決策 |
|---|---:|---:|---:|---:|---|
| `regressor__top_half` (frozen) | +0.000442 | +0.000992 | +0.000921 | +0.000785 | previous best |
| + Wyckoff | +0.000437 | +0.001035 | +0.000971 | +0.000814 | Keep |
| `alpha__top_half` (frozen) | +0.000320 | +0.001301 | +0.000815 | +0.000812 | previous best |
| + Wyckoff | +0.000383 | +0.001368 | +0.000861 | **+0.000871** | Keep |
| [natural] daily inputs (8-A) | +0.000692 | +0.001313 | +0.000795 | +0.000933 | base |
| [natural] + Wyckoff | +0.000737 | +0.001349 | +0.000841 | +0.000976 | Keep (12/15) |
| [top_half] daily inputs (8-A) | +0.000565 | +0.001499 | +0.000867 | +0.000977 | base |
| [top_half] + Wyckoff | +0.000522 | +0.001496 | +0.000888 | +0.000969 | Drop (7/15) |

## 8-D. All kept groups together (8-A + sbl + Wyckoff)

[`s8_d_combined.py`](s8_d_combined.py) → `results/jianxuan_stage8_d_v1/`.

| Rule | base (8-A) | + sbl | + Wyckoff | + sbl + Wyckoff | decision (combined) |
|---|---:|---:|---:|---:|---|
| natural | 0.000933 | 0.000990 | 0.000976 | **0.001001** | Keep (12/15, every year up) |
| top_half | 0.000977 | **0.001028** | 0.000969 | 0.001019 | Drop (9/15) |

The gains do not add up (+0.000057 and +0.000043 alone, +0.000068 together): the two groups largely overlap.
Under the natural rule the combination is only +0.000011 above sbl alone, well within noise.

## Phase 1 with sbl / Wyckoff on the frozen + 8-A setup (report only)

[`phase1_frozen_combo.py`](phase1_frozen_combo.py) → `results/jianxuan_stage8_phase1_combo_v1/`. Frozen alpha (train 2020–2025, institutional t−2) + 8-A, 5 seeds.

| Variant | Rule | seed 42 | 5-seed mean | min–max | 5-seed ensemble |
|---|---|---:|---:|---:|---:|
| 8-A (retail) | top_half | **+0.002357** | **+0.002237** | +0.001951 – +0.002373 | **+0.002285** |
| 8-A | natural | +0.002087 | +0.001864 | +0.001719 – +0.002087 | +0.002021 |
| + sbl | top_half | +0.001807 | +0.001764 | +0.001577 – +0.001901 | +0.001935 |
| + sbl | natural | +0.001578 | +0.001557 | +0.001459 – +0.001708 | +0.001502 |
| + Wyckoff | top_half | +0.002140 | +0.001999 | +0.001720 – +0.002372 | +0.002174 |
| + Wyckoff | natural | +0.001758 | +0.001789 | +0.001648 – +0.001983 | +0.001951 |
| + sbl + Wyckoff | top_half | +0.001617 | +0.001848 | +0.001617 – +0.002017 | +0.001972 |
| + sbl + Wyckoff | natural | +0.001269 | +0.001550 | +0.001217 – +0.001843 | +0.001590 |

sbl and Wyckoff, both kept in CV (8-B/8-C/8-D), lower every Phase 1 mean. Phase 1 is 84 sessions; CV covers 3 years.

## Daily-retrain backtest, 2026-11-16..18 (report only)

[`backtest_days.py`](backtest_days.py) → `results/jianxuan_stage8_backtest_1116_1118_v1/`. Each day retrained on sessions before it, 5-seed mean.

| Variant | natural 11/16 | 11/17 | 11/18 | mean | top_half mean |
|---|---:|---:|---:|---:|---:|
| daily (α + inst t−1) | +0.037206 | +0.001062 | +0.009091 | **+0.015786** | +0.004782 |
| + 8-A (deployed from 11/19) | +0.022593 | +0.002576 | +0.006494 | +0.010554 | **+0.005167** |
| + 8-A + sbl | +0.021072 | −0.000809 | +0.007124 | +0.009129 | +0.004179 |
| + 8-A + Wyckoff | +0.023221 | +0.002344 | +0.005739 | +0.010435 | +0.005085 |
| + 8-A + sbl + Wyckoff | +0.023657 | +0.001654 | +0.009068 | +0.011460 | +0.003531 |
| all 0 | +0.045772 | −0.001593 | +0.013768 | +0.019316 | — |

Target-stock mean intraday return was −4.6% on 11/16 (TAIEX −6%). Natural-rule differences come from how many 1s each model
predicted on that crash day (daily: 9, others: 20), i.e. market direction; all-0 beats every model. Stock picking (top_half) barely differs.

## Live period 9/1–11/18 (Stage 7 v2 setup: train to 8/31, 52 sessions; report only)

[`live_period_stage8.py`](live_period_stage8.py) → `results/jianxuan_stage8_live_v1/live_period_table_merged.csv` (63 rows: 23 new + 40 Stage 7 v2, reused, not retrained).
Pipeline check: a seed-42 rerun of 5-D α reproduces Stage 7 v2 (max |diff| 1.7e-18, floating point).

| # | Model | Rule | Total | Without 11/16 | Share of 1 |
|---:|---|---|---:|---:|---:|
| 1 | α inst t−1 + 8-A + Wyckoff | natural | **+0.2025** | +0.1796 | 0.54 |
| 2 | α inst t−1 + 8-A (deployed from 11/19) | natural | +0.1908 | +0.1677 | 0.54 |
| 3 | α inst t−1 + 8-A + sbl + Wyckoff | natural | +0.1838 | | 0.51 |
| 4 | α inst t−1 + 8-A + sbl | natural | +0.1822 | | 0.52 |
| 5 | α inst t−2 + 8-A + Wyckoff | natural | +0.1798 | | 0.52 |
| 6 | α inst t−2 + 8-A | natural | +0.1693 | | 0.52 |
| 7 | 5-D α inst t−1 (Stage 7 best, deployed 11/18) | natural | +0.1651 | +0.1306 | 0.44 |
| 58 | All-0 | — | +0.0625 | | 0 |

Paired daily differences (natural): #1 − #7 +0.037 (SE 0.025, 33/52 days); #2 − #7 +0.026 (SE 0.024, 34/52); #1 − #2 +0.012 (SE 0.008, 36/52).
