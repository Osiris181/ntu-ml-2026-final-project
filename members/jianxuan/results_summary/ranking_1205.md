# Method rankings as of 2026-12-05

Official metric, `mean((2ŷ−1)·(c−o)/o)`, over 50 target stocks per day. Reproduce with `.venv/bin/python -m members.jianxuan.shadow.ranking_1205`; the underlying data are [`recent_totals.csv`](ranking_1205/recent_totals.csv), [`recent_daily.csv`](ranking_1205/recent_daily.csv) and [`cv_regime.csv`](ranking_1205/cv_regime.csv). The retail α RF family uses institutional data at t−1 and is **not** a team-protocol result (see [findings for the team](../docs/findings_for_team.md) §2). No 2026/1–5 holdout data was read.

## 1. Phase 2 window replay, 11/16–12/04 (15 trading days, retrained daily up to t−1)

Totals are sums of daily scores. These are rolling replays, not a record of uploaded files.

| Rank | Method | 15-day total | Daily mean | Positive days | 9 market-down days | 6 market-up days |
|---:|---|---:|---:|---:|---:|---:|
| — | All zeros (reference only) | +0.1423 | +0.00948 | 9 | +0.2139 | −0.0716 |
| 1 | rf_0005 | +0.1262 | +0.00841 | 11 | +0.1698 | −0.0437 |
| 2 | gate_shrink¹ | +0.1191 | +0.00794 | 11 | +0.1626 | −0.0434 |
| 3 | retail α RF (official uploads) | +0.0769 | +0.00512 | 12 | +0.1040 | −0.0272 |
| 4 | diverse_vote | +0.0335 | +0.00223 | 9 | +0.0532 | −0.0197 |
| 5 | cluster_lgbm | +0.0261 | +0.00174 | 7 | +0.0442 | −0.0180 |
| 6 | A2_ema | +0.0249 | +0.00166 | 9 | +0.0418 | −0.0170 |
| 7 | top3_vote | +0.0202 | +0.00135 | 9 | +0.0365 | −0.0163 |
| 8 | A2_gap | +0.0126 | +0.00084 | 8 | +0.0324 | −0.0198 |

¹ Assumes no bear alert on 12/04 (`taiex.csv` only extends to 12/01). With an alert, the total is +0.1208.

15 days are very noisy; this table is not used for model selection.

## 2. 2023–2025 CV (5-day embargo, deploy-first, three years weighted equally), top 10

Difference columns are the mean daily score minus RF's.

| Rank | Method | CV | Paired 95% CI vs RF | Bear-alert days (207) | Non-alert days (517) | Market-up days (363) | Market-down days (361) | Years beating RF |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | diverse_vote | 0.001109 | [+0.000033, +0.000250]² | +0.000242 | +0.000101 | +0.000518 | −0.000237 | 3/3 |
| 2 | top3_vote³ | 0.001104 | [−0.000012, +0.000286] | +0.000262 | +0.000085 | +0.000691 | −0.000423 | 3/3 |
| 3 | cluster_lgbm | 0.001087 | [−0.000038, +0.000278] | +0.000295 | +0.000048 | +0.000575 | −0.000340 | 3/3 |
| 4 | A2_gap | 0.001066 | [−0.000056, +0.000252] | +0.000193 | +0.000060 | +0.000682 | −0.000490 | 3/3 |
| 5 | A2_ema | 0.001063 | [−0.000054, +0.000244] | +0.000259 | +0.000029 | +0.000638 | −0.000451 | 2/3 |
| 6 | lgbm_b | 0.001055 | [−0.000063, +0.000242] | +0.000271 | +0.000013 | +0.000572 | −0.000401 | 3/3 |
| 7 | rf_0005 | 0.001054 | [−0.000072, +0.000242] | +0.000138 | +0.000065 | −0.001109 | +0.001288 | 3/3 |
| 8 | B2_drift | 0.001013 | [−0.000135, +0.000225] | +0.000192 | −0.000013 | −0.001230 | +0.001328 | 2/3 |
| 9 | gate_shrink | 0.001011 | [−0.000047, +0.000133] | +0.000149 | 0 | −0.000398 | +0.000486 | 3/3 |
| 10 | B2_three | 0.001006 | [−0.000137, +0.000209] | +0.000184 | −0.000020 | −0.001261 | +0.001345 | 2/3 |
| Ref. | retail α RF | 0.000968 | — | — | — | — | — | — |

² Not confirmed superiority: the interval includes 2023–24, which were used to select the third voter; on 2025 alone it is [−0.000020, +0.000423]; and it is not adjusted for the many methods compared.
³ Picked as the top three on this same CV, so optimistically biased.

- The bear alert is known before prediction (TAIEX up to t−1); the market's up/down direction is only known afterwards.
- No method clearly beats RF on both market-up and market-down days.
