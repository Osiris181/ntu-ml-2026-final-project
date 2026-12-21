# Stage 9: the "untried directions" of [IMPROVEMENT_BRIEF_zh.md §8](../docs/archive/IMPROVEMENT_BRIEF_zh.md)

Base = deployed daily model (Stage 8-A): alpha forest, institutional t-1, + margin/day-trade, natural rule.
NOT protocol-compliant (same as the deployed model). Every row changes one thing against that base.

Scripts:
- `fetch_extra.py` (revenue, stock futures)
- `fetch_gdelt.py` (not completed: GDELT rate limit)
- `update_finmind.py` (incremental FinMind update)
- `common9.py` (feature groups, specs, CV runner)
- `s9_cv.py` (per-row CV scores → `results/jianxuan_stage9_cv_v1/preds/`)
- `s9_eval.py` (rules, ensembles, regime, Keep/Drop → `cv_table.csv`, `summary.json`, `regime_daily.csv`)
- `s9_live.py` (train to 2026-08-31, score 9/1..11/18 → `results/jianxuan_stage9_live_v1/live_table.csv`)

Pipeline checks:
- CV base reproduces the Stage 8-D base (`check_base`).
- Live base reproduces the Stage 8 live "8 + 融資融券/當沖 [α 法人 t-1]" (max |diff| 3.5e-18).
- New futures and vol features do not change when day-t prices are perturbed.

Live note: rows trained after 11/19 was added score 53 sessions while base has 52. Use the "diff vs base"
column, which only counts the common 52 sessions.

## Results (natural rule unless noted; CV reference 3-year mean 0.000933, live total 0.1908)

| Direction | Variant | CV diff | Wins / 15 | Live diff (SE) |
|---|---|---:|---:|---:|
| Feature-set models | + Wyckoff | +0.000043 | 12 Keep | **+0.0117 (0.0080)** |
| Ensemble | base and + Wyckoff averaged | +0.000035 | 14 Keep | +0.0098 (0.0049) |
| Feature-set models | + sbl + Wyckoff | +0.000068 | 12 Keep | not rerun (Stage 8 live: below + Wyckoff) |
| Other learners | LightGBM a (31 leaves) | **+0.000121** | 14 Keep | **−0.0523 (0.0299)** |
| Other learners | LightGBM b (7 leaves) | +0.000101 | 13 Keep | −0.0148 (0.0299) |
| Ensemble | base and LightGBM a averaged | +0.000116 | 15 Keep | −0.0206 (0.0202) |
| Other learners | CatBoost | +0.000061 | 10 Keep | −0.0299 (0.0223) |
| Hyperparameters | leaf 50, max_features 0.2 | +0.000067 | 11 Keep | −0.0118 (0.0152) |
| Hyperparameters | leaf 100, max_features 0.2 | +0.000030 | 10 Keep | −0.0015 (0.0130) |
| Hyperparameters | other leaf (25/50/200/400 × sqrt/0.2), max_samples 0.3 | −0.000061 .. +0.000049 | Drop | — |
| Free data | stock futures day session (OI, volume, basis change) | +0.000021 | 10 Keep | — |
| Free data | monthly revenue | +0.000005 | Drop | — |
| Volatility / tail | vol features (rank ATR, ATR vs 60d, gap) | −0.000015 | Drop | — |
| Volatility / tail | clip ±0.02 / ±0.08 | −0.000006 / −0.000037 | Drop | — |
| Volatility / tail | vol-normalized target | −0.000066 | Drop | — |
| Volatility / tail | inverse-ATR sample weights | −0.000020 | Drop | — |

Decision rules on base scores (CV diff / live diff):

| Rule | CV diff | Live diff |
|---|---:|---:|
| top_half | +0.000043 (Drop: 2023 down) | −0.0560 |
| threshold 0.00025 | +0.000042, Keep | −0.0019 |
| threshold 0.0005 | +0.000052, Keep | −0.0165 |
| cap25 | +0.000061 (Drop) | −0.0338 |
| volatility-neutral top_half | −0.000269 | −0.1156 |
| volatility-neutral natural | −0.000274 | −0.0627 |
| high-ATR forced 0 / 1 | −0.000058 / −0.000330 | −0.0006 / −0.0288 |
| large-gap forced 0 | −0.000076 | −0.0235 |
| top_k (k = 10..40), other thresholds, count clips, blend | below or ≈ natural | below natural |

Regime (natural minus top_half per day, CV years): Spearman correlation with information known before 09:00 is
|ρ| ≤ 0.05 for:

- natural count
- mean score
- TAIEX, S&P 500 and market return t-1
- VIX

The correlation with the SAME day's market return is 0.59. Which rule wins is not predictable before the open.

Not testable:

- Stock-futures night session: FinMind has after-market data for only 1-2 of the 100 stocks, and only from 2024.
- GDELT: the API answered 429 to the fetch script. Not worked around; rerun `fetch_gdelt.py` later.

The `max_features=0.4` grid (5 specs) was skipped for time; run
`s9_cv --specs rf_l25_f04 rf_l50_f04 rf_l100_f04 rf_l200_f04 rf_l400_f04`, then `s9_eval`.

## Reading

Only "+ Wyckoff" (and its average with base) beats the deployed model on both CV and the live period. The live
margin is about 1.5 SE, or 2 SE for the average.

The largest CV gains (LightGBM, CatBoost, tuned max_features) all lose on the live period. This is consistent
with selection on 2023-2025 not carrying over. Many rows were compared, so CV margins of ~0.00005 are within
selection noise.

Removing or neutralizing the volatility tilt always hurts: the tilt is a main source of score.
