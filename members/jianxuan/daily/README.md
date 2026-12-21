# Daily retrain (chosen 2026-11-17, not protocol-compliant)

From 2026-11-18, 龔建瑄's daily submission is `daily_retrain.py`. It uses the α forest with institutional
fields at t-1 and the natural rule (1 if the 5-seed mean predicted excess return > 0). The model is retrained
every evening on all data through the latest session. The choice follows the Stage 7 live-period table
(`../stage7/README.md`), where this setup had the highest total (+0.1555 over 51 sessions). The margin over
the frozen α `top_half` is about one standard error.

Departures from `AGENTS.md`: institutional lag t-1 (locked t-2), daily retraining (locked frozen model), and
selection after seeing Phase 2 period results. The frozen `final/` pipelines and artifacts are unchanged.

## Every evening

1. After about 18:00, download the full update into `data_new/` (`market/` + `global/`). The previous
   session's institutional net buying must not be -1. The script stops if it is. Foreign ownership is
   published about a day later, so the script uses the t-2 value when t-1 is missing.
2. Run (about 3 min):

   ```text
   uv run python -m members.jianxuan.daily.daily_retrain --date <next trading day> --update-dir data_new \
       --output submissions/jianxuan_rf_daily_alpha_t1_<date>.csv
   ```

3. Check the header against the official template and upload before 09:00.

Outputs next to the CSV: `.scores.csv` (per-stock averaged score) and `.json` (training end, rows, number of ones).

## Check (2026-11-17)

- Data through 11/16 only, predicting 11/17: score +0.001062, 9 ones.
- The frozen files scored −0.001881 (regressor extended) and +0.003570 (α extended) on the same day.

## Phase 1 file with the same setup

`phase1_walkforward.py` writes `submissions/jianxuan_rf_daily_alpha_t1_phase1.csv` from the official
`sample_submission.csv`: 84 sessions × 50 stocks, about 10 min. The forests are retrained before each month on
data through the end of the previous month, so no prediction uses a label from its own month.

| File (all built without labels from the predicted period) | Score from supplied prices | Jun | Jul | Aug | Sep | Share of ones |
|---|---:|---:|---:|---:|---:|---:|
| daily α, institutional t-1, natural rule (this script) | +0.000544 | +0.00122 | +0.00080 | −0.00235 | +0.00259 | 0.353 |
| frozen `alpha__top_half` (trained to 2025-12-31) | +0.001487 | +0.00236 | +0.00149 | −0.00046 | +0.00261 | 0.500 |
| frozen `regressor__top_half` (trained to 2025-12-31) | +0.000869 | +0.00044 | +0.00142 | −0.00031 | +0.00195 | 0.500 |
| All-0 | −0.000204 | | | | | 0 |

The setup with the highest Stage 7 live total is the lowest of the three in the Phase 1 period, mostly because of August.
