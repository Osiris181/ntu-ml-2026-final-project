# Stage 7: live-period comparison (train through 2026-08-31, score 2026-09-01 .. 2026-11-17)

Script: `live_period.py` (`uv run python -m members.jianxuan.stage7.live_period --update-dir data_11_13`, about 45 min).
Outputs: `results/jianxuan_stage7_v1/` (`scores.csv.gz`, `predictions.csv.gz`, `live_period_table.csv`,
`live_period_totals.csv`, `summary.json`).

**This is a report, not a selection step.** The protocol forbids tuning from Phase 2 feedback. Training
through August also covers the Jan-May 2026 holdout rows, so this is not the holdout evaluation.

## Setup

- Training: all 100 stocks, 2020-01-02 .. 2026-08-31.
- Scoring: the 50 target stocks on 51 sessions (2026-09-01 .. 2026-11-17, 2,550 rows), from `data_11_13/`.
  The five all-(-1) placeholder days are excluded. Institutional values of the latest session (still -1, not
  yet published) are treated as missing. They do not enter any scored feature.
- Seeds 42, 64, 128, 256, 512, averaged. Rules: natural (prediction > 0, classifier p > 0.5) and `top_half`.
- Check: seed 42 `RF 迴歸 切一半` on 11/17 = -0.001881 and `RF α 切一半` = +0.003570. Both equal the
  frozen extended artifacts' leaderboard / recomputed scores.
- Not included: 2-1 (needs its own inner importance run), 鄭振慈's LSTM (needs torch), TSFM (`--with-tsfm`, not run).

## Result (total = sum of daily scores, as on the leaderboard; selected rows)

| Model / experiment | Rule | Total | Total without 11/16 | vs RF α top_half | SE of that difference |
|---|---|---:|---:|---:|---:|
| 5-D institutional t-1 [α] (not protocol) | natural | +0.1555 | +0.1210 | +0.0371 | 0.0366 |
| RF regressor (F0) | top_half | +0.1402 | +0.1278 | +0.0218 | 0.0256 |
| RF regressor (F0) | natural | +0.1355 | +0.0965 | +0.0171 | 0.0652 |
| RF α | natural | +0.1298 | +0.0980 | +0.0114 | 0.0321 |
| RF α (the α frozen config) | top_half | +0.1184 | +0.1087 | 0 | 0 |
| XGBoost E1 (鄭振慈) | natural | +0.0903 | +0.0596 | -0.0281 | 0.0557 |
| MLP (F0) | top_half | +0.0678 | +0.0569 | -0.0506 | 0.0353 |
| All-0 | fixed | +0.0488 | +0.0030 | -0.0696 | 0.0837 |
| All-1 | fixed | -0.0488 | -0.0030 | -0.1672 | 0.1194 |

The full table is in `live_period_totals.csv`.

Reading: all random-forest variants (F0 or α, any added feature set, either rule) land in a narrow band, +0.112 to
+0.156. They are well above All-0, MLP and XGBoost. No difference between forest variants exceeds about 1.2 standard
errors over 51 sessions. On 11/16 (TAIEX about -6%) the natural-rule models, which predict few ones, gained 0.03-0.04
in one day. Removing that day moves `RF 迴歸 切一半` to the top, so the ranking among forests is not stable.
