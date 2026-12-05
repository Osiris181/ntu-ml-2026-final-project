# Stage 1: target and data cleaning (started 2026-11-15)

Rules for every experiment here:
- One change against a named previous best; same folds, seeds, features, forest parameters and `top_half` rule unless the change says otherwise.
- **Keep** only if all three hold (fixed in [`common.py`](common.py) before running): higher 3-year mean; at least 10 wins out of the 15 paired seed×fold scores; no year more than 0.00005 below the previous best. Otherwise **Drop**.
- The Jan–May 2026 holdout is never read.

## 1-0. Bug fix: placeholder day 2026-10-23 (no CV effect)

In `updated_data_7_Nov`, every column of all 100 stocks is −1 on 2026-10-23, and `^TWII` / `TX_OI` are −1 in the global file (Stage 0).

- **Change:** `final/features.py::clean_update`, used only by `prediction_features`.
  - A stock row whose values are all −1 is removed, so the session is skipped like a trading halt.
  - A non-positive price index (`^VIX`, `^IXIC`, `^GSPC`, `^TWII`, `^KS11`) becomes missing; the shared strict-prior rule then uses the previous observation.
  - Any other non-positive price or volume raises an error.
- **Not changed:** training data (2020–2025 has no such rows), the shared loaders, the raw files.
- **Artifacts:** re-saved to `results/jianxuan_rf_final_artifact_v3/` because `predict.py` checks the hash of `final/features.py`.

**Verified:**
- Forests: v3 predictions equal v2 on random inputs (difference ≤ 2e−18); `preprocessor.json` identical.
- Phase 1 files from v3 are byte-identical to the existing `submissions/jianxuan_rf_final_{regressor,alpha}_phase1.csv`.
- Features for 2026-10-27 to 2026-11-09 are in normal ranges (`dist_20d_low` 0.00–0.44, was about −500); all 100 stocks have a row on each date.
- Not known: whether 2026-10-23 was a real session. If it was, features for 10/27 use 10/22 as "t−1", which is one session stale but not wrong.

The shared `shared/updated_features.py` still keeps the −1 rows (team decision).

## 1-1. Volatility-scaled target: **Drop**

[`s1_1_vol_target.py`](s1_1_vol_target.py) → `results/jianxuan_stage1_1_v1/` (about 6 min).

- **Hypothesis:** the plain-return target is dominated by volatile stocks, so the forest mostly learns "volatile stocks fall" and stock selection is diluted.
- **Change:** target = `r / atr_normalized` (clipped at the training 1st/99th percentiles); decision score = prediction × `atr_normalized`; then `top_half`.

| 實驗名稱 | 2023 | 2024 | 2025 | 3-Yr Mean | 3-Yr Std | Pred=1 Ratio | 決策 |
|---|---:|---:|---:|---:|---:|---:|---|
| All-0 | −0.000045 | +0.000338 | +0.000447 | +0.000247 | 0.000211 | 0.000 | baseline |
| All-1 | +0.000045 | −0.000338 | −0.000447 | −0.000247 | 0.000211 | 1.000 | baseline |
| `regressor__top_half` | +0.000442 | +0.000992 | +0.000921 | +0.000785 | 0.000244 | 0.500 | previous best |
| `vol_target__x_atr` | +0.000433 | +0.000961 | +0.000957 | +0.000784 | 0.000248 | 0.500 | **Drop** |
| `vol_target__raw_z` (diagnostic, same forests, no × ATR) | +0.000302 | +0.001017 | +0.000826 | +0.000715 | 0.000303 | 0.500 | diagnostic |

- **Paired vs previous best:** −0.000001, 8/15 wins, worst year −0.000031. No difference.
- **Share of 1-predictions by ATR quintile (quiet → volatile, seed 42):** 86%, 80%, 44%, 19%, 21%. The low-volatility tilt is unchanged.
- **Reading:** the tilt is not caused by the target's scale. Low-volatility stocks really do have higher intraday returns in this data, so any target that keeps the cross-sectional mean learns it. Rescaling the target is not a way to improve selection.
