# Findings for the team and merge guide (龔建瑄, 2026-12-05)

This document only describes things that have been verified. The numbers can be reproduced with the code in this directory or from `results_summary/`. Some linked reports are written in Chinese; they are marked "(Chinese)".

## 1. The US columns in `data/global/global_data.csv` are lagged by one row (affects everyone who uses the F0 global features)

**What happens:** in the `^VIX`, `^IXIC` and `^GSPC` columns, the row dated d holds the US close of the **previous row's date**, not the close of d. `^TWII` and `^KS11` hold same-date values and are not shifted.

**Evidence** (2020-01-03 to 2025-12-30, 1,355 rows; only data up to 2025-12-31 was read):

| Column | Matches the yfinance close of the **same date** | Matches the yfinance close of the **previous row's date** |
|---|---:|---:|
| `^GSPC` | 0 / 1,355 | **1,354 / 1,354** |
| `^IXIC` | 0 / 1,355 | **1,354 / 1,354** |
| `^VIX` | 6 / 1,355 (coincidentally equal values) | **1,354 / 1,354** |

- The reference is a static yfinance 1.8.0 cache; SHA-256 hashes are in [`../data_manifests/stage12_data_ext_manifest.csv`](../data_manifests/stage12_data_ext_manifest.csv).
- Independent cross-check: daily returns of the cached ^GSPC and a separately downloaded SPY series have a correlation of 0.9986 (`check_us_alignment` in `shadow/stage12/features_s12.py`).
- Of the 1,505 US trading sessions in the same period, **151 do not appear in the file at all**, mostly days when the Taiwan market was closed and the US market was open. The file has one row per Taiwan session, so no row carries those US sessions.

**Impact on F0**
- This is **not look-ahead bias**. F0 joins global data as "latest observation strictly before t", so the shift can only make the data older, never newer.
- However, F0's `vix_normalized`, `nasdaq_return` and `sp500_return` are **in fact one trading session staler than AGENTS.md describes**. For a prediction on day t, they use the US close of the t−2 session, not the session that closed overnight on t−1.
- `nasdaq_return` and `sp500_return` are ratios of adjacent rows, so over Taiwan holidays the intermediate US sessions are skipped and one "daily" return spans several US sessions.
- This may explain why the E1 global features rank high in impurity importance while most methods that add overnight US signals show no robust gain: the file does not actually contain "last night's US session".

**Recommendation**
- F0 is LOCKED. This PR **does not modify** `shared/` or any teammate's features; it only reports the issue. Whether to fix it is a team decision, because a fix changes everyone's E1 results.
- If you want last night's US session in your own E2, assign the value in row i to the date of row i−1 before aligning, or use your own static cache (this is what Stage 12 v2 does, see [`../shadow/stage12/PREREG_STAGE12_ALPHA_v2.md`](../shadow/stage12/PREREG_STAGE12_ALPHA_v2.md) (Chinese)).
- I did **not** check the global files in `data_new/` or `updated_data_*/`, so I cannot say whether they have the same problem.

## 2. Where my track deviates from the team protocol (disclosure)

| Deviation | What | Why I still do it |
|---|---|---|
| Institutional data at t−1 | The protocol uses t−2 for institutional fields; retail α RF uses t−1, falling back to t−2 when the ownership ratio is missing | Stage 5-D measured a CV gain with t−1 (α +0.000059, 12/15 wins), but the publication time has no external proof. **No retail α RF number is a result under the E1/E2 protocol**, and the report must say so |
| Daily retraining in Phase 2 | The protocol freezes the model and only updates inputs daily; since 11/18 I retrain every evening on all data up to t−1 | Based on the Stage 7 live-period table and the model-staleness measurement in Stage 5. This is a deployment choice, recorded in [`../daily/README.md`](../daily/README.md) |
| External data | FinMind margin trading, day trading and securities lending (free API, no token); yfinance US data; TWSE weighted index | All are public, reproducible sources. Raw caches are not pushed to GitHub, only manifests (see [`../data_manifests/`](../data_manifests/README.md) (Chinese)) |

## 3. Changes in this PR outside `members/jianxuan/`

| File | Change | Note for merging |
|---|---|---|
| `.gitignore` | Adds `.DS_Store` (11/16 commit), plus `data_finmind/`, `data_new/`, `CLAUDE.md`, `.agents/`, `Financial_Prediction_with_SDAI_Motivation.pdf` | Only adds ignore rules; no tracked file is affected |
| `pyproject.toml` | Adds `scikit-learn>=1.5,<2` to the main dependencies (11/16 commit); adds an optional extra `jianxuan` (lightgbm, catboost, scipy, matplotlib, requests, yfinance) | The only new main dependency is scikit-learn. `uv sync --extra jianxuan` is needed only to run my Stage 9+ code |
| `uv.lock` | Re-locked for the two changes above | No previously locked version changed; packages were only added. If you also changed dependencies and hit a conflict, rerun `uv lock` |
| `tests/test_jianxuan_*.py` | Adds 8 test files of my own | They import only `members.jianxuan` and `shared` |

Nothing in `shared/`, `AGENTS.md`, `context/`, `submissions/`, `data/` or any teammate's folder was modified.

## 4. Things you can reuse directly

- **Decomposition of the official score into market timing and stock selection:** `S = market return × net exposure + mean(d × (r − r̄))`. The identity holds day by day (difference from `shared.evaluation.evaluate_predictions` < 1e-17). It tells you whether a method's score comes from betting on market direction or from picking stocks. See [`../shadow/stage12/eval_core.py`](../shadow/stage12/eval_core.py).
- **Paired block bootstrap and multiple-comparison control:** within-year circular moving blocks (L=10, 10,000 resamples), Bonferroni, deflated Sharpe ratio (DSR), in the same file.
- **FinMind cache tool:** [`../shadow/finmind_cache.py`](../shadow/finmind_cache.py), a single cache directory with a manifest and SHA-256 written on every update.
- **A pitfall we hit:** changing only the seed of the same model gives a standard deviation of about 5e-5 in CV differences. Most "improvements" with a CV gain below 1e-4 are within noise.
