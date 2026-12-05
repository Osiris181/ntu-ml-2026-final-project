# 龔建瑄 — Random Forest track (status: 2026-12-05)

The primary method is **Random Forest** (Breiman, 2001, *Machine Learning* 45:5–32; scikit-learn). It averages many independent bootstrapped trees, unlike the XGBoost track, which fits trees sequentially to residuals.

**Current conclusions**
- **Official Phase 2 uploads:** retail α RF (natural).
- **Recommended switch: gate_shrink**, the same model with a higher buy threshold on bear-alert days.
- **Neither result complies with the team protocol:** institutional data at t−1 and daily retraining, see [findings for the team](docs/findings_for_team.md) §2.

| Looking for | File |
|---|---|
| Full specifications of the 4 main lines and the daily commands | [`docs/methods.md`](docs/methods.md) |
| **For teammates: the one-row lag in global_data.csv, protocol deviations, merge guide** | [`docs/findings_for_team.md`](docs/findings_for_team.md) |
| One-line conclusion for every folder from e1 to Stage 12 | [`docs/stage_index.md`](docs/stage_index.md) |
| Full 12/05 ranking tables | [`results_summary/ranking_1205.md`](results_summary/ranking_1205.md) |
| Result summaries small enough for GitHub | [`results_summary/`](results_summary/README.md) (Chinese) |
| External data sources and SHA-256 hashes | [`data_manifests/`](data_manifests/README.md) (Chinese) |

## 1. Rankings (12/05)

### 1a. Phase 2 window replay, 11/16–12/04 (15 trading days, retrained daily up to t−1)

| Rank | Method | 15-day total | 9 market-down days | 6 market-up days |
|---:|---|---:|---:|---:|
| — | All zeros (reference only) | +0.1423 | +0.2139 | −0.0716 |
| 1 | rf_0005 | +0.1262 | +0.1698 | −0.0437 |
| 2 | **gate_shrink** | **+0.1191**¹ | +0.1626 | −0.0434 |
| 3 | **retail α RF (official uploads)** | **+0.0769** | +0.1040 | −0.0272 |
| 4 | diverse_vote | +0.0335 | +0.0532 | −0.0197 |
| 5 | cluster_lgbm | +0.0261 | +0.0442 | −0.0180 |
| 6 | A2_ema | +0.0249 | +0.0418 | −0.0170 |
| 7 | top3_vote | +0.0202 | +0.0365 | −0.0163 |
| 8 | A2_gap | +0.0126 | +0.0324 | −0.0198 |

¹ Whether 12/04 was a bear-alert day depends on the 12/03 TAIEX bar, and `taiex.csv` only extends to 12/01. If the alert fired, the total is +0.1208.

- The market fell more than it rose in this period, so buying less scored higher; even all zeros scores +0.14.
- 15 days are very noisy. **This table is not used for model selection.**

### 1b. 2023–2025 CV (purged, top 10, mean daily difference vs RF)

| Rank | Method | CV | Bear-alert days | Non-alert days | Market-up days | Market-down days | Years beating RF |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | diverse_vote | 0.001109 | +0.000242 | +0.000101 | +0.000518 | −0.000237 | 3/3 |
| 2 | top3_vote | 0.001104 | +0.000262 | +0.000085 | +0.000691 | −0.000423 | 3/3 |
| 3 | cluster_lgbm | 0.001087 | +0.000295 | +0.000048 | +0.000575 | −0.000340 | 3/3 |
| 4 | A2_gap | 0.001066 | +0.000193 | +0.000060 | +0.000682 | −0.000490 | 3/3 |
| 5 | A2_ema | 0.001063 | +0.000259 | +0.000029 | +0.000638 | −0.000451 | 2/3 |
| 6 | lgbm_b | 0.001055 | +0.000271 | +0.000013 | +0.000572 | −0.000401 | 3/3 |
| 7 | rf_0005 | 0.001054 | +0.000138 | +0.000065 | **−0.001109** | +0.001288 | 3/3 |
| 8 | B2_drift | 0.001013 | +0.000192 | −0.000013 | −0.001230 | +0.001328 | 2/3 |
| 9 | **gate_shrink** | 0.001011 | +0.000149 | 0 (identical to RF) | −0.000398 | +0.000486 | 3/3 |
| 10 | B2_three | 0.001006 | +0.000184 | −0.000020 | −0.001261 | +0.001345 | 2/3 |
| Ref. | retail α RF | 0.000968 | — | — | — | — | — |

- Day counts: 207 bear-alert days and 517 non-alert days; 363 market-up days and 361 market-down days.
- The bear alert is known at prediction time (it uses the TAIEX up to t−1); whether the market rose or fell is only known afterwards.
- **Only diverse_vote has a paired 95% confidence interval vs RF with a lower bound above zero** ([+0.000033, +0.000250]). It includes the years used to select its third voter, is [−0.000020, +0.000423] on 2025 alone, and is not adjusted for multiple comparisons. The other nine lower bounds are all ≤ 0.
- top3_vote was picked on the same CV, so it is optimistically biased.
- Reproduce with `.venv/bin/python -m members.jianxuan.shadow.ranking_1205`; data in [`results_summary/ranking_1205/`](results_summary/ranking_1205/).

## 2. Conclusions of the 4 main lines

1. **Baseline, retail α RF (natural):** the target is stock-level α (de-meaned by the same-day average), with about 41 features (F0 without the market-wide fields, plus candlestick, price-volume and FinMind retail-positioning features); predict 1 if the 5-seed mean α > 0. CV 0.000968, 15-day window +0.0769.
2. **Recommended, gate_shrink:** the same α, but when the previous day's TAIEX raises a bear alert, predict 1 only if α > 0.0005, with at least 3 longs per day. CV 0.001011 (beats RF in 3/3 years and 13/15 seed×year cells), window +0.1191, identical to the baseline on non-alert days.
3. **Best CV, diverse_vote:** majority vote of cluster_lgbm, RF and A2_gap. CV 0.001109; beats RF on both bear-alert and non-alert days but loses on market-down days; window +0.0335.
4. **Negative results:**
   - **rf_0005** is an unconditional short bias: 0.0011 per day behind on market-up days.
   - **Round 1 A_ridge** gets its positive value from market timing, with negative stock selection; B1–B4 are all negative.
   - **Stage 12:** signal decay in the 12B overseas-exposure features; 12C failed the screen; 12D is collinear with existing chip features.
   - **Score decomposition** shows that most "improvement" differences come from net long/short exposure rather than stock selection.

## 3. Why gate_shrink

- **Smallest change:** same model, same data, only one pre-registered rule added at the last step ([pre-registration](shadow/PREREG.md) (Chinese)). It is identical to the baseline on non-alert days, so any divergence is confined to alert days.
- **CV and window agree:** ahead in all three years, stable across seeds, and 0.042 ahead in the window.
- **Not diverse_vote:** three models must be retrained daily; it loses to RF on down days, which dominate the current period, and is 0.043 behind in the window; its CV advantage is not confirmed (see 1b).
- **Not rf_0005:** it is short-biased every day and would clearly lag on a rebound.
- **Limitation:** the paired 95% confidence interval vs RF is [−0.000047, +0.000133]. It is a robust small improvement, not a proven win.

Daily run: [`shadow/daily/gate_shrink_daily.py`](shadow/daily/gate_shrink_daily.py); commands in [`docs/methods.md`](docs/methods.md) §2.

## 4. Future directions (each needs a new pre-registration first)

- **TAIEX futures (TX) night session as the market gate,** replacing the bear alert based on the t−1 TAIEX. The date stamp of FinMind night-session rows (start date or end date) must be confirmed first, then tested on 2021–22. **This has not been tested.**
- **Compare RF, CatBoost and TabM on BASE only:** the report needs at least 4 methods. This requires a new multiple-comparison family and cannot reuse Stage 12's 12E.
- **Rerun E1 after fixing the global_data lag:** a team decision, since it changes everyone's E1.
- **Report:** use the market timing vs. stock selection decomposition to explain where each method's differences come from.

## 5. Changes to the original project and merge guide

This PR changes only `members/jianxuan/`, plus:
- `.gitignore`: adds ignore rules only;
- `pyproject.toml`: adds `scikit-learn` to the main dependencies and an optional extra `jianxuan`;
- `uv.lock`: adds packages only; existing versions are unchanged;
- 8 `tests/test_jianxuan_*.py` files.

Nothing in `shared/`, `AGENTS.md`, `context/`, `submissions/`, `data/` or any teammate's folder was changed. Item-by-item notes are in [`docs/findings_for_team.md`](docs/findings_for_team.md) §3.

```bash
uv sync --extra jianxuan                                      # Stage 9+ code needs lightgbm and other packages
uv run python -m unittest discover -s tests -p "test_jianxuan_*.py"
```

Local-only data (FinMind cache, `data_new/`, `results/`) is not in the repository. See [`data_manifests/README.md`](data_manifests/README.md) (Chinese) for how to obtain it again.

## 6. Layout

```
members/jianxuan/
├── README.md               ← this page
├── docs/                   ← methods, findings_for_team, stage_index, archive/
├── results_summary/        ← lightweight summaries copied from results/ (about 250 KB)
├── data_manifests/         ← external-data manifests and taiex.csv
├── shadow/                 ← since 12/01: shadow ledger, Round 1, Stage 12, votes/, daily/, ranking_1205.py
├── final/                  ← frozen regressor / alpha top_half pipelines (holdout.py not executed)
├── daily/  stage0/ … stage11/  e1/ … e7/  phase1/   ← historical experiments, left in place
```

### E1 (protocol-compliant baseline, 11/12)

[`e1/train_e1.py`](e1/train_e1.py): `RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features="sqrt")`, shared F0 and preprocessing, three folds and five seeds, `p_up > 0.5`. CV **0.00032870** (seed standard deviation 0.00002405); the model predicts "up" for only 4–7% of rows. The path from E2 to E7 is in [`docs/stage_index.md`](docs/stage_index.md).

```bash
uv run python -m shared.features --data-dir data --output data/processed/f0.csv   # if f0.csv is absent
uv run python -m members.jianxuan.e1.train_e1
```
