# Intraday Direction Prediction for Taiwanese Stocks

This repository supports the Fall 2026 NTU Machine Learning final project. The task is to predict whether each of 50 Taiwanese stocks will finish a trading day above its adjusted opening price. The repository contains shared experiment infrastructure and four member workspaces.

The [team workflow guide](context/README.md) explains how members use the current pipeline. The [v1.2 protocol revision](context/protocol-v1.2.md) records the required five-seed E1 rule; the [v1.1 protocol record](context/protocol-v1.1.md) preserves the original decisions and course requirements. The official [project specification](final_project.pdf) takes precedence.

## Setup and local checks

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) first. The official standalone installer commands are:

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal if `uv` is not immediately on your `PATH`, then run these commands from the repository root:

```text
uv --version
uv sync
uv run python -m unittest discover -s tests -v
```

`uv sync` installs the dependencies declared in `pyproject.toml` into the project environment and creates `uv.lock` when needed. The project requires Python 3.11 or newer.

The [XGBoost E1 runner](members/zhenci/README.md) has its own usage instructions.

## Prediction task and score

One sample is a `(stock_id, date)` pair. The label is `1` when adjusted close exceeds adjusted open; otherwise it is `0`, including no change.

```text
r = (adjusted_close - adjusted_open) / adjusted_open
official_score = mean((2 × predicted_y - 1) × r)
```

The mean covers the required target stock/date predictions. Higher scores are better. Accuracy is a secondary diagnostic; configuration selection uses the official score.

The [report](NTU-ML-Report-Tabular.tex) compares local replays using the mean daily score in decimal form. With 50 stocks each day, the Phase 1 mean over 84 days equals the score across all 4,200 predictions. For Phase 2, the report averages 29 daily scores. The [competition rules](final_project.pdf) count the team's highest-scoring Phase 1 upload and sum the scores of the last valid submission for each Phase 2 competition day.

The report's Official Competition Results subsection uses the team-reported ranks and Phase 1 upload score. The [Stage 8 replay](members/jianxuan/stage8/README.md) reports 0.002373 as the highest single-seed score for the retail Random Forest with daily top-half ranking. The [seed-256 script](members/jianxuan/stage11/zero/nov29.py) records the corresponding local setup. To include the leaderboard screenshots, place `phase1_ranking.png` and `phase_2.png` beside the LaTeX file. Each figure appears when its image is available.

The historical and phase tables compare L1-A, L1-B and L2-B, L3-A and L3-B, A1 and R3, XGBoost E1 and E3, and EN1. The phase table also includes the always-down benchmark. It rounds **mean_score** in the [shared-feature results](results/report_f0_comparison.csv) and **日均分** (daily mean) for A1 and R3 in the [Random Forest results](members/jianxuan/RF_team/RF_team/02_三方法成績.csv) to six decimal places.

The historical table uses equally weighted 2023–2025 validation means from the [shared models](members/zhenci/ridge_regression/l3/outputs/equal_year_scores.csv), [ensemble](members/zhenci/ensemble/en1/local/study/historical_mean_scores.csv) and [shared Random Forest experiments](members/jianxuan/e4/README.md). RF E1, E2 and E4 appear only in the historical table. Their scores average five seeds. A1 and R3 average continuous predictions across seeds before applying their decision rules and use the daily mean over 940 trading days in 2022–2025.

The conclusion recommends A1 based on its positive scores in both local replays and its simpler daily decision rule. The [RF research notes](members/jianxuan/RF_team/RF_team/01_RF研究筆記.md) document the phase replays and the separate R3 ranking test. The [retail feature comparison](members/jianxuan/stage8/README.md) held daily top-half ranking fixed.

The report's deep learning paragraph uses the [E12 LSTM experiment](members/zhenci/lstm/e12/E12_report.md) for the three validation folds, loss curves and paired comparison with XGBoost E3. The Transformer attempt is described in Group Contribution.

Keep [egbib.bib](egbib.bib) beside the LaTeX report for BibTeX. It includes the algorithm papers, scikit-learn and the two FinMind datasets. For an existing Overleaf project, merge the entries by citation key.

Both results tables display scores to six decimal places. The phase table uses the same precision for accuracy and F1, both expressed as proportions. Divide the shared comparison CSV's accuracy percentage by 100. The RF file gives accuracy as a proportion. To recover the mean return on stock-days predicted up, subtract the always-down score from the model score and divide by twice the fraction of up predictions. Use the unrounded values from the CSV.

For up-class F1, pool all 4,200 stock-days in Phase 1 and all 1,450 in Phase 2 separately. Recover the number of actual rises from the always-down error rate. Multiply the predicted-up rate and accuracy by the phase's stock-day count to obtain predicted rises and correct predictions, rounding to whole counts. For RF, multiply the mean daily number of predicted rises by 84 or 29 trading days. F1 equals one minus the number of incorrect predictions divided by the sum of actual and predicted rises.

The report's extended Random Forest table lists A1's 25 additional numerical inputs, R3's five ranking features and G1's stock and market inputs. The [RF research notes](members/jianxuan/RF_team/RF_team/01_RF研究筆記.md) give the formulas in Section 6. The [feature builder](members/jianxuan/RF_team/RF_team/03_重現/features.py) computes the inputs and the [replay code](members/jianxuan/RF_team/RF_team/03_重現/rebuild.py) selects the columns for each model.

To reproduce the ranking comparison, use the phase arrays in [RF_scores.npz](members/jianxuan/RF_team/RF_team/03_重現/RF_scores.npz). A1 predicts up above 0.0005. R3 selects the same number of stocks each day by descending ranking score, breaking ties by ascending stock ID. Compare the mean adjusted intraday returns on stock-days selected only by R3 with those selected only by A1. Count daily wins using the unrounded daily scores. The [XGBoost threshold comparison](members/zhenci/xgboost/diagnostics/e1_e3_gap_report.md) records the 254 changed predictions in Phase 1.

The report's Other Approaches subsection draws on the [retrospective disclosure experiment](members/zhenci/external_information/midnight/n2_mops/outputs/N2_MOPS_RETROSPECTIVE_REPORT.md), [classifier audit](members/zhenci/external_information/midnight/n2_mops/outputs/NLP_MODEL_AND_TEMPORAL_AUDIT.md), and [news coverage assessment](members/zhenci/external_information/market_news/outputs/N3_N4_EXPERIMENT_REPORT.md). The classifier was [bardsai/finance-sentiment-zh-base](https://huggingface.co/bardsai/finance-sentiment-zh-base). The [XGBoost E18 results](members/zhenci/xgboost/e18/E18_report.md) and [Stage 10 LightGBM comparison](members/jianxuan/stage10/README.md) use their own matched historical controls.

## Data and information cutoff

The supplied data contains 100 stock CSV files with 161,746 stock/date observations from 2020-01-02 through 2026-08-31, a global-market CSV, and `data/info.json`. The metadata identifies all 100 supplied stocks (`Top100@Y`) and the 50 targets (`Top50@Y`). The shared loader validates the source schemas, dates, binary labels, and unique stock/date keys.

The team's prediction cutoff is **strictly before 09:00 Asia/Taipei on the prediction date**. The shared F0 builder enforces conservative, fixed historical date lags. Target-day prices, volume, indicators, labels, and realized returns are excluded from its output.

### Data quality and timing assumptions

The raw CSVs have observation dates, **not externally verified publication timestamps**. The team has therefore adopted one central rule for all four approaches: use the previous completed stock trading session (`t-1`) for price, trading activity, and supplied technical indicators; use `t-2` for institutional values and the volume denominators in their ratios; use each global series' latest nonmissing observation dated strictly before the prediction date, only if it is at most **five calendar days** old. Missing or stale feature values remain `NaN` for the existing fold-fitted preprocessing. This date policy is a conservative assumption, **not proof that every value was public before 09:00**.

The stock CSVs already contain RSI, SMA, MACD, ATR, and Bollinger Band values, which F0 uses directly. Their calculation settings are undocumented, so reproducing them consistently for new data remains unresolved. Actual publication delays for stock, institutional, technical, and global fields also remain unverified. The competition is not assumed to supply updated market data automatically.

## Shared F0 baseline

The controlled E1 comparison uses the same **21 logical features** for every approach. Stock prices in these formulas are adjusted. `t-1` and `t-2` refer to prior completed sessions **for that stock**; a 20-session window contains `t-20` through `t-1`, inclusive. “Latest” global values follow the date and five-day rule in the data-quality section.

| Group | Feature | Definition |
|---|---|---|
| Price | `intraday_return_1d` | `close[t-1] / open[t-1] - 1` |
| Price | `daily_return_1d` | `close[t-1] / close[t-2] - 1` |
| Price | `momentum_5d` | `close[t-1] / close[t-6] - 1` |
| Price | `price_range_1d` | `(high[t-1] - low[t-1]) / close[t-1]` |
| Trading | `relative_volume_20d` | `volume[t-1] / mean(volume[t-20:t-1])` |
| Trading | `relative_amount_20d` | `amount[t-1] / mean(amount[t-20:t-1])` |
| Trading | `trade_size_ratio_20d` | `(volume / trade_count)[t-1] / mean((volume / trade_count)[t-20:t-1])` |
| Institutional | `foreign_ownership` | `foreign_ownership_percent[t-2] / 100` |
| Institutional | `foreign_net_buy_ratio` | `foreign_net_buy_shares[t-2] / volume[t-2]` |
| Institutional | `trust_net_buy_ratio` | `trust_net_buy_shares[t-2] / volume[t-2]` |
| Technical | `rsi_normalized` | `RSI[t-1] / 100` |
| Technical | `sma_distance` | `close[t-1] / SMA[t-1] - 1` |
| Technical | `macd_normalized` | `MACD[t-1] / close[t-1]` |
| Technical | `atr_normalized` | `ATR[t-1] / close[t-1]` |
| Technical | `bb_width` | `(BBANDS_upper[t-1] - BBANDS_lower[t-1]) / BBANDS_mid[t-1]` |
| Global | `vix_normalized` | `latest_eligible(^VIX) / 100` |
| Global | `nasdaq_return` | `latest_eligible(^IXIC) / preceding_observed(^IXIC) - 1` |
| Global | `sp500_return` | `latest_eligible(^GSPC) / preceding_observed(^GSPC) - 1` |
| Global | `taiex_return` | `latest_eligible(^TWII) / preceding_observed(^TWII) - 1` |
| Context | `stock_id` | Categorical stock identifier |
| Context | `day_of_week` | Categorical prediction-date weekday |

These are 21 logical inputs, not 21 final numeric columns: one-hot encoding expands the two categorical fields. E1 adds no raw price or volume levels as predictors.

### Reusable shared F0 dataset

`shared/features.py` applies these rules once for all 100 stocks. The generated `data/processed/f0.csv` has **161,746 rows** and 22 columns: `stock_id`, `date`, and the other 20 F0 fields. It preserves rows with missing history or stale global values; it contains no `y` or target-day OHLC columns. Members load it directly with `load_f0_dataset`, then use the existing chronological fold keys to select rows. Training labels and evaluation prices come separately from the unchanged raw market data.

```text
uv run python -m shared.features --data-dir data --output data/processed/f0.csv
```

```python
from shared.features import load_f0_dataset

f0 = load_f0_dataset("data/processed/f0.csv")
```

The generated CSV is rebuildable and gitignored. Fit the existing `BaselinePreprocessor` only on each fold's training rows; do not impute or scale the shared dataset before splitting.

## Model comparison and evaluation

The project compares **four meaningfully different ML approaches** on common target keys. Each approach has two experiment settings:

- **E1, controlled baseline:** shared F0 inputs, preprocessing, folds, and scorer.
- **E2, optimized approach:** the approach owner may change features, preprocessing, and tuning while preserving the same information cutoff, evaluation keys, folds, and scorer.

The shared E1 preprocessing converts infinite numeric values to missing, imputes numeric fields with training-fold medians, and standardizes using training-fold means and population standard deviations. Missing categorical feature values become `Unknown`; one-hot categories are learned from the training fold. Unseen evaluation categories are handled deterministically. An all-missing numeric training feature raises an error. E1 has no default clipping, winsorization, or feature selection.

The team workflow runs **E1 first** for each approach. After choosing an E1 configuration by the shared validation score, each member prepares a Phase 1 baseline submission from a refitted E1 model when all required input dates and template keys are available. E2 development and comparison with that approach's E1 baseline follow. A baseline submission is an early checkpoint; final model selection still uses the shared validation protocol and the reserved holdout, not submission feedback.

Training uses all 100 supplied stocks. Validation and final testing use only the 50 targets. Every approach must predict the same target stock/date rows. Preprocessing is fitted separately for each training window.

| Run | Training dates | Evaluation dates |
|---|---|---|
| Fold 1 | 2020–2022 | 2023 |
| Fold 2 | 2020–2023 | 2024 |
| Fold 3 | 2020–2024 | 2025 |
| Independent holdout | 2020–2025 | 2026-01-01 through 2026-05-31 |

Windows are intersected with trading rows present in the data. E1 requires seeds **42, 64, 128, 256, and 512** on each fold. For each seed, the three yearly official scores are weighted equally; configuration selection uses the mean of those five seed-level CV scores. Save all 15 fold scores and report the mean and standard deviation across seeds. The Jan–May 2026 holdout is reserved for evaluation after choices are frozen.

## Phase 2 frozen-model strategy

This is the team's **agreed deployment strategy**, not an implemented training or daily inference workflow.

1. **Train and select:** run the existing three expanding validation folds for all five required E1 seeds. Compare configurations by the mean of the five seed-level CV official scores, with model-specific search methods and budgets chosen by each member. Keep the Jan–May 2026 holdout isolated and evaluate it only after the configuration is fixed.
2. **Refit and freeze:** retrain the chosen configuration on the agreed eligible historical training data. Save the trained model, its fitted preprocessing pipeline, the exact F0 feature definitions and order, and its binary prediction threshold or decision rule. The eligible deployment-refit window, final seed or ensemble policy, and artifact format still need a team decision; do not infer them from the current CSV end date.
3. **Run daily inference:** obtain newly available historical market inputs, build the same 21 F0 fields under the shared lag and cutoff rules, apply the **frozen** preprocessing pipeline, and run the **frozen** model and threshold to produce 50 binary predictions. Export them with that day's actual official Phase 2 submission template.

Daily updates change **input feature values only**. They do not refit preprocessing, change model parameters or threshold, or trigger tuning. Live input acquisition and validation remain implementation tasks; see the data-quality section for unresolved timing and indicator assumptions.

Phase 2 inference is defined around F0. If the best validation configuration is an E2 pipeline that requires additional features, the team must resolve its deployment compatibility before freezing an artifact; feature inputs cannot be silently removed.

## Submission file format

The supplied `sample_submission.csv` is the Phase 1 template: 50 `id` rows and 84 date columns, for 4,200 binary predictions. `shared/submission.py` accepts long-form model output with `stock_id`, `date`, and `predicted_y`, then writes the template's exact stock order and date headers. It rejects missing, extra, duplicate, or nonbinary predictions. The same utility reads a future phase/session template directly; it does not invent that template's dates or order. No prediction file has been generated from a trained model yet.

## Repository map

| Path | Contents |
|---|---|
| `data/market/`, `data/global/`, `data/info.json` | Supplied historical inputs and stock lists |
| `shared/data_loader.py`, `shared/features.py` | Input validation and centralized, conservative F0 construction |
| `shared/splits.py`, `configs/protocol.json` | Chronological folds and required E1 seeds |
| `shared/preprocessing.py` | Shared E1 preprocessing |
| `shared/evaluation.py` | Prediction-key checks, official score, accuracy, and CV score |
| `shared/submission.py`, `sample_submission.csv` | Validated template-based submission export and the supplied Phase 1 template |
| `members/` | Four personal experiment directories; the XGBoost E1 runner is in `members/zhenci/` |
| `tests/` | Shared integrity, feature, split, preprocessing, and scoring tests |

The shared F0 CSV has been generated from the supplied historical data. Its lag rules are consistent across members; the data-quality assumptions above remain unverified externally.
