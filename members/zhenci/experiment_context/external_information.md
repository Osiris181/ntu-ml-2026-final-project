# External Information Research Track — News Sentiment and Overnight Futures

## 1. Research background

Our previous experiments investigated several machine learning approaches using the original F0 feature set, including XGBoost, Logistic Regression, return-weighted Logistic Regression, LSTM and Ridge Regression.

Relevant existing results include:

| Configuration | Historical mean official score | Phase 1 score |
|---|---:|---:|
| E1 XGBoost | 0.00058145 | -0.00031791 |
| E3 XGBoost | 0.00064050 | -0.00006194 |
| L1-A | 0.00047616 | -0.000119 |
| L1-B | 0.00048060 | +0.000304 |
| L2-A | 0.00054579 | Not evaluated |
| L2-B | 0.00054920 | +0.000659 |
| L3-B Ridge | Verify existing report | -0.000029 |

L2-B is currently our strongest individual Phase 1 configuration.

We hypothesize that the limitations of our existing models may partly originate from insufficient information rather than insufficient model complexity.

The new research direction is to incorporate:

1. Company-specific financial news.
2. Financial news sentiment extracted using a locally executed pretrained NLP model.
3. Overnight Taiwan index futures information.

Keep return-weighted Logistic Regression as the fixed underlying prediction model.

The research question is whether these additional information sources improve intraday stock direction prediction beyond the original F0 features.

## 2. Repository organization

Create an independent research directory:

`members/zhenci/external_information/`

Suggested organization:

```text
external_information/
    feasibility/
    data_acquisition/
    sentiment/
    feature_engineering/
    data/
        raw/
        processed/
        cache/
    n1/
    n2/
    m1/
    nm1/
    outputs/
```

Adapt the structure to existing repository conventions where appropriate.

Do not modify:

- Shared F0 implementation.
- Shared README.md.
- AGENTS.md.
- Existing XGBoost experiments.
- Existing L1, L2 or L3 implementations and artifacts.
- Other members' implementations.

Do not commit API credentials, large downloaded datasets or model weights to Git.

Preserve acquisition and preprocessing scripts so the datasets can be reconstructed.

## 3. Competition compliance

Inspect the original final project instructions before proceeding.

The competition allows publicly available features that can be reasonably reproduced. Private or paid features cannot be used unless shared with the whole class.

Requirements:

- Use only publicly accessible data sources and freely available model checkpoints for this experiment.
- Do not purchase datasets or subscribe to paid APIs.
- Do not use proprietary LLM APIs.
- Do not use ChatGPT or another hosted LLM to produce sentiment features.
- Do not bypass authentication, access restrictions or API quotas.
- Do not use future information.
- Do not infer hidden labels from competition submissions.
- Respect data-provider licensing and redistribution requirements.
- Document all external data sources and pretrained models.

Distinguish technical feasibility from competition eligibility.

If a resource presents unresolved eligibility, licensing or reproducibility concerns, document them and do not use it for an official submission until clarified.

## 4. Stage 0 — Feasibility investigation

Complete the feasibility investigation before downloading large datasets or training any stock prediction model.

Investigate the following resources:

### Primary news source

FinMind:

https://finmindtrade.com/

Documentation:

https://finmind.github.io/tutor/

Investigate the TaiwanStockNews dataset.

### Primary futures source

Taiwan Futures Exchange:

https://www.taifex.com.tw/

Investigate historical Taiwan index futures data, particularly overnight trading sessions.

### Alternative news source

GDELT:

https://www.gdeltproject.org/

Investigate this only as an alternative if FinMind historical acquisition is not feasible.

### Additional official source

Market Observation Post System:

https://mops.twse.com.tw/

Investigate historical material company announcements as another potential alternative to FinMind.

Do not introduce TWSE simulated matching data, additional derivatives features or other external information during this initial experiment.

## 5. FinMind feasibility audit

Inspect the official documentation and perform small, legitimate test requests.

Verify:

- Whether TaiwanStockNews is available under the free tier.
- Whether registration or an API token is required.
- Actual rate limits.
- Whether the API supports multiple stocks per request.
- Whether the API supports historical date ranges.
- Whether bulk historical downloads are available.
- Pagination behavior.
- Earliest available historical news date.
- Whether the news dataset covers both TWSE and TPEx stocks.
- Whether historical coverage is sufficiently consistent.
- Whether the returned timestamp represents publication, update or ingestion time.
- Timestamp timezone.
- Whether article headlines or descriptions may be retrospectively updated.
- Whether historical records can be reproduced.
- Terms concerning redistribution of raw and derived data.

Inspect the exact original 100-stock training universe and 50-stock evaluation universe.

Perform a small stratified coverage audit using representative stocks from different industries, exchanges and years.

Do not use the sample to select stocks based on their return performance.

Estimate:

- Number of required API requests.
- Approximate historical collection time.
- Expected storage requirements.
- Potential rate-limit bottlenecks.
- Daily Phase 2 acquisition requirements.

Do not automatically initiate hundreds of thousands of API requests.

If historical collection is impractical under free access, investigate official bulk-download alternatives, MOPS or GDELT before proceeding.

Do not silently substitute a different news source into the planned experiment.

## 6. TAIFEX feasibility audit

Investigate publicly downloadable Taiwan index futures historical data.

Prioritize the standard Taiwan Stock Exchange Capitalization Weighted Stock Index Futures contract, TX.

Verify:

- Historical coverage during 2020–2025.
- Availability during 2026.
- Availability of separate overnight session records.
- Whether annual or monthly bulk downloads exist.
- File formats and schemas.
- Contract identifiers.
- Trading dates and session identifiers.
- Contract expiration and rollover behavior.
- Holiday and weekend handling.
- Overnight session start and end timestamps.
- Actual publication and public availability times.

Distinguish:

1. The time when a trading session ends.
2. The time when the corresponding data becomes publicly accessible.

A session ending before 09:00 does not establish that its data file is available before 09:00.

Ensure the chosen data can be obtained before the prediction cutoff in both historical validation and prospective prediction.

Do not use the complete regular-session daily OHLC data of the prediction date.

Do not use daily summaries that combine overnight information with information generated after the stock market opens.

Investigate whether historical and prospective data can be obtained using equivalent methodologies.

Do not train a model using a futures feature whose availability at prediction time cannot be established.

## 7. Local financial sentiment model investigation

Identify suitable publicly downloadable pretrained sentiment classifiers.

Prioritize:

- Chinese financial sentiment classification.
- Support for Traditional Chinese financial text.
- BERT-base, RoBERTa-base or similarly sized architectures.
- Positive, negative and neutral output classes where available.
- Publicly accessible model weights.
- Clear model cards and training-data descriptions.
- Reproducible local inference.
- Appropriate licensing.

The available hardware includes an NVIDIA RTX 3050 with 4 GB VRAM.

The selected model should also support CPU inference so that other students and the graders can reproduce the experiment without specialized hardware.

For every candidate checkpoint, document:

- Model identifier.
- Repository URL.
- Exact model revision.
- License.
- Architecture.
- Parameter count.
- Supported languages.
- Sentiment label definitions.
- Pretraining and fine-tuning datasets.
- Training-data cutoff dates, where documented.
- Release date.
- Expected GPU memory requirements.
- Whether external services are required.

Do not assume that an English FinBERT checkpoint can correctly interpret Traditional Chinese.

Do not introduce a paid translation service.

If a model requires Traditional-to-Simplified Chinese conversion, document and evaluate the conversion procedure.

Do not select a checkpoint based on stock prediction leaderboard performance.

Select the sentiment classifier based on documented language suitability, financial specialization, reproducibility and a small text-only sanity evaluation.

## 8. Historical pretrained-model leakage

Investigate whether the sentiment model was pretrained or fine-tuned using information from or after the historical evaluation periods.

Prefer a checkpoint with a documented training-data cutoff predating the earliest validation period, 2023.

Distinguish:

- A checkpoint's public release date.
- The actual cutoff of its training data.

Do not assume that freezing a pretrained model removes historical look-ahead leakage.

If its training corpus contains future information relative to historical evaluation, or the cutoff cannot be verified, document this limitation explicitly.

Do not present potentially contaminated historical sentiment results as rigorous point-in-time evidence.

If necessary, separate sentiment feasibility research from clean historical validation and restrict unverified models to exploratory or properly prospective evaluation.

## 9. Sentiment inference configuration

After selecting an eligible checkpoint, implement local inference using an appropriate framework such as Hugging Face Transformers and PyTorch.

Suggested initial hardware configuration:

- CUDA when available.
- CPU fallback.
- FP32 precision initially.
- Batch size 8.
- Maximum sequence length 128 tokens for headlines.
- Model evaluation mode.
- Gradient calculation disabled.
- No model fine-tuning.

Benchmark actual inference throughput and peak VRAM usage before processing the complete dataset.

Pin:

- Model revision.
- Tokenizer revision.
- Package versions.
- Maximum sequence length.
- Text preprocessing.
- Sentiment label mapping.
- Inference precision.

Do not assume the model's label ordering.

Verify the mapping using the model configuration and representative text examples.

Use news headlines as the initial text input.

Descriptions or full articles should not be introduced as additional experimental variables unless explicitly justified later.

Cache the inference results so that each unique article only needs to be processed once.

Save:

- Article identifier.
- Text hash.
- Stock ID.
- Publication timestamp.
- Source.
- Model revision.
- Positive score.
- Neutral score.
- Negative score.
- Derived sentiment score.
- Inference status.

When the classifier has three sentiment outputs, calculate:

```python
sentiment_score = positive_score - negative_score
```

This produces a numerical score between -1 and +1.

Do not interpret this score as the probability that the stock will rise.

It represents the classifier's estimated textual sentiment.

## 10. Point-in-time information policy

All features must reflect information available before the relevant prediction deadline.

The Phase 2 submission deadline is 09:00 Asia/Taipei time.

Propose a fixed operational cutoff of 08:30 Asia/Taipei time, leaving sufficient time for data acquisition, inference, feature construction and submission.

Use this same cutoff in historical validation and prospective prediction.

Before adopting the cutoff, verify whether the necessary sources are actually available at that time.

For every external observation, preserve:

- Original event timestamp.
- Publication timestamp, where available.
- First verified availability or ingestion timestamp, where available.
- Retrieval timestamp.
- Source timezone.
- Associated prediction date.

Use timezone-aware timestamps.

Historical retrieval time alone cannot establish historical availability.

For news, define the primary collection window as:

Previous trading day's 13:30 through the prediction day's 08:30 cutoff.

Use a clearly documented interval convention, with no article published or first available at or after the cutoff.

Handle weekends and exchange holidays using the original trading calendar.

This window should include relevant weekend news for the next trading session.

Prevent duplicate news records from being counted multiple times within the same stock-date window.

Do not use revised text containing information that became available after the cutoff.

Preserve the original F0 availability policy exactly.

## 11. N1 — News frequency features

Investigate whether company-specific news activity contains useful predictive information without requiring sentiment analysis.

Use the same verified source and point-in-time window for all configurations.

Append a small set of predefined features:

```text
news_count
news_count_log1p
news_present
news_data_missing
```

Definitions:

- news_count: Number of unique relevant articles associated with the stock.
- news_count_log1p: log(1 + news_count).
- news_present: Indicator that at least one article is present.
- news_data_missing: Indicator that collection or source coverage is unavailable.

Distinguish a genuinely observed zero-news period from an unsuccessful request or unknown historical coverage.

Do not treat acquisition failures as zero news.

Document the handling of partially observed collection windows.

Use the original return-weighted Logistic Regression methodology.

Evaluate:

- N1-A: Fixed threshold 0.5.
- N1-B: Original TAIEX-conditioned threshold.

## 12. N2 — News frequency and sentiment

Extend N1 using the selected local sentiment classifier.

Retain all N1 features unchanged.

Append a minimal sentiment feature set:

```text
news_sentiment_mean
news_positive_mean
news_negative_mean
news_sentiment_available
```

Definitions:

- news_sentiment_mean: Mean of positive score minus negative score across successfully processed articles.
- news_positive_mean: Mean positive sentiment score.
- news_negative_mean: Mean negative sentiment score.
- news_sentiment_available: Indicator that at least one valid sentiment result exists.

Treat unavailable sentiment separately from neutral sentiment.

For stock-date observations with no articles, sentiment means should be missing before train-only imputation.

Retain explicit indicators distinguishing these situations.

Do not silently convert failed NLP inference into neutral sentiment.

Document potential linear dependencies among the proposed sentiment features.

In particular, news_sentiment_mean is mathematically determined by news_positive_mean and news_negative_mean when calculated over the same articles.

Avoid retaining exactly redundant columns in the final implementation. Prefer the minimal nonredundant representation:

```text
news_positive_mean
news_negative_mean
news_sentiment_available
```

The difference score may be retained as a diagnostic.

Do not introduce event classification, LLM reasoning, sentiment thresholds or additional time windows during N2.

Evaluate:

- N2-A: Fixed threshold 0.5.
- N2-B: Original TAIEX-conditioned threshold.

## 13. M1 — Overnight futures features

Investigate whether overnight Taiwan index futures contain information beyond the previous-day global indicators in F0.

Begin with a small set of directly observable overnight session features:

```text
tx_overnight_return
tx_overnight_range
tx_overnight_volume_log1p
tx_overnight_missing
```

Candidate definitions, subject to source verification:

```python
tx_overnight_return = (
    overnight_close - overnight_open
) / overnight_open

tx_overnight_range = (
    overnight_high - overnight_low
) / overnight_open

tx_overnight_volume_log1p = log1p(overnight_volume)
```

These definitions must use observations belonging exclusively to the relevant completed overnight session.

Use a deterministic contract-selection rule that depends only on information available at prediction time.

Document:

- Contract selection.
- Expiration handling.
- Rollover handling.
- Session-to-trading-date alignment.
- Missing overnight sessions.
- Holidays.
- Exchange-specific calendar conventions.

Avoid constructing returns across different contracts without an explicitly justified adjustment.

Do not select the active contract using future daily volume or information unavailable at the cutoff.

Do not introduce options, foreign institutional positioning, futures basis or alternative market instruments during M1.

Evaluate:

- M1-A: Fixed threshold 0.5.
- M1-B: Original TAIEX-conditioned threshold.

## 14. NM1 — Combined external information

Combine the verified feature blocks from N2 and M1.

The combined feature set is:

```text
Original F0
+ N1 news frequency features
+ N2 news sentiment features
+ M1 overnight futures features
```

Do not modify the individual feature definitions when combining them.

Do not introduce additional interactions.

Evaluate:

- NM1-A: Fixed threshold 0.5.
- NM1-B: Original TAIEX-conditioned threshold.

Only conduct NM1 if both news and futures data pass the feasibility and temporal-integrity checks.

## 15. Fixed underlying prediction model

Reuse the verified L2 return-weighted Logistic Regression configuration.

The only intended experimental changes are the additional feature blocks.

Preserve:

- sklearn LogisticRegression.
- L2 regularization.
- C = 1.0.
- Solver = lbfgs.
- max_iter = 1000.
- tol = 1e-4.
- fit_intercept = True.
- No class weighting.
- Original binary direction label.
- Original 100-stock training universe.
- Original 50-stock evaluation universe.

Use the existing L2 training weights:

```python
realized_return = (
    adjusted_close - adjusted_open
) / adjusted_open

sample_weight = (
    abs(realized_return)
    / mean(abs(training_realized_return))
)
```

Calculate weight normalization independently within each training fold.

Do not apply sample weights to preprocessing statistics.

Do not tune model parameters.

Verify convergence.

## 16. Preprocessing

Reuse the original F0 preprocessing pipeline.

For additional numerical features:

- Replace invalid infinite values with missing values.
- Fit imputation using training data only.
- Fit numerical scaling using training data only.
- Apply frozen transformations to validation and prediction data.

Define deterministic behavior for features that are entirely missing in a training fold.

Preserve the original treatment of categorical features.

Do not drop training or evaluation observations solely because news or futures data are unavailable.

Report missing-data rates and source coverage separately.

Do not use later observations to fill earlier unavailable information.

## 17. Decision rules

Every fitted model must produce the same two predefined decision-rule configurations.

### Rule A

```python
prediction = int(weighted_score > 0.5)
```

### Rule B

Use the original L2-B TAIEX-conditioned threshold:

- Negative previous eligible TAIEX return: 0.525.
- Nonnegative previous eligible TAIEX return: 0.475.
- Missing previous eligible TAIEX return: 0.500.

Predict up only when the weighted model score is strictly greater than the applicable threshold.

Do not modify the TAIEX threshold because futures features are introduced.

Do not optimize thresholds.

Train only one model per feature configuration per fold.

## 18. Chronological validation

Use the original expanding-window folds:

| Training | Validation |
|---|---|
| 2020–2022 | 2023 |
| 2020–2023 | 2024 |
| 2020–2024 | 2025 |

Preserve:

- Original stock-date keys.
- Original label calculation.
- Original return calculation.
- Original evaluation universe.
- Seed 42 wherever applicable.

January–May 2026 remains excluded from training, preprocessing fitting and parameter selection.

Compare with the original archived L2 predictions.

If external-source coverage forces a shorter historical period, do not silently compare the shortened experiment with the original full-history L2 scores.

Instead:

1. Document the coverage restriction.
2. Construct an independently matched F0-only L2 control.
3. Train all affected configurations using identical shortened periods and stock-date universes.
4. Clearly distinguish shortened-history results from the original experiments.

Do not shorten the evaluation period based on observed predictive performance.

## 19. Experimental comparison

The primary comparisons are:

| Comparison | Research question |
|---|---|
| N1 vs. L2 | Does news frequency provide useful information? |
| N2 vs. N1 | Does sentiment add information beyond news frequency? |
| N2 vs. L2 | Does the complete news block improve prediction? |
| M1 vs. L2 | Does overnight futures information improve prediction? |
| NM1 vs. N2 | Does futures information complement news? |
| NM1 vs. M1 | Does news complement futures information? |
| NM1 vs. L2 | Does the combined feature set improve prediction? |

Compare A variants with A variants and B variants with B variants.

Also compare each configuration's A and B variants to determine whether additional market information changes the usefulness of the TAIEX decision rule.

Do not claim that improvements are due to sentiment when they may originate from news frequency.

## 20. Evaluation metrics

Use the official return-weighted score as the primary metric.

Report:

- Official score per validation year.
- Equal-year mean official score.
- Paired score differences.
- Paired block-bootstrap 95% confidence intervals.
- Direction accuracy.
- Direction ROC AUC.
- Return-weighted BCE.
- Daily cross-sectional Spearman correlation.
- Predicted-up and actual-up rates.
- Daily, monthly and four-month scores.
- Worst four-month score.
- Market-direction contribution.
- Stock-selection contribution.
- Training runtime.
- Inference runtime.
- Data acquisition runtime.
- NLP inference runtime and GPU memory usage.

Use identical observations for paired comparisons.

Do not interpret weighted sigmoid outputs as ordinary direction probabilities.

## 21. Feature coverage diagnostics

Report source coverage by:

- Calendar year.
- Trading date.
- Stock.
- Exchange.
- Industry, where available.
- Training and evaluation universe.

For news, report:

- Total raw articles.
- Unique articles.
- Duplicate rate.
- Percentage of stock-date observations with at least one article.
- Percentage of collection failures.
- Percentage of unavailable historical records.
- Sentiment inference success rate.

For futures, report:

- Available overnight sessions.
- Missing overnight sessions.
- Contract rollovers.
- Invalid or ambiguous session mappings.
- Percentage of trading dates with verified eligible futures features.

Investigate whether missingness varies systematically across years or companies.

Do not claim that a source contains no relevant information when its records could simply be incomplete.

## 22. Interpretability analysis

Extract all fitted coefficients.

Compare:

- Original F0 coefficients.
- News frequency coefficients.
- News sentiment coefficients.
- Overnight futures coefficients.
- Coefficient stability across chronological folds.
- Feature contribution distributions.

Calculate logit contributions for each feature block:

```text
F0 contribution
News frequency contribution
News sentiment contribution
Overnight futures contribution
Intercept
```

Verify that the contributions reproduce the model's decision function.

Investigate whether news features primarily affect stock selection and whether futures features primarily affect market-direction exposure.

These are research hypotheses, not assumptions.

Do not interpret coefficient signs causally.

## 23. Phase 1 and Phase 2 preparation

Do not generate official submissions until the relevant data sources have passed feasibility, competition eligibility and temporal-integrity checks.

Complete historical evaluation before selecting a candidate.

Use L2-B as the existing Phase 1 reference.

Consider:

- Mean historical official-score improvement.
- Consistency across validation years.
- Worst four-month performance.
- Paired uncertainty.
- Data availability.
- Reproducibility.
- Daily operational reliability.

Record the candidate-selection rationale before observing its Phase 1 score.

If justified, train one final candidate through December 31, 2025, using the corresponding verified data.

Validate the 4,200 Phase 1 predictions.

Do not automatically upload submissions.

Do not optimize the new configurations based on Phase 1 leaderboard feedback.

For Phase 2:

- Freeze the selected fitted model and preprocessing.
- Obtain only information available before the operational cutoff.
- Archive the raw source snapshots where permitted.
- Archive derived features and sentiment outputs.
- Save acquisition and prediction timestamps.
- Preserve reproducible prediction artifacts.
- Validate all 50 stock IDs and binary predictions.
- Provide a documented fallback to the frozen L2-B model if external acquisition fails operationally.
- Do not choose between fallback and enhanced predictions using subsequently observed market outcomes.

## 24. Deliverables

### Initial feasibility deliverables

Produce:

```text
feasibility/EXTERNAL_DATA_FEASIBILITY_REPORT.md
feasibility/NEWS_SOURCE_AUDIT.md
feasibility/TAIFEX_SOURCE_AUDIT.md
feasibility/SENTIMENT_MODEL_AUDIT.md
feasibility/DATA_AVAILABILITY_POLICY.md
```

Each report must distinguish verified facts, assumptions and unresolved questions.

Provide evidence through official documentation, test-request outputs and source references.

### Subsequent experimental deliverables

Only after the feasibility gate is passed:

- Reproducible acquisition scripts.
- Cached source datasets and manifests.
- Local sentiment inference implementation.
- Timestamp-aligned feature datasets.
- Feature definitions.
- Saved fold models.
- Saved preprocessors.
- Continuous model outputs.
- Binary predictions.
- Coverage diagnostics.
- Coefficient diagnostics.
- Paired statistical comparisons.
- Individual experiment reports.
- Consolidated external-information research report.
- Validated submission candidates, if justified.

## 25. Execution order and stopping conditions

Execute in the following order:

1. Audit existing L2 and the original competition rules.
2. Investigate FinMind historical news feasibility.
3. Investigate TAIFEX historical overnight futures feasibility.
4. Investigate eligible local Chinese sentiment models.
5. Produce the feasibility reports.
6. Establish the external-data availability policy.

Stop after completing these feasibility deliverables and report the findings.

Do not initiate full-scale historical collection or stock model training until the feasibility results have been reviewed.

If one source is infeasible, preserve the independently feasible research direction rather than abandoning the entire project.

Do not invent unavailable datasets, timestamps, coverage statistics or model capabilities.

The central objective is to determine whether new, reproducible, point-in-time external information improves our existing return-weighted Logistic Regression model without increasing the complexity of the downstream learning algorithm.
