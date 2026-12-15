# NLP checkpoint and temporal audit

The selected checkpoint is `bardsai/finance-sentiment-zh-base` at `33595d152578da080c6e5c94b60eba15a769107f`. The publisher declares Apache-2.0 and reports translated Financial PhraseBank fine-tuning. The underlying PhraseBank dataset has separate noncommercial share-alike terms, and the translated corpus and pretraining cutoff have not been independently verified. The initial release was July 12, 2023, after validation began. No verified pre-validation three-class Traditional Chinese financial checkpoint was identified. N2 is **retrospective only**. [Model card](https://huggingface.co/bardsai/finance-sentiment-zh-base) · [Pinned config](https://huggingface.co/bardsai/finance-sentiment-zh-base/raw/33595d152578da080c6e5c94b60eba15a769107f/config.json) · [PhraseBank dataset](https://huggingface.co/datasets/takala/financial_phrasebank)

Model and tokenizer were loaded locally from the pinned Safetensors files after hash verification. The label order is 0 positive, 1 neutral, 2 negative. Inputs are NFC-normalized, stripped Traditional Chinese titles without translation. The model uses FP32, CPU, eval mode, no gradients, batch size 8 and 128 tokens. All dependencies and artifact checksums are recorded. Two identical synthetic test batches produced equal outputs.

| Synthetic title category | Positive | Neutral | Negative | Argmax |
| --- | --- | --- | --- | --- |
| positive | 0.999979 | 0.000010 | 0.000011 | positive |
| negative | 0.000032 | 0.000040 | 0.999928 | negative |
| neutral | 0.000009 | 0.999982 | 0.000009 | neutral |
| neutral/negation | 0.000593 | 0.011075 | 0.988332 | negative |
| negative/negation | 0.000009 | 0.999982 | 0.000009 | neutral |
| neutral/routine | 0.000010 | 0.999980 | 0.000010 | neutral |

The model misread the synthetic negation cases. It classified the denial of a penalty as negative and missed the missed debt payment. This small check establishes reproducibility and a concrete language limitation. It does not measure accuracy on official disclosures.

Checkpoint setup took 12.51 seconds and two synthetic passes took 0.64 seconds. [Hashes, dependencies and actual sample results](nlp_sanity.json)

The versioned corpus had 33,329 distinct eligible title texts. 33,329 produced probabilities, 0 failed, and 0 were truncated. Final cache and inference processing took 662.29 seconds, excluding initialization and any prior cache warming. A window has a sentiment mean only when every eligible title succeeds.

| Year | Stock-date keys | 5-day sentiment available | Mean positive | Mean negative |
| --- | --- | --- | --- | --- |
| 2020 | 24495 | 9173 | 0.015 | 0.013 |
| 2021 | 24398 | 10197 | 0.014 | 0.013 |
| 2022 | 24572 | 10108 | 0.009 | 0.015 |
| 2023 | 23899 | 9199 | 0.014 | 0.010 |
| 2024 | 24196 | 10411 | 0.012 | 0.009 |
| 2025 | 24287 | 10725 | 0.009 | 0.009 |
| 2026 | 4200 | 2232 | 0.008 | 0.012 |

[Full windows and probability distributions](../../n1_mops/local/features_v1/sentiment_coverage_by_year.csv)
