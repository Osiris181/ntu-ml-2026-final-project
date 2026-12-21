# MLP disclosure and headline-sentiment ablation

Headline sentiment improved the fixed MLP in 2024–2025 and in the 11-session November replay, but weakened performance on the 84-session Phase 1 replay. The December extension below found a different pattern, with disclosure counts giving the strongest mean score and sentiment reducing it. The results provide mixed evidence for temporal robustness.

## Controlled design

All three arms use the original `(64, 32)` ReLU MLP from the previous MLP experiment, Adam, learning rate 0.001, L2 penalty 0.001, batch 512 and 20 epochs. The target remains the adjusted intraday return clipped at the training-only 1st/99th percentiles and multiplied by 100. Calls use a strictly positive predicted return.

- **MLP-baseline** uses the original 21 F0 fields.
- **MLP-counts** adds six cached MOPS features: announcement counts and missing-coverage indicators over one, three and five calendar days.
- **MLP-sentiment** adds the same counts and nine sentiment fields: positive and negative title-probability means and availability indicators over the same windows.

The original technical preprocessing and training target reproduce the baseline exactly. Added inputs are median-imputed and standardized on training rows only. All historical prediction keys and the five fixed seeds match the original MLP experiment. Missing sentiment remains distinguishable through the availability indicators. The cached external matrices are verified against the earlier combined experiment's hashes. The sentiment model is `bardsai/finance-sentiment-zh-base`, pinned to the previous experiment. Its July 12, 2023 release postdates the beginning of historical validation. The title model's training-corpus chronology and historical publication versions remain unverified. The experiments use the existing exclusive midnight Taipei external-information policy. The source is corporate disclosures, not a comprehensive market-news corpus.

For the 84 Phase 1 dates and 11 Phase 2 dates in November, all three MLPs use the same December 31, 2025 training cutoff and seed 42. The Phase 1 replay uses the existing official template, stored F0 inputs and adjusted outcomes from the original and November 7 data. The November replay uses the archived F0 and disclosure inputs, with adjusted outcomes through November 30 recovered from the December 21 data. The October-trained technical MLP is an additional November comparator with a different training cutoff. The original November replay did not include December MOPS coverage.

## Results

All scores are mean official scores in basis points. Historical years use equal weighting across years and the five fixed seeds. Both 2026 replays are local retrospective evaluations.

| Arm | 2023 | 2024 | 2025 | Historical mean | Phase 1 (84 dates) | Nov 16–30 (11 dates) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP-baseline | 4.86 | 6.67 | 6.99 | 6.17 | 9.77 | −83.50 |
| MLP-counts | 4.51 | 6.99 | 7.02 | 6.17 | 0.46 | −74.63 |
| MLP-sentiment | 4.52 | 7.73 | 8.08 | 6.78 | 3.05 | −22.24 |

The sentiment arm's historical improvement over the technical baseline is +0.60 bps, with a descriptive 95% five-session date-block interval of [−0.60, +1.87]. Its 2024–2025 mean rises from 6.83 to 7.91 bps, but standard deviation across the three years increases from 0.94 to 1.60 bps. The Phase 1 difference is −6.71 bps with interval [−16.31, +2.00]. Its November difference is +61.27 bps with a three-session interval of [+0.55, +102.53], winning nine of eleven sessions. The sentiment arm also improves on counts alone by +52.39 bps in November. These intervals are descriptive on small or previously inspected windows.

On the same 11 November dates the October-trained technical MLP scored −20.49 bps, E3 −38.61 bps, W4-4-B +35.34 bps and the earlier logistic-regression sentiment model −89.32 bps. The matched same-cutoff comparisons cannot establish a superior current deployment model.

## December extension (December 1–21, 2026)

The new MOPS acquisition completed all 100 public issuer-period queries covering November 30 and December 1–20 for the 50 target stocks. The earlier confirmed November archive supplies the preceding four warm-up days. The pinned local title classifier processed 337 distinct eligible titles. All 750 December stock-date keys had complete five-day announcement-count coverage under the archived statement-time proxy. Five-day sentiment was available on 435 keys (58%). The same frozen year-end 2025 MLP artifacts produced complete predictions for 15 sessions, and the December 21 organizer bundle supplied realized outcomes. Historical document versions and original publication availability remain unverified.

| Model | November (11 sessions) | December (15 sessions) | Full Phase 2 (26 sessions) |
| --- | ---: | ---: | ---: |
| MLP-baseline | −83.50 | +24.48 | −21.21 |
| MLP-counts | −74.63 | +52.94 | −1.03 |
| MLP-sentiment | −22.24 | +5.41 | −6.29 |
| MLP-baseline-October | −20.49 | +20.40 | +3.10 |
| E3 | −38.61 | −7.72 | −20.79 |
| W4-4-B | +35.34 | −14.52 | +6.57 |
| Always down | +96.54 | +29.42 | +57.82 |

The counts arm led all December comparators, including always-down, and beat the same-cutoff technical MLP on 10 of 15 dates. The mean gain over the same-cutoff MLP was +28.47 bps, with a descriptive three-session date-block interval of [−1.07, +66.81]. Adding sentiment to the count arm reduced the December score by 47.53 bps, with interval [−70.74, −18.10]. W4-4-B and the October technical MLP still led the trained variants across all 26 dates. The changing relative results support treating counts and sentiment as distinct inputs with separately measured generalization.

The December-specific outputs are saved under `local/sentiment_v1/december_replay`. Reproduce acquisition and offline inference with `december_sentiment.py acquire` and `december_sentiment.py score --output <fresh-path>` in the same project environment. Acquisition uses the dated public MOPS endpoint and reuses completed cache entries. Scoring uses only the pinned local sentiment model and the frozen MLPs.

## Reproduction

Run from `final_project` using a fresh output directory.

```powershell
& .\.venv\Scripts\python.exe members/zhenci/mlp/sentiment_experiment.py --output members/zhenci/mlp/local/sentiment_repeat
```

The completed experiment is in `local/sentiment_v1`. Its manifest records input and output hashes. Frozen year-end models, row-level predictions, historical fold metrics, Phase 1 and November summaries, paired intervals and the coverage-conditioned diagnostics are included.
