# E7: emphasize recent training data

**Question.** Does weighting recent training rows more heavily, or training only on recent years, help the E2 regressor?

**Motivation.**
- Lecture 16, sampling bias: "match test scenario as much as possible ... training: emphasize later examples".
- The SDAI slides on concept drift.

**Arms.** All arms were fixed before running and are defined in [`train_e7.py`](train_e7.py). Weights use training dates only and are normalized to mean 1. Each arm is scored with `gt_0` and the E4 `top_half` rule.

| Arm | Training rows |
|---|---|
| `control` | All rows, equal weight |
| `decay_hl1y` / `decay_hl2y` | Weight `0.5 ** (age / half-life)`, with a 1-year or 2-year half-life |
| `window_2y` / `window_3y` | Only the last 2 or 3 years of each fold |

`window_3y` equals the control in fold 2023.

```text
uv run python -m unittest tests.test_jianxuan_e7 -v
uv run python -m members.jianxuan.e7.train_e7        # about 12 min; results/jianxuan_rf_e7_v1/
```

## Results (`top_half` rule; Δ and wins are paired with the control)

| Arm | CV | 2023 | 2024 | 2025 | Δ vs control | Wins /15 | Effective rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `control` | **0.000781** | 0.000386 | 0.001037 | 0.000921 | 0 | — | 97,463 |
| `decay_hl2y` | 0.000728 | 0.000398 | 0.000996 | 0.000789 | −0.000054 | 5 | 83,322 |
| `window_3y` | 0.000720 | 0.000386 | 0.000981 | 0.000792 | −0.000061 | 3 | 73,100 |
| `window_2y` | 0.000690 | 0.000351 | 0.001027 | 0.000693 | −0.000091 | 4 | 48,645 |
| `decay_hl1y` | 0.000679 | 0.000322 | 0.000949 | 0.000765 | −0.000103 | 0 | 60,951 |

Under `gt_0`, `window_3y` scores +0.000139 (6/15 wins) and the others score between +0.000003 and −0.000225. All of them stay below every `top_half` arm.

**Control reproduction.** The control passes an explicit all-ones `sample_weight`, which changes scikit-learn's internal arithmetic slightly. Its scores (0.000781 `top_half`, 0.000565 `gt_0`) therefore differ from E4/E2 (0.000785, 0.000583) by an amount within seed noise.

**Reading:**
- **Every recency variant is worse.** The stronger the emphasis, the larger the loss: the 1-year half-life loses in all 15 pairs. The loss is largest in 2025.
- For this model, **more data beats more recent data**. Older years still carry useful cross-sectional patterns, and the forest benefits from the larger sample.
- **Consequence for deployment:** keep the expanding window. For Phase 2, *add* the newest data (refit through the latest available date) rather than dropping old years.
