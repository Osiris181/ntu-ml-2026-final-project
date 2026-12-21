# Stage 10: GBDT families on the Phase 1 frozen setup (2026-11-22)

```text
uv run --with lightgbm --with catboost python -m members.jianxuan.stage10.gbdt_phase1   # ~1.5 h, skips saved specs
uv run python -m members.jianxuan.stage10.eval_phase1                                  # table -> results/jianxuan_stage10_v1/table.csv
uv run python -m members.jianxuan.stage10.eval_phase1 --write <variant>                # 5-seed ensemble, top_half -> submissions/
```

- **Setup:** the same as the best Phase 1 file (`stage8/phase1_frozen_retail.py`, "retail").
  - Inputs: α inputs + 8-A margin/day-trade.
  - Institutional fields at t−2. α target, clipped at ±0.04.
- **CV:** 3 folds × 5 seeds. The Keep/Drop rule of `stage1/common.py`, against the RF reference on the same inputs.
- **Phase 1:** train once on 2020–2025 per seed. Scored with prices already seen in earlier stages, so report only.
- **Not covered by Stage 9:**
  - Stage 9 tested LightGBM/CatBoost only on the daily model (institutional t−1, natural rule).
  - XGBoost and ranking objectives were never run on these inputs.
- **Settings:** all fixed before running; nothing tuned.
- **Rankers:** one query per date; label = within-date decile (0–9) of α.
- **Blends:** equal-weight average of within-date ranks.

| Variant | Rule | 2023 | 2024 | 2025 | CV mean | vs RF | Wins | Decision | P1 seed 42 | P1 5-seed ens. |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| RF (reference) | top_half | +0.000468 | +0.001404 | +0.000922 | 0.000931 | — | — | ref | **0.002357** | 0.002285 |
| RF + CatBoost YetiRank | top_half | +0.000492 | +0.001459 | +0.000977 | **0.000976** | +0.000045 | 12 | **Keep** (every year up) | 0.001964 | 0.002126 |
| RF + LightGBM a | top_half | +0.000531 | +0.001358 | +0.001000 | 0.000963 | +0.000032 | 11 | Keep | 0.002241 | 0.002241 |
| CatBoost YetiRank | top_half | +0.000512 | +0.001460 | +0.000911 | 0.000961 | +0.000030 | 12 | Keep | 0.001797 | 0.002154 |
| XGBoost d6 | natural | +0.000615 | +0.001273 | +0.000918 | 0.000935 | +0.000029* | 10 | Keep* | 0.002217 | 0.002143 |
| LightGBM b | natural | +0.000493 | +0.001256 | +0.000991 | 0.000913 | +0.000007* | 7 | Drop | 0.002317 | **0.002325** |
| XGBoost d6 | top_half | +0.000576 | +0.001343 | +0.000872 | 0.000930 | −0.000001 | 9 | Drop | 0.001813 | 0.001956 |
| LightGBM a / b / Huber | top_half | | | | 0.000911–0.000922 | −0.00001..−0.00002 | 5–7 | Drop | 0.0019–0.0022 | 0.0018–0.0023 |
| CatBoost regression | top_half | | | | 0.000886 | −0.000045 | 5 | Drop | 0.001469 | 0.001894 |
| XGBoost d4 | top_half | | | | 0.000832 | −0.000099 | 3 | Drop | 0.001541 | 0.001721 |
| LightGBM LambdaRank / XGB pairwise | top_half | | | | 0.000855 / 0.000815 | −0.00008 / −0.00012 | 2 | Drop | 0.0017–0.0018 | 0.0016–0.0018 |
| Other RF + GBDT blends, all-GBDT, everything | top_half | | | | 0.000894–0.000942 | ≤ +0.00001 | ≤ 9 | Drop | 0.0019–0.0023 | 0.0019–0.0023 |

\* Compared with RF under the natural rule (RF natural CV 0.000906).

The full table (per year, Phase 1 min and mean) is in `results/jianxuan_stage10_v1/table.csv`.

## Reading

- **No GBDT or blend beats the existing Phase 1 file (0.002357).**
- **CV winners:**
  - RF + CatBoost YetiRank is the strongest CV result (+0.000045, 12/15, every year up).
  - CatBoost YetiRank alone also passes Keep. It is the only ranking objective that works; LambdaRank and pairwise are the weakest models tried.
  - RF + LightGBM a also passes Keep.
  - All three score 0.0020–0.0022 on Phase 1, below RF.
- **Repeats the Stage 9 pattern:** CV gains of ~0.00003–0.00005 from GBDT do not carry to a later period. 20+ variants were compared, so gains of this size are within selection noise.
- **XGBoost/CatBoost regressors alone are weaker than RF.** Shallow XGBoost (d4) is the worst regressor.
- **Phase 1 decision:** keep the RF file. Phase 1 counts the best upload, and the existing file is already the highest.
