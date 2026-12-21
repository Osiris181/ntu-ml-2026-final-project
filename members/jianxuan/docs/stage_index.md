# Experiment index (e1 → Stage 12)

One row per folder. The code stays where it is: the folders import each other heavily and result paths are hard-coded as `results/jianxuan_*`, so moving them would break them. See each folder's README for details; links marked "(Chinese)" point to documents written in Chinese.

**Keep/Drop rule** (fixed in [`../stage1/common.py`](../stage1/common.py) since Stage 1): a higher three-year mean CV, wins in at least 10 of the 15 seed×year cells, and no year more than 0.00005 below the control.

| Folder | Date | What was tried | Conclusion |
|---|---|---|---|
| [`e1/`](../e1/train_e1.py) | 11/12 | Protocol-compliant E1: RF classifier, F0, `p>0.5` | CV 0.000329; the model almost always predicts "down" |
| [`e2/`](../e2/README.md) | 11/12 | One change at a time: decision rule, regression, weights, features | RF regressor 0.000583 |
| [`e3/`](../e3/README.md) | 11/12 | Ensembles, candlestick/VSA, target clipping, β–α decomposition | Taking the top half each day (top_half) is the main gain |
| [`e4/`](../e4/README.md) | 11/13 | The top_half rule | Regressor 0.000785, α 0.000812 |
| [`e5/`](../e5/README.md), [`e6/`](../e6/README.md), [`e7/`](../e7/README.md) | 11/13 | Industry classification, US sectors, recency weighting | All Drop |
| [`phase1/`](../phase1/README.md), [`final/`](../final/README.md) (Chinese) | 11/13–16 | Phase 1 files; frozen `regressor__top_half` and `alpha__top_half` | Two reproducible frozen pipelines; `final/holdout.py` not executed |
| [`stage0/`](../stage0/README.md) | 11/15 | Timing audit, data quality and error analysis (no training) | Located where the frozen models lose; the 10/23 placeholder-day fix is in Stage 1-0 |
| [`stage1/`](../stage1/README.md)–[`stage4/`](../stage4/README.md) | 11/15–16 | Volatility-scaled target, feature pruning, cumulative institutional flow, risk, TX_OI, KOSPI, Ridge, MLP, cross-family blend | All Drop |
| [`stage5/`](../stage5/README.md) | 11/16 | Model-staleness measurement; institutional t−1 what-if | No staleness; t−1 α +0.000059 (12/15 wins), not protocol-compliant |
| [`stage6/`](../stage6/README.md) | 11/16 | Re-scored without top_half, using the natural rule | Switched to the natural rule |
| [`stage7/`](../stage7/README.md) | 11/17 | Live-period comparison, 9/1–11/17 (report only) | Institutional t−1 α highest, +0.1555 |
| [`daily/`](../daily/README.md) | 11/17 | **Deployment choice:** retrain every evening, natural rule | Daily uploads from 11/18 |
| [`stage8/`](../stage8/README.md) | 11/19 | FinMind retail positioning (margin trading, day trading, securities lending), Wyckoff | 8-A margin + day trading **Keep** → became retail α RF; securities lending Keep |
| [`stage9/`](../stage9/README.md) | 11/20 | Revenue, single-stock futures, volatility, LightGBM/CatBoost, hyperparameters | No robust gain; lgbm_b highest |
| [`stage10/`](../stage10/README.md) | 11/22–25 | GBDT families, pre-registered rerun ([`03_results.md`](../stage10/03_results.md) (Chinese)), diagnostics | Kept retail natural |
| [`stage11/`](../stage11/README.md) (Chinese) | 11/28–12/02 | Two tracks: chip/price-volume, overnight tug-of-war, StockMixer, market gates (A, B); sub-experiments ema, zero, part4, literature | 0/8 registered candidates passed full acceptance; gate_shrink is the preferred shadow strategy → [summary](../results_summary/stage11_phaseA/phaseA_comparison.md) (Chinese) |
| [`shadow/`](../shadow/README.md) (Chinese) | 12/01– | Shadow ledger, TAIEX gate, single FinMind cache, CV of gate_dual | gate_dual Drop; gate_shrink and rf_0005 Keep |
| [`shadow/` Round 1](../shadow/PREREG_RESEARCH_ABCD.md) (Chinese) | 12/02–03 | Method A (second-level ridge), method B (logit 2×2) | No candidate promoted; C and D not started → [report](../results_summary/round1/round1_ab_report.md) (Chinese) |
| [`shadow/stage12/`](../shadow/stage12/PREREG_STAGE12_ALPHA_v2.md) (Chinese) | 12/03 | Data-centric: 12B overseas exposure, 12C peer money flow, 12D chip liquidity | All eliminated; 12E not run → [audit](../results_summary/stage12/stage3_audit_verdict.md) (Chinese) |
| [`shadow/votes/`](../shadow/votes/) | 12/03–05 | top3_vote, diverse_vote | diverse_vote has the best CV (0.001109) but trails RF in the 15-day window |
| [`shadow/daily/`](../shadow/daily/gate_shrink_daily.py) | 12/05 | Daily gate_shrink / natural pipeline (merged from /tmp) | Rerun of 12/03 is bit-for-bit identical |

Process documents moved to [`archive/`](archive/README.md) (Chinese): handoff notes, the 11/20 improvement brief, the Stage 10 inventory/audit/report plan/deployment advice, and the Stage 11 Mac screening plan.
