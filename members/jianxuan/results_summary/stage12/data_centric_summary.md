# Stage 12 Data-centric 彙整（PREREG_STAGE12_ALPHA_v2）

- 產出時間：2026-12-03（UTC）。資料截止 2025-12-31，未讀取 2026 資料。
- 預註冊：v2（sha256 `9a1b25f480875c26…`）；v1 與 v2 雜湊檢查皆通過。
- 單位：D 與分數為日報酬率尺度（deploy-first，5 seed 平均，> 0 判 1）。
- **DSR 僅為暫存**：各 block 的 DSR 試驗數不同（12b 為 150、12d 為 151），取決於執行順序；Stage 3 會以統一試驗數重算。

## 1. 快篩（screen-ic，2021-01-04 至 2022-12-23 內層 OOF）

| 區塊 | 特徵 | mean IC | ICIR | NW t | IC 2021 | IC 2022 | 同號 | 判定 |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| 12B | global_exposure | 0.0482 | 0.225 | 5.21 | 0.0489 | 0.0474 | 是 | **PASS** |
| 12B | global_exposure_rank | 0.0482 | 0.225 | 5.21 | 0.0489 | 0.0474 | 是 | **PASS** |
| 12C | peer_return_1d | −0.0016 | −0.007 | −0.19 | −0.0093 | 0.0061 | 否 | FAIL |
| 12C | peer_return_5d | 0.0026 | 0.011 | 0.26 | −0.0005 | 0.0058 | 否 | FAIL |
| 12C | relative_strength_5d | −0.0060 | −0.032 | −0.75 | −0.0145 | 0.0027 | 否 | FAIL |
| 12C | peer_volume_shock | −0.0012 | −0.006 | −0.13 | −0.0109 | 0.0086 | 否 | FAIL |
| 12C | peer_flow_shock | 0.0198 | 0.087 | 1.99 | 0.0137 | 0.0260 | 是 | FAIL（|t|<2） |
| 12C | industry_dispersion | −0.0191 | −0.079 | −1.78 | −0.0330 | −0.0050 | 是 | FAIL |
| 12C | peer_breadth | 0.0021 | 0.009 | 0.20 | −0.0125 | 0.0169 | 否 | FAIL |
| 12C | lead_lag_signal | −0.0065 | −0.038 | −0.79 | 0.0137 | −0.0269 | 否 | FAIL |
| 12D | amihud_20d | 0.0380 | 0.209 | 4.80 | 0.0488 | 0.0271 | 是 | **PASS** |
| 12D | illiquidity_rank | 0.0380 | 0.209 | 4.80 | 0.0488 | 0.0271 | 是 | **PASS** |
| 12D | return_volume_corr_20d | −0.0016 | −0.009 | −0.18 | −0.0133 | 0.0103 | 否 | FAIL |
| 12D | price_volume_divergence | −0.0080 | −0.040 | −0.84 | −0.0258 | 0.0100 | 否 | FAIL |
| 12D | range_expansion_1d | 0.0088 | 0.048 | 1.05 | 0.0178 | −0.0003 | 否 | FAIL |
| 12D | flow_disagreement | 0.0069 | 0.043 | 0.91 | −0.0017 | 0.0157 | 否 | FAIL |
| 12D | retail_inst_conflict | 0.0026 | 0.017 | 0.37 | −0.0008 | 0.0060 | 否 | FAIL |
| 12D | flow_pressure_5d | −0.0008 | −0.004 | −0.08 | −0.0124 | 0.0110 | 否 | FAIL |

- 12B、12D 快篩通過；12C 三年內所有特徵均未通過（僅 peer_flow_shock 的 |t| 為 1.99，未達 2.0）。
- 依指示，12C 不執行 CV（未加 `--run-despite-screen`）。

## 2. RF CV（run-block，purged 與 original，3 年 × 5 seed，B = 10000）

判定碼摘要：

| 區塊 | 判定 | 淘汰碼 | 說明 |
|---|---|---|---|
| 12B | eliminated | E5；E6 | g1、g3 未通過；g4 未通過（有淘汰碼）；g2、g5 通過 |
| 12D | eliminated | E5；E6 | g1、g3 未通過；g4 未通過（有淘汰碼）；g2、g5 通過 |

### 12B（global_exposure，非 BASE 增量）

| 項目 | purged | original |
|---|---:|---:|
| 1 Official：S_cand / S_RF | 0.000976 / 0.000968 | 0.000979 / 0.000970 |
| 1 Official：D 平均 | +7.5e-06 | +9.2e-06 |
| 2 D 下界：95% / 98.33%（moving L10） | −9.7e-05 / −1.19e-04 | −9.6e-05 / −1.14e-04 |
| 3 Market timing：diff | −5.6e-06 | +1.5e-05 |
| 4 Selection：diff | +1.3e-05 | −5.9e-06 |
| 5 Selection 下界：95% / 98.33% | −8.0e-05 / −1.01e-04 | −8.7e-05 / −1.05e-04 |
| 6 Rank IC（候選）/ ICIR | 0.1009 / 0.369（RF：0.0986 / 0.359） | — |
| 7 Selection 差：below_ema21=1 / =0 | −1.1e-05 / +2.2e-05 | — |
| 8 Selection 差：低波動 / 高波動（ATR） | −4.0e-05 / +1.1e-04 | — |
| 9 Worst 5% 日：候選 / RF | −0.00777 / −0.00752 | — |
| 10 DSR（暫存，試驗數 150） | 0.998 | 0.998（同列） |

- 三年 D（purged）：2023 +5.8e-05、2024 +4.9e-05、2025 −8.4e-05。
- E5 與 E6 的 seed 層級與極端日細節見 `12b/purged/facts.json` 與 `12b/original/facts.json`（本報表未逐項摘錄）。

### 12D（amihud_20d / illiquidity_rank 增量）

| 項目 | purged | original |
|---|---:|---:|
| 1 Official：S_cand / S_RF | 0.001003 / 0.000968 | 0.000974 / 0.000970 |
| 1 Official：D 平均 | +3.5e-05 | +4.2e-06 |
| 2 D 下界：95% / 98.33%（moving L10） | −3.2e-05 / −4.7e-05 | −7.3e-05 / −9.2e-05 |
| 3 Market timing：diff | −1.8e-05 | −4.9e-06 |
| 4 Selection：diff | +5.3e-05 | +9.0e-06 |
| 5 Selection 下界：95% / 98.33%（moving L10） | −7.6e-06 / −2.1e-05 | −5.9e-05 / −7.6e-05 |
| 6 Rank IC（候選）/ ICIR | 0.0991 / 0.357（RF：0.0986 / 0.359） | — |
| 7 Selection 差：below_ema21=1 / =0 | +6.7e-05 / +4.6e-05 | — |
| 8 Selection 差：低波動 / 高波動（ATR） | +9.8e-06 / +1.9e-04 | — |
| 9 Worst 5% 日：候選 / RF | −0.00782 / −0.00752 | — |
| 10 DSR（暫存，試驗數 151） | 0.997 | 0.995（同列） |

- 三年 D（purged）：2023 +1.0e-04、2024 −2.5e-05、2025 +2.7e-05。
- 高波動切片（ATR 排名 > 0.75）的 selection 差是所有切片中最大的正值（+1.9e-04），低波動切片為 +9.8e-06；E5、E6 細節見 `12d/purged/facts.json`。

## 3. 結論

- **12B 與 12D 皆未通過升級門檻**（g1、g3 不成立，且觸發 E5、E6），兩者都不能進入 12E。
- **12C 快篩失敗**，未跑 CV。
- 兩個通過快篩的 block，其 purged D 的正值都不足以在 Bonferroni 下界（98.33%）下成立。
- 候選模型的 Rank IC 與 RF 相當（差 < 0.002）。
- **注意**：這些結果是 2023–2025 嵌入式 CV，屬於 Stage 12 的 data-centric 第一輪，沒有在任何 Phase 1、競賽期或 live 資料上檢驗。

## 4. 輸出位置

- 快篩：`screen/12b.csv`、`screen/12c.csv`、`screen/12d.csv`（與 `*_daily_ic.csv`）。
- CV：`12b/{purged,original}/`、`12d/{purged,original}/`（daily、ci、diagnostics、facts.json）與 `12b/judge.csv`、`12d/judge.csv`。
- PIT 稽核：`pit_audit.csv`。
