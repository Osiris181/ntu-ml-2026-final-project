# Shadow ledger 與多空雙向門控事前登記（2026-12-01，計算任何多頭結果之前寫入）

## 範圍

本目錄只做影子紀錄與 CV 診斷，不寫入 `submissions/`，也不更改正式上傳。Holdout（2026/1–5）不讀取。

## 空頭警示（沿用 Phase B，不改）

`bear = below_ema21 & ((ema21_slope < 0 & rejection) | drift5 < 0)`，與 `stage11/remote_b.gate_alert` 相同，輸入為預測日前一個已完成交易日的加權指數（TWSE MI_5MINS_HIST）。

## 多頭警示（新增，鏡像規則）

`bull = (below_ema21 == 0) & ((ema21_slope > 0 & support) | drift5 > 0)`

其中 `support` 是空頭 `rejection`（負斜率、最高價觸及 EMA×0.995、收黑且收在 EMA 下）的鏡像：`slope > 0 & low <= ema21 × 1.005 & close > open & close > ema21`。EMA span 21、ATR20、drift5（近五日 close/open−1 的平均）與 `ema/features.geometry` 相同。bear 與 bull 互斥（below_ema21 不能同時為 0 與 1）。

## 方法

以 retail α RF 五種子連續分數 `s` 為底：

| 方法 | 規則 |
|---|---|
| rf | s > 0 |
| RF_0005 | s > 0.0005（無條件） |
| gate_shrink | s − 0.0005·bear > 0，每日最少三檔看多 |
| gate_dual | s − 0.0005·bear + 0.0005·bull > 0，每日最少三檔看多 |

門檻 0.0005 沿用既有值，不搜尋。gate_dual 只有這一個事前固定的版本。

## 評估與升級門檻

與 Phase B 相同：原版與隔離期 CV 都要通過 Stage 1 Keep、對 RF 配對 95% 下界 > 0、低 ATR 看多比例高於高 ATR。Phase 1 與近期只作否決（上界 < 0）。歷史試驗數加 1。影子帳本的近期與之後每日分數只作紀錄，不作為選模依據。
