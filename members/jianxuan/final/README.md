# Random Forest 模型：`regressor__top_half` 與 `alpha__top_half`

這裡放的是建瑄整理好的兩組 Random Forest 預測流程，只依賴 `shared/` 和 `scikit-learn`，`e1/`–`e7/` 的舊實驗紀錄不需要用到。目前已經拿掉 `predict.py` 的 SHA-256 鎖定檢查，組員如果想改特徵、調參數或延伸訓練區間，直接改完重跑 `save_model.py` 就能用。

## 兩組配置比較

| 項目 | `regressor__top_half` | `alpha__top_half` |
|---|---|---|
| 2023–25 平均 CV (5 seeds) | 0.000785 | **0.000812** |
| 各年分數 (2023 / 24 / 25) | 0.000442 / 0.000992 / **0.000921** | 0.000320 / **0.001301** / 0.000815 |
| 使用特徵 | 共用的 21 個 F0 欄位 | 拿掉美股、大盤與星期幾（剩 16 個 F0），加上 11 個 K 線量價特徵與 4 個當日排名特徵 |
| 預測目標 (Target) | 日內報酬 `(close - open) / open`（上下限 clip 在 1%/99% 分位數） | 日內報酬扣掉當天全市場平均（clip 在 ±0.04） |
| 美股時差影響 | 有影響（有用到美股欄位） | **不受影響**（已拿掉美股欄位） |

**共通設定：**
- **前處理**：訓練集 median 補值、標準化，加上 `stock_id` one-hot（沿用 `BaselinePreprocessor`）。
- **模型參數**：`RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=100, max_features="sqrt", bootstrap=True)`，正式輸出固定 `seed=42`。
- **買賣決策 (`top_half`)**：每天對目標 50 檔股票打分數，分數最高的前 25 檔填 `1`（看漲），後 25 檔填 `0`（看跌）。因為每天固定買一半賣一半，大盤整體漲跌會互相抵銷，模型只需要專心把個股的相對強弱排對就好。

### `alpha__top_half` 額外加的特徵（皆只用到 t-1 及更早的資料）
- **K 線與量價結構 (11 個)**：用 `t-1` 的開高低收與 `relative_volume_20d` 算出 `body_ratio`、`signed_body_ratio`、`upper_shadow_ratio`、`lower_shadow_ratio`、`intraday_return_mag`、`churn_body`、`vsa_absorption`、`vol_lower_pinbar`、`vol_marubozu_thrust`，以及距離近 20 日高低點的 `dist_20d_high`、`dist_20d_low`。
- **相對強弱排名 (4 個)**：個股超額報酬 `excess_return_1d`（`daily_return_1d - taiex_return`），以及 `intraday_return_1d`、`relative_volume_20d`、`foreign_net_buy_ratio` 在當天全部 100 檔股票中的百分位排名。公式都在 [`features.py`](features.py)。

## 實驗演進紀錄

| 階段 | 改動重點 | 平均 CV |
|---|---|---:|
| E1 | RF 分類器，門檻 `p_up > 0.5`（因為台股日內偏空，模型幾乎全猜跌） | 0.000329 |
| E2 | 改用迴歸器直接預測 clip 後的日內報酬，`r̂ > 0` 猜漲，加上超參數調整 | 0.000583 |
| E3 | 加入 K 線量價特徵與 Beta-Alpha 拆解，發現改用「當日截面排名」效果最好 | 0.000781 |
| E4 | 正式改用 `top_half`（每天取前 25 檔猜漲） | **0.000785 / 0.000812** |
| E5–E7 | 嘗試產業 one-hot、美股板塊指標、近期樣本加權（CV 沒變好，未採用） | 未採用 |

## 執行指令（從專案根目錄執行）

特徵會在程式執行時動態從 `data/` 和更新資料夾重算，不需要先產出 `f0.csv`。

```bash
# 同步套件環境
uv sync

# 1. 重跑 2023-2025 交叉驗證-> 輸出至 results/jianxuan_rf_final_cv_v2/
uv run python -m members.jianxuan.final.cv

# 2. 用 2020-01-01 ~ 2025-12-31 資料訓練並存檔-> 輸出至 results/jianxuan_rf_final_artifact_v3/
#    注意：如果有修改 features.py 或 model.py，務必先重跑這一行更新模型檔！
uv run python -m members.jianxuan.final.save_model

# 3. 產生 Phase 1 預測檔
uv run python -m members.jianxuan.final.predict --config regressor__top_half --output submissions/jianxuan_rf_final_regressor_phase1.csv
uv run python -m members.jianxuan.final.predict --config alpha__top_half     --output submissions/jianxuan_rf_final_alpha_phase1.csv

# 4. 一次性 Holdout 測試（2026 年 1-5 月)
uv run python -m members.jianxuan.final.holdout --i-confirm-this-is-the-only-run