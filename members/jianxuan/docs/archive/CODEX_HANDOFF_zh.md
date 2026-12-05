# 龔建瑄 Random Forest 軌道：交接文件（給 Codex）

- 更新：2026-11-23
- 目的：讓 Codex 接手跑新實驗、驗證程式。這份整合 E1～E7、Stage 0～10 的方法和分數，並寫出目前最好的 10 個方法怎麼重現。
- 數字都來自 `results/jianxuan_*` 和各資料夾的 `README.md`，不是估計值。
- 較早的詳細版：`members/jianxuan/IMPROVEMENT_BRIEF_zh.md`（11/20）、`members/jianxuan/GUIDE_zh.md`（11/15）。
- 所有指令都從**專案根目錄**執行。

---

## 0. Codex 先讀這段

1. **任務與分數**
   - 預測 50 檔台股（`data/info.json` 的 `Top50@Y`）每天「調整後收盤 > 調整後開盤」與否，輸出 0/1。
   - 分數 = `mean((2ŷ−1)·(close−open)/open)`，**不是準確率**。
   - Phase 2 每天 09:00（台灣時間）前上傳 50 筆。Competition stage 11/16～12/24 依**每日分數加總**排名。
2. **團隊協議**
   - 團隊協議在 `AGENTS.md`。
   - 本軌道的**每日模型刻意不符合協議**，這是使用者 2026-11-17 自己決定的：
     - 法人用 t−1（協議是 t−2）。
     - 每天重訓（協議是凍結模型）。
     - 有參考 Phase 2 期間的結果。
   - **不要改 `AGENTS.md`，也不要改凍結的 `members/jianxuan/final/`。**
3. **每日決策規則一律用 natural**（平均分數 > 0 填 1）。
   - 使用者明確不要 top_half 用在每日預測。
   - Phase 1 最佳檔是另一回事，用的是 top_half。
4. **Holdout（2026/1–5）還沒跑過，只能跑一次**（`final/holdout.py`）。沒有使用者同意不要跑。
5. **選模依據**
   - 用 CV 加上 Keep/Drop 規則；Live 期間只當參考。
   - 已比較上百組，CV 差 < 0.00005 多半是雜訊。
6. **不要做**
   - 不要用 `git add -A`／`git add .`，repo 根目錄有很多私人檔案。
   - 不要 commit `data_finmind/`、`data_new/`、`results/`、`submissions/`。
   - 不要把任何 API 金鑰寫進檔案。

---

## 1. 環境與資料

### 1.1 環境

```bash
uv sync                                   # Python 3.13、pandas、scikit-learn 1.9.x
uv run python -m unittest discover -s tests -v
# GBDT 實驗需要額外套件（不在 pyproject 裡，用 --with 臨時加）：
uv run --with lightgbm --with catboost --with xgboost python -m ...
```

- 硬體：8 核 CPU。
- 一組 CV（3 年 × 5 seeds = 15 fits）約 6～20 分鐘。
- 每日重訓（5 seeds）約 3～4 分鐘。
- 已知問題：`tests/test_zhenci_e12*` 需要 `torch`，沒裝會失敗。那是組員的測試，與本軌道無關。

### 1.2 需要的資料夾（都被 gitignore 或沒進 git，clone 後要自己準備）

| 路徑 | 內容 | 怎麼取得 |
|---|---|---|
| `data/` | 官方 `fin_pred_data.zip` 解壓：`market/<id>.csv`（100 檔，2020-01-02～2026-08-31）、`global/global_data.csv`、`info.json` | 課程提供的 zip |
| `updated_data_7_Nov/data/` | 9/1～11/6 更新資料 | repo 內已有 |
| `data_new/` | **最新完整更新資料**（`market/` + `global/`，目前到 2026-11-23） | 從課程資料服務手動下載，覆蓋進 `data_new/`。存取金鑰不要寫進任何檔案 |
| `data_finmind/` | FinMind 免費資料：`margin.csv`、`daytrade.csv`、`sbl.csv`、`per.csv`、`dividend.csv`、`revenue.csv`、`futures.csv` | 下面的指令 |
| `data/processed/f0.csv` | 團隊 F0 | `uv run python -m shared.features --data-dir data --output data/processed/f0.csv` |
| `members/jianxuan/e5/tw_stock_industry.csv` | 證交所產業別（E5 才用） | `uv run --with requests --with lxml python -m members.jianxuan.e5.fetch_industry` |

### 1.3 下載 FinMind（免費版、不需 token，約每小時 300 次請求，超過會回 402）

```bash
# 第一次：全部歷史 2019-11-01 ~ --end（約 5 分鐘；檔案已存在的資料集會跳過）
uv run python -m members.jianxuan.stage8.fetch_finmind --end 2026-11-23
uv run python -m members.jianxuan.stage9.fetch_extra          # revenue.csv、futures.csv（約 10 分鐘，Stage 9 才用）

# 之後每天：只補最近幾天（會先備份成 .csv.bak；遇到 402 會等 10 分鐘再試）
uv run python -m members.jianxuan.stage9.update_finmind --start 2026-11-16 --end <t-1> --only margin daytrade
```

FinMind 資料集與對應檔案：

| FinMind 資料集 | 中文 | 檔案 |
|---|---|---|
| `TaiwanStockMarginPurchaseShortSale` | 融資融券 | `margin.csv` |
| `TaiwanStockDayTrading` | 當沖 | `daytrade.csv` |
| `TaiwanDailyShortSaleBalances` | 借券賣出餘額 | `sbl.csv` |
| `TaiwanStockPER` | 本益比／淨值比／殖利率 | `per.csv` |
| `TaiwanStockDividendResult` | 除權息 | `dividend.csv` |

### 1.4 資料陷阱（已處理，改程式時不要弄壞）

1. **整天都是 −1 的假交易日**：更新資料裡的 9/25、9/28、10/9、10/23、10/26 是休市佔位列。
   - `members/jianxuan/final/features.py` 會清掉這些列。
   - 共用的 `shared/updated_features.py` **沒有**清。
2. **最新一天的法人欄位是 −1**：代表資料下載太早。
   - 法人資料約 16:00～18:00 公布；融資融券、當沖、借券是晚上公布。
   - `daily_retrain` 遇到這種情況會停下來。
3. **外資持股比率晚一天公布**：t−1 缺值時，程式改用 t−2 的值。
4. **美股日期標法不一致**：原始檔第 d 列是前一個美國交易日的收盤，更新檔第 d 列是美國日期 d 的收盤。
   - α 系列模型不用任何全市場欄位，所以不受影響。
5. **adjusted 價格**：分數用 `etl:adj_open`／`etl:adj_close`。

---

## 2. 評估框架（Codex 跑新實驗必須用同一套）

| 評估 | 內容 | 程式 |
|---|---|---|
| **CV**（主要） | 擴張視窗：訓練 2020 至前一年，驗證 2023、2024、2025；100 檔訓練、50 檔評分；seeds 42/64/128/256/512；分數 = 三年平均 | `members/jianxuan/stage1/common.py` 的 `run_cv` |
| **Keep/Drop**（跑之前固定） | 三個條件都要成立才 Keep：三年平均較高；15 個 seed×年配對至少贏 10 個；沒有任何一年比對照組低超過 0.00005 | `stage1/common.py` 的 `decide` |
| **Live**（參考） | 訓練到 2026-08-31，計分 9/1～11/18 共 52 天，看**每日分數加總**（和排行榜一樣） | `stage8/live_period_stage8.py`、`stage9/s9_live.py` |
| **Phase 1 回算**（參考） | 6/1～9/30，84 天 × 50 檔，用已知價格算；Phase 1 取最高分版本 | `stage8/phase1_frozen_*.py`、`stage10/eval_phase1.py` |
| **Holdout** | 2026/1～5，只能跑一次 | `final/holdout.py`（**未跑**） |

雜訊大小：

- 單日分數標準差約 0.004。
- Live 52 天總分的配對差標準誤約 0.005～0.035。
- CV 差在 0.00005 以內，大致落在多重比較的雜訊範圍。

基準線：

| 基準 | CV | Live 52 天 |
|---|---:|---:|
| All-0 | 0.000247 | +0.0625 |
| 只把 ATR 最低 25 檔填 1（不用 ML） | 0.000627 | — |

---

## 3. 共同核心：α Random Forest

前 10 名幾乎都是這個核心加上不同特徵組。

- **模型**：`RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=100, max_features="sqrt", bootstrap=True, n_jobs=-1)`。
  - 5 個 seed 各訓練一次，預測分數取平均。
  - 參數在 `members/jianxuan/final/model.py` 的 `RF_PARAMS`。
- **目標 α**：
  - α = 個股日內報酬 − 同一天全部訓練股票的平均日內報酬。
  - 再 clip 在 ±0.04。
- **基本特徵**（`final/model.py` 的 `CONFIGS["alpha__top_half"]` + `final/features.py`）：
  - 團隊 F0 的 21 欄，拿掉 `nasdaq_return`、`sp500_return`、`taiex_return`、`vix_normalized`、`day_of_week`，剩 16 欄。
  - 11 個 t−1 K 線／VSA 欄：`body_ratio`、`signed_body_ratio`、`upper_shadow_ratio`、`lower_shadow_ratio`、`intraday_return_mag`、`churn_body`、`vsa_absorption`、`vol_lower_pinbar`、`vol_marubozu_thrust`、`dist_20d_high`、`dist_20d_low`。
  - 4 個截面欄：`excess_return_1d`，以及 `intraday_return_1d`、`relative_volume_20d`、`foreign_net_buy_ratio` 在當天 100 檔中的百分位排名。
- **前處理**（`FinalPreprocessor`）：
  - 用訓練資料的中位數補值，再 StandardScaler。
  - `stock_id` 做 one-hot（`handle_unknown=ignore`）。
- **法人時差**：
  - 協議版用 t−2。
  - 每日版用 t−1（`daily/daily_retrain.py` 的 `features_t1`）。
- **8-A 融資融券＋當沖 10 欄**（t−1；`stage8/s8_a_retail_flows.py` 的 `MARGIN`、`DAYTRADE`、`retail_features`）：
  - 融資變化比、融資 5 日變化、融資使用率、券資比、融券變化比。
  - 當沖比、當沖比 / 20 日均、當沖買賣差。
  - 另有 2 個當天排名。
- **8-C 威科夫 8 欄**（t−1，只用價量；`stage8/s8_c_wyckoff.py` 的 `WYCKOFF`、`wyckoff_features`）：
  - `effort_result_ratio_3d`、`price_deceleration`、`wyckoff_spring`、`wyckoff_upthrust`。
  - `no_supply_3d`、`clv_3d`、`coiling_compression`、`rank_clv_3d`。
- **8-B 借券 sbl**：`stage8/s8_b_twse_groups.py`。
- **決策規則**：
  - natural = 平均分數 > 0 填 1。
  - top_half = 每天分數最高的 25 檔填 1。

---

## 4. 目前最好的 10 個方法

排序依據：

- 第 1～8 名是 **Phase 2 每日類型**，依 Live 52 天總分排序。Live 最接近 Phase 2 的計分方式。
- 第 9～10 名是 **Phase 1／凍結類型**，依 Phase 1 回算分數排序。
- CV 一併列出，判斷時兩者都要看。

| # | 方法 | 規則 | CV（三年平均） | Live 52 天總分 | Phase 1 回算 | 狀態 |
|---:|---|---|---:|---:|---:|---|
| 1 | α + 法人 t−1 + 8-A + **威科夫**，每日重訓 | natural | 0.000976（+0.000043，12/15 Keep） | **+0.2025** | 凍結版 top_half 0.002140 | 候選；11/24 起建議採用（第 6 節） |
| 2 | #3 與 #1 的**分數平均** | natural | 0.000968（+0.000035，14/15 Keep） | +0.2006（比 #3 多 +0.0098，SE 0.0049） | — | 候選；SE 最小、最穩 |
| 3 | α + 法人 t−1 + 8-A，每日重訓 | natural | 0.000933 | +0.1908 | 每月重訓 natural 0.001267 | **11/19～11/23 每日上傳的版本** |
| 4 | α + 法人 t−1 + 8-A + 借券 + 威科夫 | natural | **0.001001**（12/15 Keep） | +0.1838 | 凍結版 top_half 0.001617 | CV 最高的 RF，live 和 Phase 1 較差 |
| 5 | α + 法人 t−1 + 8-A + 借券 | natural | 0.000990（13/15 Keep） | +0.1822 | 凍結版 top_half 0.001807 | 同上 |
| 6 | α + 法人 **t−2** + 8-A + 威科夫 | natural | 未跑 | +0.1798 | — | 符合協議的法人時差 |
| 7 | α + 法人 t−2 + 8-A | natural | 0.000906 | +0.1693 | 0.002087（seed 42） | 符合協議的法人時差 |
| 8 | 5-D：α + 法人 t−1（無 FinMind） | natural | 0.000840 | +0.1651 | 每月重訓 0.000544 | 11/18 上傳的版本 |
| 9 | **Phase 1 最佳**：凍結 α + 8-A，法人 t−2，2020–2025 訓練一次，seed 42 | top_half | 0.000931（seed 平均 0.000977） | — | **0.002357**（5 seed 平均 0.002237） | Phase 1 目前最高分檔 |
| 10 | `final/` 凍結 `alpha__top_half`（E4） | top_half | 0.000812 | +0.1184（Stage 7） | 0.001487 | 11/16、11/17 上傳；`regressor__top_half` 是只用 F0 的姊妹版（CV 0.000785，Live +0.1402，Phase 1 0.000869） |

### 4.1 各方法的流程與執行

#### #1　α + 法人 t−1 + 8-A + 威科夫（每日）

**流程：**

1. 讀 `data/` + `data_new/`，並清掉 −1 假交易日。
2. 建 α 基本特徵，法人用 t−1。
3. 合併 8-A 的 10 欄（`data_finmind/margin.csv`、`daytrade.csv`）。
4. 合併威科夫 8 欄。
5. 用到前一交易日為止的全部 100 檔資料訓練 5 seeds。
6. 平均分數 > 0 填 1，輸出 50 筆。

**執行：**

```bash
uv run python -m members.jianxuan.stage9.update_finmind --start <7 天前> --end <t-1> --only margin daytrade
uv run python -m members.jianxuan.stage8.daily_retail_wyckoff --date <t> --update-dir data_new \
    --output submissions/jianxuan_rf_daily_retail_wyckoff_<t>.csv
```

**重現 CV 和 Live：**

```bash
uv run python -m members.jianxuan.stage8.s8_c_wyckoff --against daily
uv run python -m members.jianxuan.stage9.s9_live --specs wyckoff
```

- CV 結果在 `results/jianxuan_stage8_c_daily_v1/`。
- Live 結果在 `results/jianxuan_stage9_live_v1/live_table.csv`。

#### #2　#3 與 #1 的分數平均

**流程：**

1. 分別跑 #3 和 #1。
2. 把兩個 `.scores.csv` 的 `score` 欄依 `stock_id` 平均（Stage 9 用的是原始分數平均，不是排名平均）。
3. 平均後 > 0 填 1。

**程式：**

- `stage9/s9_eval.py`（spec `ens_base_wyckoff`）。
- 每日版目前沒有獨立腳本。合併方式見第 6 節的指令。

#### #3　α + 法人 t−1 + 8-A（11/19 起每天上傳的版本）

**執行：**

```bash
uv run python -m members.jianxuan.stage8.daily_retail --date <t> --update-dir data_new \
    --output submissions/jianxuan_rf_daily_retail_<t>.csv
```

**重現 CV：**

```bash
uv run python -m members.jianxuan.stage8.s8_a_retail_flows
```

- 結果在 `results/jianxuan_stage8_a_v1/`。

**輸出檔案：**

- `.csv`：上傳用。
- `.scores.csv`：每檔的平均分數。
- `.json`：訓練到哪天、訓練列數、填 1 的檔數。

#### #4、#5　加借券 sbl（加或不加威科夫）

**重現：**

```bash
uv run python -m members.jianxuan.stage8.s8_b_twse_groups    # 約 40 分鐘
uv run python -m members.jianxuan.stage8.s8_d_combined       # 約 15 分鐘
uv run python -m members.jianxuan.stage8.live_period_stage8  # 約 35 分鐘
```

- 需要 `data_finmind/sbl.csv`。
- 沒有每日腳本。要做的話照 `daily_retail_wyckoff.py` 的寫法，多 merge 一個 sbl 特徵組即可。
- **注意：** 加借券後 CV 最高，但 Live 和 Phase 1 都比 #1 低。這和 Stage 9 的結論一致：CV 上的小幅領先常常延續不到之後的期間。

#### #6、#7　法人 t−2 版本（符合協議的時差）

- Live 數字來自 `stage8/live_period_stage8.py`。
- #7 的 CV 來自 `stage10/` 的 RF natural 對照組。
- 這兩個是 Live 期間最好的「法人時差符合協議」的模型。報告若要寫符合協議的版本，可以用這兩個。

#### #8　5-D：α + 法人 t−1

**執行：**

```bash
uv run python -m members.jianxuan.daily.daily_retrain --date <t> --update-dir data_new \
    --output submissions/jianxuan_rf_daily_alpha_t1_<t>.csv
```

**重現 CV：**

```bash
uv run python -m members.jianxuan.stage5.s5_d_institutional_t1
```

**背景：** 法人 t−1 的 rank IC 在兩期都穩定，t−2 在 2023 年後會變號。這是改用 t−1 的根據。

#### #9　Phase 1 最佳檔（0.002357）

**流程：**

1. 用凍結 `alpha__top_half` 的設定，加上 8-A 的 10 欄，法人用 t−2。
2. 只用 2020–2025 的資料訓練一次，seed 42。
3. 對 6/1～9/30 每天取分數前 25 檔填 1。

**執行：**

```bash
uv run python -m members.jianxuan.stage8.phase1_frozen_retail   # 約 10 分鐘
```

- 輸出檔是 `submissions/jianxuan_rf_final_alpha_retail_phase1.csv`。
- `stage10/` 試過 XGBoost、LightGBM、CatBoost（迴歸和排名目標）以及各種混合，都沒有超過這個檔。

#### #10　`final/` 凍結模型（協議流程的交付版）

```bash
uv run python -m members.jianxuan.final.cv            # 重現 CV -> results/jianxuan_rf_final_cv_v2/
uv run python -m members.jianxuan.final.save_model    # 2020–2025 訓練並存檔 -> results/jianxuan_rf_final_artifact_v3/
uv run python -m members.jianxuan.final.predict --config alpha__top_half --template <範本> \
    --update-dir data_new --output submissions/<名稱>.csv
```

### 4.2 不在前 10 名、但 Codex 要知道的

| 方法 | CV | Live／Phase 1 | 結論 |
|---|---:|---|---|
| LightGBM a（31 葉、600 棵、lr 0.02），每日輸入 | **0.001054**（CV 最高） | Live −0.0523（SE 0.0299） | CV 過擬合的典型例子 |
| 現用模型 + LightGBM a 平均 | 0.001049（15/15） | Live −0.0206 | 同上 |
| RF + CatBoost YetiRank（Phase 1 設定，`stage10/`） | 0.000976（+0.000045，12/15） | Phase 1 0.002126 < 0.002357 | Drop |
| RF leaf 50、max_features 0.2 | 0.001000 | Live −0.0118 | Drop |
| 個股期貨日盤（OI、量比、基差） | +0.000021（10/15 Keep） | **Live 沒跑** | 可以補跑 |

---

## 5. 實驗總表（全部做過的，不要重複）

### 5.1 主線 E1～E4（CV 三年平均）

| 階段 | 改動 | CV | 結論 |
|---|---|---:|---|
| E1 | RF 分類器，`p_up > 0.5`，F0 | 0.000329 | 幾乎全猜跌 |
| E2 | 改迴歸器，預測 clip 後的日內報酬；另做 27 組格搜 | 0.000583 | 採用 |
| E3 | 加 K 線／VSA 特徵，改 α 目標 | 0.000781 | 採用 |
| E4 | top_half 規則：regressor 0.000785、α 0.000812 | 0.000812 | 凍結成 `final/` |

### 5.2 E5～E7 與 Stage 0～7（全部 Drop，除了 5-D）

| 階段 | 改動 | 結果 |
|---|---|---|
| E5 | 產業 one-hot、減產業平均 | +0.000005～+0.000017，未採用 |
| E6 | 前一晚美股類股（SOX、XLK、XLF、IYT、SPY） | −0.000025～−0.000085 |
| E7 | 近期樣本加權、只用近 2～3 年 | −0.000054～−0.000103 |
| 0 | 稽核：F0 和原始資料重算的結果一致；誤差分析 | 完成 |
| 1 | 修 −1 假交易日；目標除以 ATR | 修 bug；目標改法 Drop |
| 2 | Permutation／共線性刪特徵 | Drop |
| 3 | 法人 5 日累計、風險描述、自營商、TX_OI、KOSPI | 全 Drop |
| 4 | rank 混合、Ridge、MLP、與 XGBoost／LSTM 混合、Chronos-Bolt | 全 Drop（波動降低，平均沒提高） |
| 5-A | 模型放多久會變舊 | 沒測到衰退 |
| **5-D** | **法人 t−1** | **α 0.000871（top_half），Keep** |
| 6 | 全部改用 natural 規則重算 | α 仍最好 |
| 7 | 訓練到 8/31，Live 計分 | 5-D α natural 最好（+0.1555／51 天） |

### 5.3 Stage 8（FinMind，CV：natural／top_half）

| 實驗 | natural | top_half | 判定 |
|---|---:|---:|---|
| 對照：α + 法人 t−1 | 0.000840 | 0.000871 | — |
| 8-A 融資融券 + 當沖 | 0.000933 | 0.000977 | Keep |
| 8-B 借券 | 0.000990 | 0.001028 | Keep |
| 8-B 估值、暫停先賣後買、除權息 | ≈0.00093～0.00095 | — | Drop |
| 8-C 威科夫 | 0.000976 | 0.000969 | natural Keep |
| 8-D 全部 | 0.001001 | 0.001019 | natural Keep |

### 5.4 Stage 9（相對現用模型 #3；細節見 `stage9/README.md`）

- **只有 +威科夫，以及它和現用模型的平均，CV 和 Live 都贏。**
- LightGBM、CatBoost、調 `max_features`：CV 贏，Live 全輸。
- 這些都變差：
  - 波動特徵
  - 調整 clip 範圍
  - 目標除以 ATR
  - 樣本權重 1/ATR
- 決策規則全部輸給 natural：top_half、門檻、檔數上限、波動中性、高 ATR 或大跳空強制覆寫。
- natural 和 top_half 哪天比較好，無法在 09:00 前判斷（|Spearman| ≤ 0.05）。

### 5.5 Stage 10（Phase 1 凍結設定上的 GBDT）

- 試過 XGBoost、LightGBM、CatBoost，迴歸和排名目標（YetiRank、LambdaRank、pairwise）都有，也試了混合。
- 沒有任何一個在 Phase 1 超過 RF 的 0.002357。

### 5.6 已知模型行為（寫報告和設計新實驗用）

- **分數大半來自「做多低波動、做空高波動」。**
  - 依 ATR 五分位由低到高，填 1 的比例是 94%、82%、46%、15%、13%。
  - 任何削弱這個傾向的做法都會變差。
- **不是 beta 中性。**
  - 每日貢獻對大盤漲跌的斜率約 −0.3。
  - 大盤大跌的日子賺，大漲的日子賠。
- **最差的 100 列（0.28%）吃掉總分約 30%。**
  - 其中 26% 有超過 2% 的開盤跳空，09:00 前不知道。

---

## 6. 每日 Phase 2 流程（今晚為 11/24 實際跑過）

```bash
# 1) 18:00 以後：從課程資料服務下載完整更新，覆蓋到 data_new/（market/ + global/）
#    檢查最後一天的法人欄位不是 −1（程式也會檢查）
# 2) FinMind 補到 t−1（晚上公布，建議 21:00 以後）
uv run python -m members.jianxuan.stage9.update_finmind --start <約 7 天前> --end <t-1> --only margin daytrade
# 3) 兩個模型（各約 3～4 分鐘）
uv run python -m members.jianxuan.stage8.daily_retail         --date <t> --update-dir data_new --output submissions/jianxuan_rf_daily_retail_<t>.csv
uv run python -m members.jianxuan.stage8.daily_retail_wyckoff --date <t> --update-dir data_new --output submissions/jianxuan_rf_daily_retail_wyckoff_<t>.csv
# 4)（選用）#2 平均版：見下方 python 片段
# 5) 對照官方範本的表頭和股票順序，09:00 前上傳，並到 Submission Status 確認
```

#2 平均版的合併片段：

```python
import pandas as pd
t = "<t>"
a = pd.read_csv(f"submissions/jianxuan_rf_daily_retail_{t}.scores.csv", dtype={"stock_id": str})
b = pd.read_csv(f"submissions/jianxuan_rf_daily_retail_wyckoff_{t}.scores.csv", dtype={"stock_id": str})
m = a.merge(b, on=["date", "stock_id"], suffixes=("_a", "_b"))
m["score"] = (m["score_a"] + m["score_b"]) / 2
order = pd.read_csv(f"submissions/jianxuan_rf_daily_retail_{t}.csv", dtype=str)["id"]
y = m.set_index("stock_id").loc[order, "score"].gt(0).astype(int)
pd.DataFrame({"id": order, t: y.values}).to_csv(f"submissions/jianxuan_rf_daily_ens_{t}.csv", index=False)
```

### 11/24 實際執行結果（2026-11-23 23:30 前後）

- 資料狀態：`data_new/` 到 11/23，最後一天的法人欄位正常；FinMind 融資融券和當沖到 11/23，100 檔都有。
- 每個模型 5 seeds 約 3.5 分鐘。

| 檔案 | 方法 | 填 1 檔數 |
|---|---|---:|
| `submissions/jianxuan_rf_daily_retail_2026-11-24.csv` | #3 | 20 |
| `submissions/jianxuan_rf_daily_retail_wyckoff_2026-11-24.csv` | #1 | 20 |
| `submissions/jianxuan_rf_daily_ens_2026-11-24.csv` | #2 | 20 |

- #1 和 #2 的 50 格完全相同。
- 它們和 #3 有 48/50 格相同。
- #1 和 #3 兩組分數的相關係數是 0.987。

### Phase 2 已上傳檔的實際分數（用 `data_new/` 的調整後價格自算，可能和官方略有差異）

| 日期 | 上傳版本（依紀錄） | 填 1 檔數 | 分數 | All-0 |
|---|---|---:|---:|---:|
| 11/16 | 凍結 α top_half（延伸到 8/31 版） | 25 | +0.010357 | +0.045772 |
| 11/17 | 凍結 α top_half（延伸到 8/31 版） | 25 | +0.003570 | −0.001593 |
| 11/18 | #8 每日 α 法人 t−1 | 13 | +0.009091 | +0.013768 |
| 11/19 | #3 每日 + 8-A | 25 | +0.009300 | +0.041460 |
| 11/20 | #3 | 20 | +0.006750 | +0.032228 |
| 11/23 | #3 | 32 | +0.007109 | −0.025252 |

- 11/16 也可能上傳的是只訓練到 2025 的版本，那份是 +0.003964。實際上傳哪一份請以 Submission Status 為準。
- 這幾天大跌較多，All-0 經常高於模型。這是市場方向造成的，不是選股能力。

---

## 7. 給 Codex 的建議任務（依優先順序）

### A. 驗證

1. 跑 `uv run python -m unittest discover -s tests -v`，確認 `tests/test_jianxuan_*` 全部通過。
2. 用 `stage8/live_period_stage8.py` 重跑一次 #1／#3 的 Live 總分，確認 seed 42 和 `results/` 的數字一致（之前的差異在 1e-18 等級）。
3. 為 `stage8/daily_retail_wyckoff.py` 加擾動測試：把第 t 天的價格改成 99999，第 t 天的特徵不能變。
4. 檢查 `data_finmind/` 最後日期是否等於 t−1，以及最新一天 8-A 欄的缺值比例。`daily_retail` 會印出缺值比例。

### B. 新實驗

每一個都要事先寫死設定，用 `stage1/common.py` 的 CV 加 Keep/Drop，再跑 Live 當參考。

1. **個股期貨日盤 Live**：CV 已 Keep（+0.000021），只差 Live 沒跑。
   ```bash
   uv run python -m members.jianxuan.stage9.s9_live --specs <futures spec>
   ```
   spec 名稱見 `stage9/common9.py`。
2. **`max_features=0.4` 格搜**（Stage 9 跳過的 5 組）：
   ```bash
   uv run python -m members.jianxuan.stage9.s9_cv --specs rf_l25_f04 rf_l50_f04 rf_l100_f04 rf_l200_f04 rf_l400_f04
   uv run python -m members.jianxuan.stage9.s9_eval
   ```
3. **目標設計**（都沒試過）：
   - 減產業平均後再 clip。
   - 截面排名目標。
   - 直接最佳化 `(2ŷ−1)·r` 的損失。
4. **更多特徵子集模型的分數平均**：目前只試過 2 個模型平均，它在 Live 的 SE 最小。
5. **GDELT 新聞情緒**：`stage9/fetch_gdelt.py` 已寫好，之前被 429 限流。
6. **只用 50 檔訓練的消融**：協議列為可選研究，還沒做過。

### C. 報告素材

報告要求至少 4 種方法。以下都有 CV 數字（`stage6/README.md` 有同一張表）：

| 方法 | CV |
|---|---:|
| RF α | 0.000812 |
| Ridge α | 0.000609 |
| MLP | 0.000617 |
| XGBoost（組員） | 0.000581 |
| LSTM（組員） | 0.000655 |
| Chronos-Bolt | 0.000413 |

---

## 8. 檔案位置速查

| 內容 | 路徑 |
|---|---|
| 每日（現用 #3） | `members/jianxuan/stage8/daily_retail.py` |
| 每日（#1 威科夫） | `members/jianxuan/stage8/daily_retail_wyckoff.py`（2026-11-23 新增） |
| 每日核心（訓練、檢查、輸出） | `members/jianxuan/daily/daily_retrain.py` |
| 凍結模型 | `members/jianxuan/final/` |
| 特徵組 | `final/features.py`、`stage8/s8_a_retail_flows.py`、`stage8/s8_c_wyckoff.py`、`stage8/s8_b_twse_groups.py`、`stage9/common9.py` |
| CV 迴圈與 Keep 規則 | `members/jianxuan/stage1/common.py` |
| 結果 | `results/jianxuan_stage8_*_v1/`、`results/jianxuan_stage9_{cv,live}_v1/`、`results/jianxuan_stage10_v1/` |
| 各階段英文紀錄 | `members/jianxuan/{e1..e7,stage0..stage10}/README.md` |
| 上傳檔 | `submissions/`（gitignored） |
