# 預註冊 v2：Stage 12 — Incremental Alpha Discovery

- 狀態：**已登記（2026-12-03 使用者決定選項 B）**。SHA-256 記於同目錄 `PREREG_STAGE12_ALPHA_v2.sha256`；此後任何修改都屬偏離，須另寫 v3。
- v1（`PREREG_STAGE12_ALPHA.md` 與其 `.sha256`）原檔保留不動。本檔「v1 原文」分隔線以下是 v1 全文的逐字複本。
- 本次只修訂一件事（下節）。下節與 v1 原文牴觸之處以下節為準；其餘條款全部照 v1。

## 修訂說明（v1 → v2）

**修訂時點。** 登記本版時，尚未產生任何 12B、12C、12D 的快篩 IC 或 RF CV 分數。修訂前只檢查過輸入資料的日期對齊與缺值覆蓋率。

**原因。** 課程 `data/global/global_data.csv` 存在日期錯位與台股休市缺漏：

- `^IXIC`、`^GSPC`、`^VIX` 在日期 d 那一列放的是上一列日期的收盤（以 2025-12-31 以前的資料用 SPY 比對 `^GSPC` 確認）；
- 因此台股休市日的美股交易在這三欄完全看不到，依 v1 實作只能留缺值；
- 結果是 12B 的衝擊向量在 2021–2025 的 1,214 個台股交易日中有 150 天（約 12%，多在連假之後）缺值。

**修訂內容。**

1. 12B 衝擊向量的 `^IXIC`、`^GSPC`、`^VIX` 三個維度，改由靜態快取取得，不再讀 `global_data.csv`。
2. 下載方式與 v1 §3.2 的外部資料快取相同：
   - `uv run --with yfinance`（暫時環境，不改 `.venv`、`pyproject.toml`、`uv.lock`），`auto_adjust=True`，期間 2019-11-01 起；
   - 請求的結束日即排除 2026 年，解析後再截到美股日期 <= 2025-12-31；
   - 每檔存為 `results/jianxuan_shadow/stage12/data_ext/<ticker>.csv`，並在 `data_ext/manifest.csv` 記錄 ticker、列數、起訖日、SHA-256、下載 UTC 時間與 yfinance 版本；
   - 只補抓這三檔。v1 已快取的 TSM、NVDA、AMD、AAPL 不重抓；覆寫 manifest 前先備份舊檔。
3. 補抓清單因此由 v1 的 4 檔擴為 7 檔（TSM、NVDA、AMD、AAPL、`^IXIC`、`^GSPC`、`^VIX`）。
4. 不變的部分：10 個衝擊維度與順序、§1.2 的日期對齊規則（美股日期落在 [prev_TW(t), t−1]）、缺值不前向填補、窗長 250（至少 120）、λ = 1.0、特徵定義、快篩、升級門檻與淘汰規則、多重比較 m = 3。
5. BASE（含 F0）不受本修訂影響，未改動。

---

# ═══ 以下為 v1 原文（逐字保留） ═══

# 預註冊：Stage 12 — Incremental Alpha Discovery

- 狀態：**已登記（2026-12-03 使用者拍板 §9 七項）**。SHA-256 記於同目錄 `PREREG_STAGE12_ALPHA.sha256`；此後任何修改都屬偏離，須另寫 v2。
- 實驗範圍：資料層 **12B、12C、12D**（12A 已取消，見 §3.1），以及條件啟動的模型層 12E。
- 唯一基準：retail α RF（natural）。5 日 embargo、deploy-first 的 CV 為 0.000968（purged）／0.000970（original），兩者都由 `research_ab_pipeline` 從 5 個 seed 的保存分數重建，與 Stage 11 `summary.csv` 完全一致。
- 範圍：
  - 新程式只放 `members/jianxuan/shadow/stage12/`，輸出只放 `results/jianxuan_shadow/stage12/`。
  - 不修改 `submissions/`、`stage8/daily_retail.py`、`stage9/update_finmind.py`、`AGENTS.md`、`members/jianxuan/final/`，也不動任何 Stage 11 或 Round 1 產物。
  - 不執行 `final/holdout.py`。
- 資料隔離：
  - 沿用 `abcd_inner.load()`：解析後立即截到 date ≤ 2025-12-31。
  - FinMind 先截斷成暫存複本再計算特徵；外部資料同樣在解析後截斷。
  - 每次執行都 assert 最大日期。
- 只用 2023–2025 嵌入式 CV。Phase 1、競賽期（2026-11-16 至 12-24）與 SDAI Live Private Data 期（11-30 至 12-24）一律不重播，也不得作為任何選擇的依據。

## 0. Stage 11 與更早實驗的去重結論（決定本預註冊的範圍）

### 0.1 已實作並測過的特徵

都是以 retail α RF 為基準，加入對應特徵組。數字為 deploy-first CV；「Keep」依 Stage 1 seed-first 15 組規則。

| 區塊 | 程式 | 欄位 | purged CV | original CV | 結論 |
|---|---|---|---:|---:|---|
| `tug` 隔夜／日內分解 | `stage11/features_s11.py:8` | overnight_ret_1d、cum_overnight_5d／20d、cum_intraday_5d／20d、tug_of_war_20d、rank_tug_of_war_20d（全部 shift 1，只用 ≤ t−1） | 0.000956（7/15，Drop） | 0.001023（11/15，Drop：某年 −0.000053） | **已測、無穩健增益** |
| `structure` | `stage11/features_s11.py:10` | stock_ema21_bear_reject、trendline_break_zscore_20d | 0.000994（10/15，Keep） | 0.000929（10/15，Keep） | 兩協定方向相反；配對 95% 下界皆 < 0 |
| `futures` **個股期貨**（不是台指期） | `stage9/common9.py:54,115` | fut_oi_change、fut_oi_rel20、fut_volume_ratio、fut_basis_change（日盤 position，shift 1） | 0.000970（7/15，Drop） | 0.000977（10/15，Keep） | **已測、無穩健增益** |
| `multiview`（rf + wyckoff + tug 平均） | `stage11/literature/run.py` | 分數平均 | 0.000976（Drop） | 0.000991（Keep） | 無穩健增益 |
| `two_view`（rf + wyckoff 平均） | `run.py` | 分數平均 | 未進 summary | — | 只有中間分數 |
| `wyckoff` 量價結構 | `stage8/s8_c_wyckoff.py:40` | effort_result_ratio_3d、price_deceleration、spring／upthrust、no_supply_3d、clv_3d、coiling_compression、rank_clv_3d | Stage 9 original 0.000976（12/15 Keep） | — | CV 小幅正，Phase 1 與 live 變差 |
| `vol` | `stage9/common9.py:52` | rank_atr、atr_rel60、rank_abs_ret、gap_1d、rank_abs_gap | Stage 9 0.000918（6/15，Drop） | — | 已測、無效 |
| `sbl` 借券 | `stage8/s8_b_twse_groups.py:48` | 4 欄 | Stage 8 0.000990（Keep） | — | CV 正、Phase 1／live 變差；時間戳有疑慮（§1.3） |
| `revenue` 月營收 | `stage9/common9.py:81` | 6 欄 | Drop | — | **停用**：Stage 10 稽核發現發布時間對齊錯誤 |
| E5 產業 | `e5/train_e5.py` | 產業 one-hot；5 個 F0 欄位減同產業平均（**含自身**，100 檔） | 舊 E2 基準：+0.000005 至 +0.000017（top_half） | — | 舊基準下無增益 |
| E6 美股產業 | `e6/train_e6.py` | 以產業對應 1 個美股代理（SOX、XLK、XLF、IYT、SPY）的隔夜報酬、日內報酬、相對 SPY；靜態對應、無個股 β | 舊基準：−0.000025（top_half） | — | 美股衝擊被台股**開盤跳空**吸收：與開盤跳空相關 +0.46，與開到收報酬相關 −0.045 |
| BASE 已含 | `final/features.py:23-29` | body／上下影線比例、churn_body、vsa_absorption、dist_20d_high／low、excess_return_1d、rank_*；F0 含 relative_volume_20d、relative_amount_20d、price_range_1d、intraday_return_1d | — | — | 12D 不得重複放入 |

### 0.2 本階段與既有實作的差異

- **12A（已取消）**：與 `tug` 大幅重疊。RF 對單一欄位的單調轉換不變，所以 log 與 `expm1(Σlog)` 對 RF 等價。
  - `overnight_ret_{1,5,20}d` 與 `intraday_ret_{5,20}d` 等同既有的 `tug` 欄位。
  - `intraday_ret_1d` 等同 F0 的 `intraday_return_1d`（已在 BASE），`overnight_ret_1d` 也等同 `vol.gap_1d`。
  - 真正新增的只有 `tug_of_war_5d`、`overnight_vol_20d`、`intraday_vol_20d`。使用者決定取消 12A，把多重比較預算留給 12B–12D。
- **12B**：E6 是「產業對應的單一代理、直接餵報酬」。12B 改為「個股滾動 β × 多維海外衝擊，再橫斷面去平均」，以日內報酬為迴歸目標，而且不把 z_t 本身餵給模型。**屬不同作法、未測過。**
- **12C**：E5 的產業相對特徵**含自身**、只有 5 欄、基準不同。12C 排除自身，並新增 peer 籌碼、breadth、dispersion、龍頭 lead-lag。**部分重疊，主要部分未測過。**
- **12D**：上下影線、relative_volume、turnover 類（relative_amount_20d）與 CLV（wyckoff.clv_3d）已存在，**剔除**。新增的是 amihud_20d、illiquidity_rank、return_volume_corr_20d、price_volume_divergence、range_expansion_1d，以及合規的籌碼分歧與壓力（§3.4）。

## 1. 資料盤點與 09:00 可得性

### 1.1 本機既有資料

| 資料 | 位置 | 期間 | 用於 |
|---|---|---|---|
| 台股還原 OHLCV、法人、技術指標（100 檔） | `data/market/`、`data_new/market/` | 2020-01-02 至 2026-12；本研究截到 2025-12-31 | 12B（日內報酬目標）、12C、12D |
| global：^VIX、^IXIC（Nasdaq Composite，**不是** Nasdaq 100）、^GSPC、^TWII、^KS11、TX_OI（意義未記錄） | `data/global/`、`data_new/global/` | 2020-01-03 起 | 12B |
| 美股代理：^SOX、XLK、XLF、IYT、SPY（yfinance，auto_adjust） | `data/processed/us_sector_daily.csv` | 2019-11-01 至 2026-09-04，2026-11-12 下載 | 12B（CV 期間足夠） |
| TWSE 官方產業分類（100 檔全覆蓋，24 個產業；Top50 有 16 個產業，其中 8 個只有 1 檔） | `data/processed/tw_stock_industry.csv` | 2026-11-12 下載 | 12C |
| FinMind：margin、daytrade、sbl、per、dividend、revenue | `data_finmind/` | 至 2026-11-30 | 12D 籌碼 |
| FinMind 個股期貨（日盤 716,877 列、夜盤 after_market 5,707 列） | `data_finmind/futures.csv` | 至 2026-11-19 | 不使用（已測） |

### 1.2 缺漏與 09:00 前可得性

| 項目 | 本機 | 09:00 前可得性 | 預設 |
|---|---|---|---|
| S&P 500、Nasdaq Composite、VIX | 有 | 美股 16:00 ET 收盤 = 台北 04:00（夏令）／05:00（冬令），兩者都早於 09:00 | 用 |
| SOX、XLK、XLF、IYT、SPY | 有（至 2026-09-04） | 同上 | 用 |
| Nasdaq 100（^NDX） | 缺 | 同上 | **不使用**：與本機 ^IXIC 高度共線，不補抓 |
| TSM ADR、NVDA、AMD、AAPL | 缺，**依 §3.2 補抓成靜態快取** | 同上；TSM ADR 與 2330 價差含匯率與溢價 | 用 |
| USD/TWD | 缺 | 台北外匯市場 16:00 收盤，t−1 收盤可得；yfinance `TWD=X` 的時間戳不是台北盤，夜間 NDF 沒有免費且可驗證的來源 | **排除** |
| 台指期（TX）夜盤 | 缺（FinMind 檔只有個股期貨） | TAIFEX 夜盤 15:00 至次日 05:00 結束，可得；但 FinMind 夜盤列的日期標記（開始日或結束日）尚未驗證，`stage9/common9.py:131` 的註解只是假設 | **排除** |

**海外衝擊的日期對齊（寫死）。** 美股交易日 d 的收盤在台北時間 d+1 日 04:00 或 05:00，所以凡是美股日期 d ≤ t−1（日曆日）的收盤，在台股 t 日 09:00 前都已知。

- 新資訊 z_t 定義為：美股日期落在 [prev_TW(t), t−1] 之間的所有交易日的 log 報酬總和。prev_TW(t) 是台股 t 的前一個交易日。
- 這樣處理後：
  - 台股連假時，期間的美股報酬會累加；
  - 美股休市時，z_t = 0，並設旗標 `us_closed=1`；
  - 夏令時間不影響（兩種收盤時刻都早於 09:00）；
  - 美股提早收盤（13:00 ET）同樣早於 09:00。
- 若有任一對應的美股日期 ≥ t，立即報錯（這種情況不可能合法）。

### 1.3 籌碼資料的發布時間與排除

| 來源 | 實際發布時間（Stage 10 稽核） | 本機有沒有逐日到達時間戳 | Stage 12 預設 |
|---|---|---|---|
| 三大法人（課程檔） | 約 16:00–18:00；曾記錄 15:52 缺、18:18 有 | 沒有 | 只用 t−1（與 BASE 相同的風險，**允許**，標記為最終版、非當時版本） |
| 融資融券（FinMind） | 約 21:00 | 只有 12/01 起的 manifest | t−1，**允許**（已在 BASE） |
| 當沖（FinMind） | 約 21:30；TWSE 說明可更正至 T+2 | 同上 | t−1，**允許**（已在 BASE），標記修訂風險 |
| 借券 SBL | 約 21:00 | 無；**11/27 的視窗使用了事後取得的 11/26 歷史快照**（`results/jianxuan_stage11_mac_screen_1127/summary_report.md:3`） | **排除** |
| 月營收 | 公司公告時間不一 | 無；Stage 10 稽核發現對齊錯誤 | **排除** |
| GDELT 新聞 | — | `gdelt.csv` 已不在本機 | **排除** |
| 產業分類 | 2026-11-12 的版本套用到全部歷史 | — | 允許；**報告必須明確標註為已知限制**（歷史重分類造成的輕微前視） |

## 2. 共通設定

- **模型**：RF 與 BASE 的超參數完全不變（`RF_PARAMS`、target = 截斷 ±0.04 的 demeaned α、`FinalPreprocessor`）。每組只在 BASE 之外**多加一個 feature block**，一次一組，不疊加。
- **評估**：
  - purged（主）與 original（只看方向）兩種協定，3 個驗證年 × 5 個 E1 seed。
  - deploy-first：5 seed 平均連續分數，> 0 判 1。
  - 外層 RF 用 `abcd_inner.fit_predict` 相同路徑重擬合。新特徵欄位在 100 檔上以 t−1 計算。
- **重現檢查**：任何 block 執行前，以空 block 重跑 purged 2023 seed 42，必須與 `controls_42.pkl` 一致（≤ 1e-12）。
- **時間對齊檢查**：每個 block 都要通過 PIT 擾動測試（沿用 `shadow/audit_pit.py` 的方法）。把 t 日所有原始輸入（含外部資料）乘以 1.37 再加 0.11 後：
  - t 日的特徵必須逐格不變；
  - t+1 日的特徵必須改變，證明擾動確實流入。

## 3. 四組 Data-centric 實驗

記號：s 為個股交易日索引，所有輸入 s ≤ t−1。O、C、H、L、V、A 分別為還原開盤、收盤、最高、最低、成交股數、成交金額。

### 3.1 12A：已取消

Stage 11 的 `tug` 已涵蓋隔夜／日內分解並判定無穩健增益（§0.1），12A 的欄位中只有 3 欄是新的。使用者決定取消 12A，不擬合、不評分，也不計入多重比較家族。

### 3.2 12B：個股海外曝險（Stock-Specific Global Exposure）

- **衝擊向量 z_t**：依 §1.2 的對齊規則計算，固定 10 維：
  - 本機：SOX、IXIC、GSPC、XLK、XLF 的 log 報酬，VIX 的 log 變化；
  - 補抓：TSM（ADR）、NVDA、AMD、AAPL 的 log 報酬。
- **外部資料快取（寫死）**：
  - 以 `uv run --with yfinance` 執行下載（只裝在該次指令的暫時環境，不改 `.venv`、`pyproject.toml`、`uv.lock`）；
  - `auto_adjust=True`，期間 2019-11-01 起，下載後立即截到美股日期 ≤ 2025-12-31；
  - 每檔存為 `results/jianxuan_shadow/stage12/data_ext/<ticker>.csv`，並在 `data_ext/manifest.csv` 記錄 ticker、列數、起訖日、SHA-256、下載 UTC 時間與 yfinance 版本；
  - 之後所有計算只讀這份靜態快取，不再重新下載。若需重抓，舊檔先備份，SHA 不同時須在報告中說明；
  - 本機既有的 `us_sector_daily.csv` 同樣在讀入後截到 ≤ 2025-12-31；
  - 只下載公開歷史價，不傳送任何個人或專案資訊。
- Yahoo 的還原價會隨日後的分割、股利回溯調整。log 報酬不受分割影響，股利調整造成的誤差列為已知限制。
- **迴歸目標**：y_{i,s} = r^ID_{i,s} − (1/N_s)Σ_j r^ID_{j,s}，即日內報酬的橫斷面去平均。依 E6 的證據，海外衝擊主要被開盤跳空吸收，分數卻用開到收報酬，所以用日內報酬當目標。
- **估計**：
  - 每個 t，對每檔股票用滾動 250 個交易日（至少 120）、s ≤ t−1 的資料，以**樣本數正規化 Ridge** 估計 β̂_{i,t−1}；
  - 目標函數為 min (1/n)‖y − Zβ‖² + λ‖β‖²；
  - Z 以同一窗內的均值與標準差標準化，λ = 1.0 固定，不調參；
  - 程式中必須以 `sklearn.linear_model.Ridge(alpha=λ·n)` 實作，並有單元測試核對收縮係數。
- **特徵**：f_{i,t} = β̂_{i,t−1}ᵀ z̃_t，其中 z̃_t 使用同一窗的標準化參數。輸出：
  - `global_exposure`：f̃_{i,t} = f_{i,t} − (1/50)Σ_j f_{j,t}，在 50 檔目標股上去平均；訓練用的 100 檔則以 100 檔去平均；
  - `global_exposure_rank`：當日 PIT rank。
- **禁止**把 z_t 本身、或沒去平均的 f 餵給模型，以免變成大盤方向押注。

### 3.3 12C：GraphLite（固定產業、排除自身）

- **同業定義**：w_{ij} 為 1/|P_i|，其中 P_i 是 100 檔中與 i 同產業、且 j ≠ i 的股票。
  - 若 P_i 為空（單檔產業），改用全部其他 99 檔，並設 `peer_is_market=1`。
  - 所有 x_{j,·} 只取 t−1，法人欄位延遲與 BASE 相同。
- **欄位**：
  - `peer_return_1d`：同業 r^ID_{t−1} 的平均；
  - `peer_return_5d`：同業 Σ_5 log(C_s/C_{s−1}) 的平均；
  - `relative_strength_5d`：自身 5 日報酬減 `peer_return_5d`；
  - `peer_volume_shock`：同業 relative_volume_20d 的平均；
  - `peer_flow_shock`：同業（外資 + 投信淨買）/ 成交量的平均；
  - `industry_dispersion`：同業 r^ID_{t−1} 的標準差，同業少於 2 檔時為 NaN；
  - `peer_breadth`：同業 r^ID_{t−1} > 0 的比例減 0.5；
  - `lead_lag_signal`：同業中 20 日平均成交金額前 3 名（排除自身）的 r^ID_{t−1} 平均，減自身 r^ID_{t−1}。
- 共 8 欄。

### 3.4 12D：微結構與籌碼分歧

- **微結構**（全部來自課程 OHLCV，t−1）：
  - `amihud_20d` = mean_{20}(|log(C_s/C_{s−1})| / A_s)；
  - `illiquidity_rank`：amihud 的當日 PIT rank；
  - `return_volume_corr_20d` = corr_{20}(log(C_s/C_{s−1}), log V_s)；
  - `price_volume_divergence` = rank_t(Σ_5 報酬) − rank_t(log(V̄_5 / V̄_20))；
  - `range_expansion_1d` = (H−L)/C 在 t−1 的值，除以 20 日平均。
- **籌碼**（只用 §1.3 允許的來源，t−1）：
  - `flow_disagreement` = 1 − |sign(外資) + sign(投信) + sign(自營)| / 3；
  - `retail_inst_conflict` = 1[sign(融資餘額變化) ≠ sign(外資 + 投信淨買)]；
  - `flow_pressure_5d` = Σ_5(外資 + 投信 + 自營淨買) / Σ_5 V 的當日 PIT rank。
- 共 8 欄。不得加入其他欄位（禁止整包 Alpha158）。

## 4. 前置快篩：Incremental Alpha Test

- **資料**：只用 `results/jianxuan_shadow/research_abcd/inner_oof/cache/` 中，訓練截止日 ≤ 2022-06-23 的區塊，也就是 2021-01-04 至 2022-12-23 的內層 OOF。這是最早驗證年 2023 之前的資料。與所有驗證年都不重疊，快篩結論對三個 fold 一致適用。
- **把 RF OOF 換算到報酬尺度**：
  - 在上述內層 OOF 上，以無截距 OLS 估計 b：(r_{i,t} − r̄_t) = b·(m_{i,t} − m̄_t) + ε，其中 m 是 5 個 seed 的 RF 平均分數；
  - 若 b ≤ 0，取 b = 0；
  - 殘差 e_{i,t} = (r_{i,t} − r̄_t) − b̂·(m_{i,t} − m̄_t)；
  - 由於 RF 目標是截斷 ±0.04 的 demeaned α，只做這個斜率對齊，不做非線性校正。
- **統計量**：
  - 每個新欄位 k 的日級 IncrementalIC_{k,t} = Spearman(f^k_{i,t}, e_{i,t})，在 50 檔目標股上計算；
  - ICIR = mean / sd；
  - Newey–West（lag 10）的 t 值。
- **通過條件**：block 內至少 1 欄同時滿足以下兩項，才進入 §5 的 RF CV：
  - |NW t| ≥ 2.0；
  - 在 2021 與 2022 兩個子期間內 IC 同號。
- 快篩只用來節省算力，結果全部列報；不通過的 block 仍記錄在案。快篩不使用任何驗證年資料。

## 5. 模型家族實驗 12E（條件啟動）

- **啟動條件**：§3 至少一個 block 通過 §7 的全部升級門檻。否則 12E 不執行。
- **固定特徵**：BASE + 通過的 block。若多個 block 通過，只取 purged D 最大的一個，不疊加。
- **CatBoost**：iterations = 300、depth = 4、learning_rate = 0.03、l2_leaf_reg = 10、random_strength = 1.0，loss = RMSE，target 與 RF 相同，5 個 E1 seed。
- **TabM**：
  - 結構：2 個 MLP block、hidden 64、8 個 ensemble member、dropout 0.1、AdamW（weight_decay 1e-4、lr 1e-3）、batch 4096、最多 50 epochs；
  - 內層時間序列 early stopping：用外層訓練窗最後 60 個交易日作驗證，前隔 5 個交易日，patience 5；
  - 5 個 E1 seed。
- **本機環境**：catboost 與 torch 目前未安裝。只有在 Stage 3 審核確定啟動 12E 後，才在 `.venv` 安裝 catboost 與 CPU 版 torch；在此之前不改動環境。
- **多重比較**：12E 自成一個家族，m = 2（CatBoost、TabM 各自對 RF），Bonferroni 雙尾 1 − 0.05/2，下界取 97.5%。

## 6. 統一評估與必報指標

全部採 deploy-first。D_t = S^cand_t − S^RF_t。區間方法同 Round 1：年內圓形移動區塊 bootstrap，L = 10 為主，10,000 次，seed 42，配對抽樣；另附 L = 5、20、stationary bootstrap（平均 10）、Newey–West（lag 10）。

| # | 指標 | 定義 |
|---|---|---|
| 1 | Official Score | 三年等權，年內按股日加權 |
| 2 | Official Paired CI 下界 | D 的 Bonferroni 校正下界：資料層家族 m = 3（12B、12C、12D），雙尾 1 − 0.05/3，下界取 98.33%；12E 家族 m = 2，下界取 97.5%。另附 95% |
| 3 | Market Timing Score | 每日 r̄_t·n_t 的平均，以及與 RF 的差 |
| 4 | Stock Selection Score | 每日 (1/n)Σ d(r − r̄) 的平均，以及與 RF 的差 |
| 5 | Selection Paired CI 下界 | 每日「選股項差」的同一套 bootstrap 下界（Bonferroni 與 95%） |
| 6 | Daily Rank IC／ICIR | Spearman(連續分數, r) 的日平均與 mean/sd |
| 7 | Selection 分 taiex_below_ema21 切片 | `taiex_below_ema21`（大盤低於 21 日均線）= 1／0 的選股項差 |
| 8 | High/Low Vol Selection | 當日 ATR 排名 ≤ 0.25／> 0.75 的選股項差 |
| 9 | Worst 5% Daily Score | 候選與 RF 最差 5% 日的平均分數 |
| 10 | DSR | 非年化 Sharpe；試驗數 = 137 + Round 1 的 12 + Stage 12 實際評估組數；註明為近似 |

## 7. 升級門檻與淘汰規則

**升級門檻（全部成立）：**

1. purged D 平均 > 0，且 Bonferroni 下界 > 0（L = 10；資料層取 98.33%，12E 取 97.5%）；
2. original D 平均 > 0；
3. purged 選股項差 > 0，且選股項 95% 下界 > 0；
4. 下列淘汰規則全部不觸發；
5. 快篩通過，或 D 的 Bonferroni 下界 > 0（快篩不通過但配對檢定通過時，仍可升級）。

**淘汰規則（任一成立即淘汰，判定碼寫入 `judge.csv`）：**

| 碼 | 規則 | 精確判定 |
|---|---|---|
| E1 | Official 升但 Selection 降 | D 平均 > 0 且選股項差 < 0，歸為 market timing |
| E2 | 只在單一 taiex_below_ema21 切片有效，或增益集中在一年 | 恰好 1 年 D > 0；或正的總增益中，below=1 切片的增益 > 總增益，且 below=0 為負 |
| E3 | 配對 CI 上界 ≤ 0 | purged 95% 上界 ≤ 0 |
| E4 | IncrementalIC 不穩，且沒有配對增益 | 快篩未通過，且 D 的 95% 下界 ≤ 0 |
| E5 | 單一 seed 集中或換 seed 變號 | seed-level 診斷：任一 seed（候選 seed s 對 RF seed s）的 D 與 deploy-first D 符號相反；或單一 seed 的正增益占五個 seed 正增益總和 > 50% |
| E6 | 少數極端日撐起全部收益 | 去掉 D 最大的 1% 交易日後，三年 D 總和 ≤ 0 |
| E7 | 資料時間戳不可驗證 | 使用 §1.3 標為「排除」的來源，或 §1.2 未驗證的來源；執行前即拒絕 |

**另外：**

- 三年全負、規則 E1–E7 都不觸發的候選，標為「未通過升級門檻」，不標為淘汰（Round 1 規則 3 寫法的修正）。
- 事後依 Phase 1、近期資料或 live 結果重挑任何設定，一律無效，必須另寫新版預註冊。

## 8. 產出

- `results/jianxuan_shadow/stage12/<block>/<protocol>/`：daily、ci、diagnostics、facts、judge。
- `results/jianxuan_shadow/stage12/screen/`：IncrementalIC 結果。
- `results/jianxuan_shadow/stage12/pit_audit.csv`。
- `results/jianxuan_shadow/stage12/report.md`。

## 9. 使用者決策紀錄（2026-12-03）

1. **12A**：取消。Stage 11 的 `tug` 已測過且無效，多重比較預算集中給 12B、12C、12D。
2. **海外資料**：同意以 yfinance 補抓 TSM、NVDA、AMD、AAPL，存成靜態快取於 `results/jianxuan_shadow/stage12/data_ext/`，截到 ≤ 2025-12-31。^NDX 列為「若有需要」，因與 ^IXIC 高度共線，本預註冊不使用。排除 USD/TWD 與台指期夜盤。
3. **籌碼來源**：12D 只用法人、融資、當沖；排除借券、月營收、新聞。
4. **多重比較**：資料層 m = 3（98.33%）；12E 另一家族 m = 2（97.5%）。
5. **快篩資料窗**：只用 2021–2022 的內層 OOF。
6. **12E 環境**：等 Stage 3 審核確定啟動 12E 時，才安裝 catboost 與 CPU 版 torch。
7. **產業分類前視**：接受，並在報告中明確標註為已知限制。
