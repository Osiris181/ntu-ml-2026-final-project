# 預註冊：方法 A–D（以 retail α RF natural 為唯一基準）

- 登記日期：2026-12-02（Asia/Taipei）。本檔在任何 A–D 結果計算之前寫成；登記後的 SHA-256 記在本檔末尾所列的 `PREREG_RESEARCH_ABCD.sha256`。
- 狀態：**已登記（2026-12-02 使用者確認 §7 三點）**。
- 範圍：所有新程式只放在 `members/jianxuan/shadow/`，輸出只放在 `results/jianxuan_shadow/research_abcd/`。不修改 `submissions/`、`stage8/daily_retail.py`、`stage9/update_finmind.py`、`AGENTS.md`、`members/jianxuan/final/` 或任何 Stage 11 輸出。不執行 `final/holdout.py`。
- 任何偏離本檔的變更，都要另寫 `PREREG_RESEARCH_ABCD_v2.md`，說明原因與變更時已看到哪些結果。舊版保留。

## 0. 名詞、記號與期間

### 0.1 官方分數

對股票 i、交易日 t：

- 日內報酬：r_{i,t} = (c_{i,t} − o_{i,t}) / o_{i,t}，c、o 為還原收盤價與開盤價。
- 提交決策：ŷ_{i,t} ∈ {0,1}，d_{i,t} = 2ŷ_{i,t} − 1 ∈ {−1,+1}。
- 每日分數：S_t = (1/50) Σ_i d_{i,t} r_{i,t}，固定 50 檔 `Top50@Y`。

### 0.2 分數分解（每天、每個方法都報）

令 r̄_t = (1/50) Σ_i r_{i,t}，n_t = (1/50) Σ_i d_{i,t}（淨曝險）。則恆等式

S_t = r̄_t · n_t ［市場方向曝險］ + (1/50) Σ_i d_{i,t} (r_{i,t} − r̄_t) ［去市場平均後的橫斷面選股貢獻］

成立，兩項相加必須在 1e-12 內等於 S_t，否則視為程式錯誤。

說明：`tradability.py` 的選股項寫成 mean((d − n)(r − r̄))。因 Σ_i (r_{i,t} − r̄_t) = 0，兩種寫法數值相同；本研究一律用上式。

### 0.3 期間命名（報告中不得混稱）

| 名稱 | 日期 | 用途 |
|---|---|---|
| 官方正式競賽期（Competition stage） | 2026-11-16 至 2026-12-24 | 依 `final_project.pdf`；總分排名 |
| SDAI 講義 Live Private Data Testing Period | 2026-11-30 至 2026-12-24 | 依使用者提供的講義定義；本機尚未從 PDF 文字核對 |
| 近期回放（recent） | 2026-11-16 至 2026-11-27，共 10 日 | Stage 11 已用過的回放窗 |
| Phase 1 | 2026-06-01 至 2026-09-30，共 84 日 | 官方靜態期 |
| 嵌入式 CV | 驗證年 2023、2024、2025 | 唯一的升級證據 |
| Holdout | 2026-01-01 至 2026-05-31 | 禁止評估，見 §1.4 |

## 1. 現有實作盤點（2026-12-02 唯讀核對）

### 1.1 官方分數與 d_{i,t} 的實作位置

| 位置 | 內容 |
|---|---|
| `shared/evaluation.py:39-48` `evaluate_predictions` | 先做鍵值、二元值與價格檢查（`aligned_predictions`），再算 `((2*predicted_y − 1) * (close − open)/open).mean()`。這是官方式的權威實作 |
| `members/jianxuan/stage11/literature/stats.py:51-62` `contributions` | 以 `scores[arm] > 0` 得 ŷ，再算 `(2*flag − 1) * r` 的逐列貢獻；`gate_*` 另外保底每日前 3 名做多，平手依股號 |
| `members/jianxuan/stage11/common.py` `windows` 與 `stage11/remote_run.py` `phase_b` | 定義 r = (close − open)/open，並另建 `alpha = r − 當日橫斷面平均` |
| `members/jianxuan/shadow/tradability.py:5,63-64` | 已有 β／選股分解，數值與 §0.2 等價 |

### 1.2 deploy-first 的現況，以及一個口徑落差

**deploy-first 實作位置。** 先平均 5 個 seed 的連續分數，再嚴格大於 0 轉 0/1：

- `stats.load_part`：`snapshot = g[arms].mean()`，按 (date, stock_id) 平均 5 seed。
- `stats.finish`：`contributions(snapshot)` 產生 `daily.csv` 與 `ensemble_mean`。
- 每日部署 `daily/daily_retrain.py:119-122`：`score = np.mean(per_seed)`，再取 `score > 0`。
- mac_screen 用 `estimand == "deploy_first"` 欄位明確區分兩種口徑。

**口徑落差：Keep 判定其實是 seed-first。** 這是本次盤點發現、必須寫死處理的問題：

- `stats.finish` 的 `seed_year.csv` 用 `contributions(frame)` 逐 seed 決策（seed-first），Stage 1 `decide()` 的 15 組 seed×年配對勝場也建在它上面。
- 因此 Phase B 的 Keep／Drop 屬 seed-first；`ensemble_mean`、`lo95`、DSR 才是 deploy-first。
- 我前一輪寫的 `shadow/cv_dual.py` 也沿用 `decide()`，同樣屬 seed-first。
- 實際數字：purged CV 的 rf deploy-first `ensemble_mean` = 0.000968，seed-first `selection_mean` = 0.000949；兩者不同，不可混用。

**本研究的規定：**

1. 所有分數、差值、CI、DSR、切片、淘汰判定，一律只用 deploy-first 估計量：先對 5 seed 的連續輸出取平均，再做決策（含門檻與翻轉）。
2. 第二層模型若有隨機性，同樣用 5 個 E1 seed 各擬合一次、平均 q̂ 後才比較 τ。
3. seed-first 數字只出現在 §6 淘汰條件 5 的「換 seed 符號反轉」檢查，作為穩定性診斷，標明 `seed_level_diagnostic`，不進任何平均分數或 CI。
4. Stage 1 的「15 組中至少 10 勝」不是本研究的升級門檻。

**基準數字核對（`results/jianxuan_stage11_v1/summary.csv`，rf，deploy-first）：**

| 口徑 | CV | DSR（歷史試驗數代理 137） | 95% 下界 |
|---|---:|---:|---|
| purged | 0.000968 | 0.9974 | 無意義 |
| original | 0.000970 | 0.9972 | 無意義 |

說明：

- 使用者提供的「DSR 約 0.995」與檔案的 0.9974 有落差，本研究以檔案值為準。
- rf 是參照組，與自身的差值恆為 0，所以 95% 下界沒有意義。

### 1.3 外層 embargo 與內層 OOF 的現況

**外層。** `stage11/common.windows`：purged 驗證年的訓練截止 = 驗證年第一個交易日往前數第 6 個交易日，因此中間空出 5 個交易日（embargo）。original 則截止在前一交易日。

**RF 擬合。**

- 程式：`stage11/literature/run.py:29-43`，使用 `RandomForestRegressor(RF_PARAMS, random_state=seed)`。
- 參數：300 棵樹、min_samples_leaf=100、max_features=sqrt。
- 目標：`training_target(train, BASE)`，即當日去平均的 α，截斷在 ±0.04。截斷值來自 `final/model.py` 的 `CONFIGS["alpha__top_half"]`，經 `daily_retrain.CONFIG` 傳到 `stage9/common9.BASE`。
- 特徵：`BASE` = 日常特徵 + MARGIN + DAYTRADE。模型輸入排除 global F0（VIX、NASDAQ、S&P、TAIEX）與 day_of_week；這些欄位仍在特徵表中。

**目前沒有外層訓練窗內的 OOF。**

- `results/jianxuan_stage11_v1/oof_predictions.csv.gz` 名為 OOF，實際只有外層驗證年的預測，不是外層訓練窗內的樣本外預測，不能拿來訓練第二層。
- `results/jianxuan_stage11/parts/<year>/controls_<seed>.pkl` 同樣只有驗證年分數。
- 唯一的內層先例是 `stage11/zero/track_a.py:39-52` `calibrate`：只切一塊（訓練窗最後 60 個交易日，前隔 5 日），而且只用 seed 42。
- 結論：方法 A、C、D 都需要新建 §1.4 的巢狀 walk-forward。

### 1.4 新建：巢狀 chronological walk-forward（寫死）

**巢狀切塊。**

- 每個外層 fold k（purged 2023、2024、2025）的訓練窗是 [2020-01-02, E_k]。E_k 依 §1.3，為驗證年首日往前第 6 個交易日。
- 內層 OOF 區塊為半年曆：2021H1、2021H2、…，最後一塊截斷在 E_k。
- 每一內層區塊 b 的 RF 只用「區塊起始日往前第 6 個交易日以前」的列訓練，即內層同樣有 5 個交易日 embargo。
- 前處理（`FinalPreprocessor`）、α 的當日平均、截斷值、第二層的標準化、分位數 cap，全部只用該次擬合的訓練列計算。

**各外層 fold 的內層 OOF 覆蓋範圍：**

| 外層 fold | 內層 OOF 覆蓋 | 區塊數 |
|---|---|---:|
| 2023 | 2021-01 至 E_2023 | 4 |
| 2024 | 2021-01 至 E_2024 | 6 |
| 2025 | 2021-01 至 E_2025 | 8 |

**區塊快取。** 起始日與訓練截止相同的完整區塊，在不同外層 fold 之間結果完全相同，可以快取重用。以 (訓練截止日, 預測日期集合, seed, 輸入 SHA-256) 為快取鍵；只有鍵完全相同才能重用。

**基礎 RF 與第二層的訓練列：**

- 基礎 RF 的訓練與預測都沿用 100 檔。
- 第二層只用 50 檔 `Top50@Y` 的 OOF 列訓練，與官方估計量一致。
- RF 的 d^0 為 5 seed 平均後 > 0 的 deploy-first 決策，與部署規則相同。

**外層驗證。** 第二層在外層訓練窗內的全部 OOF 列上擬合一次。外層驗證年使用既有的外層 RF 分數（`results/jianxuan_stage11/parts/<year>/controls_<seed>.pkl`）。使用前先核對它們與 Phase B pickle 內的 `rf` 欄完全一致（容差 1e-12）。

**原始 CV 口徑。** original 口徑只作敏感度報告；正式判定以 purged 為準。

**Holdout 隔離（寫死）：**

- 所有 CV 擬合在載入後立即篩成 date ≤ E_k，並 assert 最大日期 < 2026-01-01。
- 2026-01-01 至 05-31 的任何列，不得被評分、切片、作為第二層訓練目標，也不得用於選擇任何設定。
- Phase 1 與競賽期的回放牽涉「訓練窗是否可含 2026/1–5 列」，見 §7 待確認事項。在確認前不跑 Phase 1 或競賽期。

## 2. 方法 A：Flip-Value Residual Corrector（第一輪，優先級 1）

### 2.1 目標與決策

- 翻轉價值：q_{i,t} = −2 d^0_{i,t} r_{i,t}。這就是把 d^0 翻成 −d^0 時 50 × S_t 的變化量。
- 預測：q̂_{i,t} = h(X_{i,t})，h 只在內層 OOF 列上擬合。
- 決策：q̂_{i,t} > τ 時翻轉，否則保留 RF。主規則 **τ = 0**，即「預期翻轉價值為正才翻」的期望值決策，不調參。
- 訓練目標 q 依該次訓練列的 1st／99th 百分位截斷，降低厚尾影響。

### 2.2 特徵（寫死 13 維）

股票層特徵以 d^0 帶號進入，記作 d^0·x，讓線性模型學到「d^0 方向的錯誤」；市場層變數也以 d^0·z 進入。全部取 t−1（法人 t−2）前可得資料。

| # | 特徵 | 來源 |
|---:|---|---|
| 1 | d^0 · rank_t(RF 平均分數) | RF OOF 診斷 |
| 2 | rank_t(\|RF 平均分數\|)（不帶號，信心） | RF OOF 診斷 |
| 3 | 5 seed RF 分數標準差 / (\|平均分數\| + 1e-6)，取當日 rank | RF OOF 診斷 |
| 4 | d^0 · rank_atr（ATR/close 的 t−1 橫斷面 rank） | 近期波動 |
| 5 | d^0 · intraday_return_1d | 近期報酬 |
| 6 | 橫斷面 dispersion：t−1 的 50 檔 intraday_return_1d 標準差（不帶號） | 市場狀態 |
| 7 | d^0 · breadth：t−1 的 50 檔中 r > 0 的比例 − 0.5 | 市場狀態 |
| 8 | d^0 · taiex_return（F0 定義） | 市場狀態 |
| 9 | d^0 · vix_normalized | 市場狀態 |
| 10 | d^0 · bear（Phase B 空頭警示，0/1） | 市場狀態 |
| 11 | d^0 · rank_margin_change_ratio | retail 核心 |
| 12 | d^0 · rank_daytrade_ratio | retail 核心 |
| 13 | d^0 · rank_daytrade_ratio · rank_atr | 交互項 |

規則：

- 缺值以訓練列中位數補，並加一個「本列有缺值」指標，不另算一維。
- 若某欄在某外層 fold 的訓練列中缺值率 > 50%，該 fold 直接剔除該欄，並寫入 `checks.csv`。不得改成其他欄位。

### 2.3 模型與執行順序

1. **A-ridge（主，promotable）**
   - 特徵先在訓練列標準化。
   - 懲罰強度 alpha ∈ {0.1, 1, 10, 100, 1000}，只在外層訓練窗的 OOF 列內，用 3 個連續時間區塊（各隔 5 交易日）選擇，以 q 的 MSE 為準則。
   - Ridge 為確定性模型，不需多 seed。
2. **A-gbdt（條件啟動，promotable）**
   - 只有當 A-ridge 在 purged CV 的平均差值 > 0，且 3 年中至少 2 年 > 0 時才跑。這只看 CV，不看 Phase 1 或近期資料。
   - 模型：LightGBM 回歸，max_depth=2、num_leaves=4、n_estimators=200、learning_rate=0.03、min_data_in_leaf=500、subsample=0.8、subsample_freq=1、colsample_bytree=0.8。
   - 5 個 E1 seed 各擬合一次，q̂ 取平均。
   - depth=3（其餘同上）只作敏感度，不得改為主模型。

**必做消融組（diagnostic，不可升級）：**

| 代號 | 內容 |
|---|---|
| `rf` | 純 RF（d^0） |
| `A_noop` | τ = +∞，必須與 rf 逐列完全相同 |
| `A_random` | 每日隨機翻轉 \|F_t\| 檔，\|F_t\| 等於 A-ridge 當日的翻轉數；以 seed 42 抽 1,000 組，報告平均與 2.5%／97.5% 分位 |
| `A_enet` | Elastic-Net，l1_ratio = 0.5，alpha 選法同 A-ridge |
| `A_gbdt_d3` | 見上 |

## 3. 方法 B：Score-Aligned Cross-Sectional Recalibrator（第一輪，優先級 2）

### 3.1 特徵

- 只對股票層特徵做當日 50 檔 PIT rank：x̃ = 2 · (rank_t(x)/(N_t + 1) − 0.5)，N_t 為當日非缺值檔數；缺值保留 NaN 再補 0（等於中位）。
- 保留原值與 rank 兩個視角。
- 特徵集合固定為 `BASE` 的模型輸入欄位，不新增、不刪減。`BASE` 本身不含 global 變數，所以 B 不加入任何 global 變數。若日後版本要加入 global 變數或 bear 旗標，它們不做 50 檔橫斷面轉換，只保留原值。

### 3.2 目標、權重與決策

- 目標：z_{i,t} = 1[r_{i,t} > 0]。
- 權重：w_{i,t} = min(|r_{i,t}|, c)，c 為該次訓練列 |r| 的 95th 百分位，嚴格只用訓練窗。
- 決策：p̂ > 0.5 → ŷ = 1。不調門檻。
- 禁止把 inverse-volatility 權重用在提交部位。波動度只能當特徵，或在 loss 中當 normalizer；提交永遠是等權 ±1。

### 3.3 模型

- **B-logit（主模型）**：L2 logistic regression，C ∈ {0.01, 0.1, 1}，用 §2.3 同樣的 3 區塊時間內層選擇，準則為加權 log-loss。
- **B-gbdt（敏感度，只用 2×2 的 cell 3）**：shallow GBDT，參數同 A-gbdt，但 objective 改為 binary，5 seed 平均 p̂。
- 不更動 RF 超參數。B 方法本身不使用 RF 分數。

### 3.4 乾淨的 2×2 消融（全部用 B-logit）

| cell | 特徵 | 權重 | 角色 |
|---|---|---|---|
| B1 | raw | 不加權 | diagnostic |
| B2 | raw + rank | 不加權 | diagnostic |
| B3 | raw + rank | capped \|r\| | **主候選（promotable）** |
| B4 | raw | capped \|r\| | diagnostic，補足 2×2 |

升級只看 B3。不得事後改成 2×2 中表現最好的 cell。

## 4. 方法 C：Conditional-Advantage Soft Gate（第二輪，條件啟動）

**啟動條件。** 第一輪至少一個 promotable 候選（A-ridge、A-gbdt、B3）通過 §5.3 全部升級門檻。若都沒過，C 與 D 不啟動，直接結案。

**目標。** 以通過的候選 X 相對 RF 的每日增量 Δ_t = S^X_t − S^RF_t 為目標，使用 §1.4 內層 OOF 的日序列。不使用熊市或牛市標籤。

**狀態變數 Z_{t−1}（固定 5 維）：**

1. TWII 前一日報酬
2. TWII 前 20 日實現波動（日報酬標準差）
3. t−1 的 50 檔 intraday_return 橫斷面 dispersion
4. t−1 breadth
5. vix_normalized

**閘門模型。** g_t = σ(β'Z_{t−1})，以 Ridge 迴歸 Δ_t 後經 logistic 映射。具體做法：

- 訓練列上先取 ĝ_raw = Ridge(Z → Δ)；
- 再令 g_t = σ(ĝ_raw / sd_train(ĝ_raw))。
- Ridge alpha 的選法同 §2.3。

**作用方式。** 只調整翻轉門檻：τ_t = τ_0 + λ(1 − g_t)，τ_0 = 0。λ 固定為 X 在內層 OOF 上 q̂ 的 90th 百分位。g_t → 0 時近似退回 RF，不創造額外方向押注。

- 若 X 是 B3，「翻轉」指 B3 與 RF 不一致的列：只在 g_t 對應的接受條件成立時採用 B3 的決策，否則用 RF。

**必做消融組：**

| 代號 | 內容 |
|---|---|
| `C_fixed` | 固定 τ（即 X 本身） |
| `C_hardbear` | bear = 1 時 τ = +∞，其他日 τ = 0 |
| `C_soft` | **主候選** |
| `C_zfeat` | 把 Z 直接加進 X 的 corrector 特徵 |

## 5. 方法 D：Baseline-Anchored Selective Ensemble（第二輪最後啟動）

**啟動條件。** 只在 C 已完成評估後啟動，且第一輪條件同 §4。

**expert 與 flip proposal。**

- expert 一次只加一個，第一個為 `cluster_lgbm`，先不放 StockMixer。
- flip proposal：a^(k)_{i,t} = 1{d^(k)_{i,t} ≠ d^0_{i,t}}。
- cluster_lgbm 的內層 OOF 必須依 §1.4 重新產生，不能沿用 Part 4 的外層預測。

**meta learner。** 只在 a = 1 的列上學習 P(q_{i,t} > 0)。特徵限定為：

- expert 分數的 rank；
- |expert 分數| 的 rank；
- RF 信心（§2.2 第 2 維）；
- RF seed 標準差（§2.2 第 3 維）；
- bear。

模型為 L2 logistic regression，C 的選法同 §3.3。

**決策。** p̂ > 0.5 才接受翻轉，否則保留 RF（anchor-to-zero）。

**擴充規則。** 第二個 expert 只在第一個 expert 版本通過 §6.3 升級門檻後才加入，並須另寫 v2 預註冊。

## 6. 統計檢定、診斷與淘汰

### 6.1 檢定單位與信賴區間

統計單位固定為「日」。主要比較量是每日差值 D_t = S^cand_t − S^RF_t。年內依實際股日計分，三年等權，與 Stage 11 相同。禁止把 50 × T 個股日當作 IID。

**主要信賴區間：**

- 方法：年內圓形移動區塊 bootstrap，區塊長度 **L = 10 個交易日**。
- 抽樣：10,000 次，`numpy.random.default_rng(42)`。
- 配對：所有方法在同一次抽樣中使用相同的抽中日期。
- 輸出：95% CI。

**敏感度分析（只報告，不作判定）：**

- 移動區塊 bootstrap，L = 5 與 L = 20。
- stationary bootstrap（Politis–Romano），平均區塊長度 10。
- Newey–West HAC：Bartlett 核、lag = 10。HAC 的 SE 為 √(Σ_y (1/3)² · Var_HAC(D̄_y))。

**多重比較（家族）。** promotable 家族在第一輪為 {A-ridge, A-gbdt, B3}，m = 3；A-gbdt 未啟動時 m 仍算 3。升級門檻用 Bonferroni 校正後的雙尾 1 − 0.05/3 ≈ 98.33% CI 下界。95% CI 照常報告。

**DSR：** 只作輔助穩健指標，試驗數 = 137 + 本研究實際評估的 promotable 與消融組數。須註明 137 只是相關試驗的近似，有效獨立試驗數未知。

### 6.2 必報的 4 項診斷（每個候選、每個外層年與合併）

1. 市場方向貢獻差：r̄_t (n^cand_t − n^RF_t) 的平均。
2. 去市場平均後的橫斷面選股貢獻差。
3. flip-only 貢獻，包含：
   - D_t = −(2/50) Σ_{i∈F_t} d^0_{i,t} r_{i,t}，應與 S^cand_t − S^RF_t 逐日相等（B、D 方法亦同，F_t 為與 RF 不一致的集合）；
   - 每日翻轉數 |F_t| 的平均與分位數；
   - 每次翻轉的條件實現增量：Σ D_t × 50 / Σ |F_t|；
   - 翻轉命中率：q > 0 的比例。
4. 最差十分位日的損益，以及以下切片：
   - 高、低波動：rank_atr ≤ 0.25 與 > 0.75；
   - 空頭與非空頭：bear = 1 與 0；
   - 依 RF 淨曝險分的偏多日、偏空日。

### 6.3 升級門檻（全部同時成立才升級）

1. purged CV 的 D 平均 > 0，且 Bonferroni 98.33% CI 下界 > 0（L = 10）。
2. original CV 的 D 平均 > 0（只檢查方向）。
3. 選股貢獻差 > 0（§6.2 第 2 項，purged，三年合併）。
4. 6.4 的淘汰條件一條都不觸發。

升級只代表「可以進入下一輪或成為報告候選」，不會自動改變上傳規則。上傳仍由使用者決定。

### 6.4 寫死的 6 條淘汰條件

1. purged CV 的配對 95% CI 上界 ≤ 0：立即淘汰。
2. 平均提升 > 0，但去市場平均後的選股貢獻差 < 0：降級為 market timing，不算 alpha 改善，不得升級。
3. 增益集中：以下任一成立即淘汰：
   - 三年中只有一年 D 平均 > 0；
   - 或 bear = 1 切片的 D 總和 > 全期 D 總和的 100%，而 bear = 0 切片為負。
4. 與 no-op 控制組差異近似 0：|D 平均| < 0.00001，且 \|F_t\| 平均 < 0.5 檔／日，視為空實驗。
   - 另外，`A_noop` 必須與 rf 完全相同，否則是程式錯誤。
   - A-ridge 的 D 平均必須高於 `A_random` 平均。
5. 高變異，以下任一成立即淘汰：
   - 跨 fold 的平均翻轉率（或 D 方法的接受率）max/min > 3；
   - 對有隨機性的模型，以單一 seed 重算（seed_level_diagnostic），5 個 seed 中有任一個的 purged 平均 D 與 deploy-first 平均 D 符號相反。
6. 任何依 Phase 1、近期 10 日或 11/30 以後 live 結果，事後重挑門檻、seed、特徵或區塊長度的情形，都會取消驗證效力，必須另寫新版預註冊。

### 6.5 Phase 1、近期與 live 的角色

這三個期間只作否決，不作升級依據：

- 在 §7 解決後，若 Phase 1 的 D 配對 95% 上界 < 0，則否決。
- 近期 10 日與競賽期只報告，不作任何判定。

## 7. 使用者確認（2026-12-02）

1. **Holdout。** 只跑 2023–2025 CV，Phase 1 與競賽期回放一律不跑。
   - 載入原始檔後立即截斷為 date ≤ 2025-12-31，再計算任何特徵；FinMind 也先截斷成暫存複本再交給特徵程式。
   - 2026 年的列只在檔案解析時經過記憶體，從未進入特徵、擬合或評分。每次執行都 assert 截斷後的最大日期。
   - §6.5 的 Phase 1 否決因此不適用。
2. **多重比較。** 升級門檻採 Bonferroni 98.33% CI 下界 > 0（m = 3）。
3. **本機執行。**
   - BLAS／OpenMP 環境變數（OMP、OPENBLAS、MKL、VECLIB、NUMEXPR）在 import numpy 前一律設為 1。
   - RF 使用 n_jobs = 4。
   - 內層 RF 依訓練截止日擬合：8 個截止日（2021H1 至 2024H2 的區塊起點）× 5 seed = 40 次。截斷區塊與完整區塊共用同一截止日的模型，預測整個半年區塊後再依 E_k 截斷，結果與分開擬合完全相同。
   - 另做一次重現檢查：用截斷後的資料重擬合 purged 2023、seed 42 的外層 RF，必須與既有 `controls_42.pkl` 一致，以證明截斷不改變特徵。

## 8. 產出檔案（實作後）

`results/jianxuan_shadow/research_abcd/`：

- `inner_oof/`：快取，附 SHA-256 manifest；
- `daily.csv`：每方法每日 S_t、兩項分解、\|F_t\|；
- `summary.csv`：§6.1 全部 CI、§6.2 診斷、§6.4 逐條判定；
- `checks.csv`：恆等式、no-op 一致性、holdout assert、快取鍵；
- `report.md`。

## 9. 登記雜湊

`PREREG_RESEARCH_ABCD.sha256` 記錄本檔登記版本的 SHA-256 與 UTC 時間。此後任何修改都屬偏離，須另寫 v2。
