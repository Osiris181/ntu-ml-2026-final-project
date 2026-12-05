# MacBook Air 過夜 RF 快篩實作規格

交付對象為後續實作者。唯一新程式為 `members/jianxuan/stage11/mac_screen.py`；預定入口為從 repo root 執行 `uv run --no-sync python -m members.jianxuan.stage11.mac_screen`。依序執行 Step 1 → 2 → 3 → 4 → 5 → 報表。這份文件定義演算法與驗收條件；表中的歷史數字只作快取與計分校驗。

## 1　執行邊界與狀態所有權

- 不得改動 `remote_run.py`、`AGENTS.md`、任何 `final/`、`stage8/`、`stage9/`、`submissions/`。外部程式及所有舊 results 唯讀。絕不執行或匯入 `final/holdout.py`，不得對 2026/1–5 計分、篩選或輸出 holdout 預測。Phase 1 和 Live 的合法訓練窗可包含這段已完成的歷史。
- 無 PyTorch 匯入、安裝或執行；跳過 B1 StockMixer-lite。不得啟動遠端整套 pipeline、GBDT/CatBoost、Ridge、普通單股 MLP、Chronos-Bolt 或任何 top_half 決策。禁止輸出提交檔或自動上傳。網路下載獨立於本腳本，來源不足要列出哪個檔、日期及組件缺少。
- 在第一次 import NumPy/pandas/sklearn 或專案模組**之前**直接覆設 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、VECLIB_MAXIMUM_THREADS、NUMEXPR_NUM_THREADS 全為字串 1；不可 setdefault。僅一個 fit 同時執行，RF 明確覆寫 RF_PARAMS 的 n_jobs 為 3（含 fallback、Live、冠軍組件及配對 base）。禁止 joblib 外層平行。每一個實際 seed×模型×fold 或預測窗 fit 結束，存檔、釋放 forest，再 time.sleep(5)，才可開始下一個；快取命中不必 sleep。限制執行緒與休息不能保證 CPU 溫度。
- 輸出根 R=`results/jianxuan_stage11_mac_screen/`。用 OS advisory lock `R/run.lock` 排除兩個寫入者。沿用 stage10/guard_cv.py 的 production_busy 與 PAUSE_CV；由輕量父程序監控、正式下載/重訓/輸出時 SIGSTOP 整個實驗子程序群，清空才 SIGCONT。無法確認狀態則暫停／回報；不可停止正式工作。
- 比較過「每步各自 fit、重讀與對齊」及「共用逐 seed 連續分數庫」。採後者：唯一 fit 入口產生原始 α 分數；規則只讀取分數；計分層獨占真值；選擇函式只接收 original CV 表。避免 Live、門檻或組合數變動觸發重訓。

## 2　輸入契約與實際盤點

所有路徑相對 repo root。CSV/gzip 的鍵均為**實體欄位**，以 header 讀取，禁止 index_col=0。stock_id 字串、date 正規化為無時區午夜交易日、fold 一律轉四位年份字串、seed 為整數、score 有限 float64。先 filter variant，再驗證鍵，最後才建 MultiIndex。

|用途|實際檔與篩法|實際欄位／特例|
|---|---|---|
|original CV 主來源|results/jianxuan_stage9_cv_v1/preds/{base,wyckoff,futures}.csv.gz，每名各一檔|stock_id,date,fold,seed,score。S9 無獨立 sbl；sbl_wyckoff 是不同模型。|
|original CV 純借券|results/jianxuan_stage8_b_v1/validation_predictions.csv.gz，config_id 精確等於 sbl__top_half|stock_id,date,config_id,fold,seed,score,predicted_y。取連續 score；棄用舊 predicted_y。同檔 base__top_half 可和 S9 base 按鍵校對。字尾是儲存時的 config 名。|
|52 日 Live 基準與威科夫|results/jianxuan_stage9_live_v1/scores/{base,wyckoff}.csv.gz|stock_id,date,seed,score。base 9/1–11/18 共 52 日 13,000 行；wyckoff 到 11/19 共 53 日 13,250 行，明確先切到 11/18，再驗相等。|
|52 日 Live 純借券與基準備援|results/jianxuan_stage8_live_v1/scores.csv.gz|stock_id,date,name,seed,score。sbl 名稱精確為「8 + 融資融券/當沖 + 借券 [α 法人 t-1]」；base 為「8 + 融資融券/當沖 [α 法人 t-1]」；wyckoff 為「8 + 融資融券/當沖 + 威科夫 [α 法人 t-1]」。各 13,000 行。拒絕 t-2、借券＋威科夫混合列。|
|52 日 Live 期貨|先探測 results/jianxuan_stage9_live_v1/scores/futures.csv.gz（此次盤點缺）；再探測 results/jianxuan_stage11_literature/a0_parts/futures_{seed}.csv.gz（五檔現存）|後者欄序 date,stock_id,seed,score；核對同目錄上一層 a0_summary.json 與 literature/a0.py：8/31 截止、同一特徵及 seed。表格總分本身無法進行分數平均。|
|其他 Stage 8 檔|results/jianxuan_stage8_{a,b,d}_v1/ 的 validation_predictions.csv.gz 為同類長表；c_daily 僅確認到彙總 metrics、c_frozen 有另一訓練配置。backtest_1116_1118_v1 只有短窗彙總；phase1_combo_v1/scores.csv.gz 為 stock_id,date,r,retail_42,…,retail_sbl_42,… 的寬表|以上不可憑欄名相似直接替代所需分割／模型。fold_metrics_natural.csv 僅含 config_id,fold,seed,official_score,pred1_ratio，不可反推 score。|
|可選的新因子斷點|results/jianxuan_stage11_literature/parts/{original_YYYY,purged_YYYY,phase1,YYYY-MM-DD}/{tug,structure,wyckoff,futures}_{seed}.pkl（依實際存在為準）|literature/run.py 寫入 stock_id,date,seed,以 arm 命名的連續分數。只讀可信本地 pickle 並驗來源；Step 3 在 seed42 通過後才開放其餘 seed。Step 5 的 base 可驗用 results/jianxuan_stage11/parts/{YYYY,phase1,YYYY-MM-DD}/controls_{seed}.pkl 的 stock_id,date,rf；年度 YYYY 在該來源為 purged，含非目標股票，先驗全集後明確挑 Top50。|

**共同 manifest**。從 data/info.json 取 Top100@Y/Top50@Y，shared.splits 原版 folds、E1_SEEDS=(42,64,128,256,512)。用 data/market、data_new/market 的有效 adjusted open/close 與官方日期建 Expected(date,stock_id)，排除全列 −1 的假交易日，要求 open、close 正且有限。CV 三年各 239/242/243 天，11,950/12,099/12,140 股日，總計 36,189 股日、180,945 seed 列；有缺席股票，禁止硬補 50 筆或刪整天。以 compare_results.py 的 REFERENCE 驗證日數、股日數和 date,n_eval 行序 SHA256，再比實際 **ID 集**。Live 精確為 8/31 後、11/18 以前含當日的有效 52 日，每日 50；Phase1 用 sample_submission.csv 的 84 個日期與 50 IDs；recent 用 11/16–11/27 有行情的 10 日。Live 與 Phase1 有重疊，manifest 以 (window,date,stock_id) 區分。

**讀檔斷言**。每一來源須等於該窗 Expected × 指定 seeds；日期屬於 fold，禁止重複、不完整、非有限、額外鍵、默默 inner join 或 pivot_table 聚合。個別 seed 檔只允許該 seed。每種 view 排序一致後 one_to_one 對接。可選 sbl 若任一窗缺整檔，記 `Unavailable: missing CV/Live cache`，排除該視角；存在但鍵錯應報錯停止，不能降格成缺檔。歷史快取依其原封存版本評分並標示來源，不能宣稱知道當年每個盤前的資料版本。

## 3　共用介面、快取與防洩漏

以下為 Python 型別契約，非程式碼交付。Frame 指 pandas.DataFrame；Window 含 protocol、fold、train_start/end、dates、Expected、embargo；Candidate 含固定 id、views tuple、rule、role。各步函式僅回傳其下列磁碟產品的資料或路徑。

|函式簽名|輸入／輸出保證|
|---|---|
|make_windows() → dict[str,Window]|original_2023..2025 由 2020 起 expanding；purged 同驗證鍵，訓練去除驗證首日前最後五個**交易日**，最後可訓練日為第六個先前交易日。live52、phase1、recent_YYYY-MM-DD 見各步。|
|read_scores(view:str,w:Window,seeds:tuple[int,...]) → Frame|規格化輸出 window,fold,date,stock_id,seed,score；依第 2 節驗鍵。不得以 bool、rank 或 clip 過的預測替代原始輸出。|
|fit_or_load(view:str,w:Window,seed:int) → Frame|先驗本次快取，再驗相容唯讀來源，最後依該步權限決定是否 fit；Step 1、4 永不 fit。|
|gate_frame(dates:DatetimeIndex) → Frame|每個 date 一列，含 source_date,below,alert；純 pandas 重現 remote_b.gate_alert，禁止 import remote_b（頂層會載入 torch）。|
|combine(parts:dict[str,Frame],c:Candidate) → Frame；decide_bits(frame:Frame,rule:str,gate:Frame) → Frame|先按相同 seed、股日等權平均原始 α；部署另按股日平均五 seed，然後一次決策。輸出 raw_score、predicted_y，可另記 alert、decision_threshold。|
|score_days(pred:Frame,truth:Frame,w:Window) → Frame；keep_cells(cells:Frame,base:Frame) → tuple[str,dict]|先封存預測，再由獨立 scorer join outcomes；逐日呼叫 shared.evaluation.evaluate_predictions。keep_cells 只接受 15 個完整且相同 (fold,seed)；直接呼叫 stage1.common.decide。|
|paired_blocks(days:Frame,ref:Frame,w:Window) → dict；diagnose(scores:Frame,truth100:Frame,regime:Frame) → (Frame,Frame)|報 paired Δ、SE、CI，殘差與狀態切片定義見下。|
|step1(ctx) → Rules；step2(ctx) → Futures；step3(ctx) → Screen；step4(ctx,screen:Screen) → Candidates；select_one(original_cells:Frame) → Candidate或None；step5(ctx,winner:Candidate或None) → Confirmation；write_report(ctx) → Path|select_one 無 Live、Phase1、recent 參數。Confirmation 只有一個冠軍及固定參照。|

RF 實際 fit 用 stage9/common9.BASE + 對應 extra、final/model.training_target、FinalPreprocessor、RF_PARAMS；依 fold 在 100 股票可用訓練列 fit median/scaler/one-hot，valid 只 transform。訓練標籤為當日日內報酬減當日全訓練市場均值後 clip ±0.04。保持原 sort(date,stock_id)、欄順序、seed，RF_PARAMS 只改 n_jobs。SBL 用 GROUP_FIELDS['sbl']，單組不能誤用 SPECS['sbl_wyckoff']。TUG 與 STRUCTURE 共享一次 make_features(market)，但**分開**加至 BASE。Stage 9 期貨用 position 日盤、依股票對齊後 shift(1)，不匯入夜盤。同日排序的輸入都必須是已 lag 的觀測，日期 t 的標籤、OHLC 不得混入 X。沿用該 RF 軌道法人 t−1；TWII 依嚴格較早來源日。完整盤前發布時間仍有快照限制，見 stage10/01_audit.md。

每窗 assert max(train.date) ≤ train_end < min(eval.date)，original/embargo 分別檢查間隔；lookback 可用驗證日前已發生的特徵史。保留不同 vintage 的來源 hash；data_new 日後若延長，只截到該窗所需日期。普通缺值沿用舊預處理；整個來源在所需交易日斷檔（例如 recent 期貨需 11/26、借券跨 11/26）須先驗隔離補檔與欄位，再接受快取或 fit，不得用全市場缺失的中位數假裝真值。完整 SBL 需 short sales、前餘額、當日餘額；僅有餘額的 patch 不能聲稱涵蓋全部欄位。來源不足記 blocked-input，保留冠軍身份。

**斷點協議**。每個產物附同名 .meta.json，含 schema_version、腳本/依賴原碼 SHA、套件版本、視角與有序特徵、模型參數、seeds、窗起迄/embargo、規則及單位、輸入檔/上游產物 SHA、鍵 manifest SHA、行數、輸出 SHA。raw score 指紋獨立於門檻；派生產物只依實際父節點。歷史來源無當時訓練檔 hash 時標記 legacy provenance，列可驗的生成程式、cutoff 及檔案指紋；可選 Stage11 fit 只有確認相同 alpha、資料期間、特徵與快照相容才重用，否則依規則重算。寫同目錄暫存、驗證、原子 rename，最後寫 meta 作 commit。重啟時內容 hash、簽名與鍵全對才 skip。部分損壞只重算該節點及依賴它的衍生表；不得覆寫來源或將失敗殘檔視為完成。

|節點|R 下的固定位置|
|---|---|
|登記與日曆|run_manifest.json、calendar/{window}.csv、sources.csv（view/window/seed/path/filter/hash/reuse_status）|
|所有步共用連續分數|scores/{window}/{view}/seed_{seed}.csv.gz；不存森林。模型庫可含五個視角以上，但每組最多四個。|
|Step 1|step1/{cells,daily,cv_summary,ema_slices,residual_acf}.csv|
|Step 2|step2/{live52_daily,live52_paired}.csv|
|Step 3|step3/{screen42,cells,daily,cv_summary,live52_paired}.csv；seed42 通過後續跑仍讀原三檔|
|Step 4|step4/{combinations,cells,daily,cv_summary,live52_paired}.csv；step4/winner.json 存排序依據、唯一 id、組件、規則或 null|
|Step 5|step5/status.json、step5/{purged_cells,purged_daily,purged_summary,dsr,atr_slices,ema_slices,residual_acf,phase1_daily,recent_daily}.csv，step5/oof/{window}.csv.gz（逐股日連續分數、方向、model_id）；沒有冠軍僅寫 skipped 狀態|
|報表|summary_report.md、timings.csv（view/window/seed、fit 或 reuse、fit_seconds、sleep_seconds）、errors.csv。空集合用有 schema 的空表或明確 skipped 狀態，報告不得讀回上一輪殘留檔。|

## 4　五步執行細則

**Step 1｜原版 OOF，零重訓。** 讀 base original 三年。gate_frame 讀 results/jianxuan_stage11_ema/index_features.csv（date,source_date,taiex_below_ema21,taiex_distance,taiex_ema21_slope,taiex_ema21_rejection）及 results/jianxuan_stage11_ema_inputs/taiex.csv（date,open,high,low,close）。兩表各自 date 唯一，行情依日排序；drift=(close/open−1) 的五個完整 session 算術均值，**用 source_date 查 drift**，其餘旗標已對齊 date，不再 shift。逐日 assert source_date < date、欄位有限，below/rejection 為 0/1。alert = below AND ((slope<0 AND rejection) OR drift<0)。regime 切片只看 below，與 alert 分開。

|規則 ID|按每一日期及一個 seed 或部署均分的決策|
|---|---|
|base_natural|s>0，無下限，Keep 對照。|
|base_thr0005|每天 s>0.0005，無下限；Stage10 排名第 3 的對照，也是可部署候選。|
|base_floor3|先 s>0，未滿 3 檔則依 s 降序、stock_id 字串升序補至 3。|
|base_alert_floor3|非警戒同 base_floor3；警戒用 s>0.0005 再補至 3。微弱正值壓回 0；端點 s=0.0005 依 remote_b 的減門檻再嚴格 >0 亦為 0，僅 floor 可補回。禁止用現實報酬破平手。|
|all_zero|所有方向為 0，只作診斷，永不進候選池。|

五組都報相同 OOF 日序列；另列 base 殘差與五規則 EMA 切片。seed-first 與 deploy-first 都先取連續分數再用該層規則（floor 不可跨 seed 排名）。original base 部署 CV 與 base_thr0005 部署 CV 應分別重現 0.0009695489349568247 與 0.0010253207010213706，絕對誤差 ≤1e−12。來源 results/jianxuan_stage10_phase2_ranking/ranking.csv；失敗則先查 key/聚合層而不進選模。

**Step 2｜期貨 52 日。** 原版 futures CV 用現成三年五 seed 分數；納入 Step 2 的 cells/每日分數可另存 step2/{cells,daily,cv_summary}.csv。Live 固定 fit 至 2026-08-31，9/1–11/18 每日更新 lagged 特徵、參數不變；每 seed 缺哪檔才補那個 RF，n_jobs=3。先試 S9，再試盤點到的 A0 五檔，再 fit，絕不執行會寫入 S9 OUT 的 s9_live.main。與 S9 歷史表對比須用 natural 逐 seed 判方向、同日先股均再 seed 均，然後加總 52 天；另列先平均五分數再判方向的部署行。兩種都列 base_total、total、paired_total_delta、iid_total_SE、block_total_SE、paired_mean_delta、block_mean_SE、日分數 SD。既有 A0 快照預期 seed-first 期貨減 base 總差 +0.000974170512，五日區塊總 SE 0.00926353973（results/jianxuan_stage11_literature/a0_summary.json）。只在同快照同計算方式比對。

**Step 3｜兩個獨立早停。** tug=TUG 全七欄，structure=STRUCTURE 全兩欄（名稱、複利、shift、OLS 端點定義直接採 features_s11.py）。兩者各自只取 seed42 的三個 original 年度；比較同 seed baseline 三年等權均分，使用未四捨五入浮點值。未嚴格高於即寫精確狀態 `Dropped at 1-seed screen`，禁止讀取或生成該臂其餘 seeds、Live 或參與組合。通過則補 64、128、256、512，共 15 格，另補五 seeds live52；報正式 decide（可能 Drop）。Step 4 的「勝出組」鎖為早停過關且完整 15 格 Keep 的組。單 seed 篩選屬資源分配，不能當作 Keep。單因子與 Step 4 均不以 Live 判斷入圍。

**Step 4｜先登記組合全集、只做分數運算。** V={base,wyckoff,futures} 加完整可用的 sbl 及 Step 3 勝出組。按字典序對 V 取所有包含 base、組件不重複且大小為 2、3、4 的組合；例如 base+wyckoff、base+futures+sbl、base+structure+tug+wyckoff。鎖定包含 base 以保留低 ATR 核心。k=|V|，組數為 Σ C(k−1,j), j=1..min(3,k−1)。ID 為 `mix__` 接排序後組件以雙底線串接；每組只試等權，每個組件權重為該組成員數的倒數，natural 無下限。從 CV/Live 相同股日、相同 seed 的連續 score 逐列算術平均；缺值或缺成員直接錯誤，禁止 skipna 改權重。全體候選均報 15 格 Keep、部署 CV 配對 CI、兩種 Live 差/SE。既有 base+wyckoff 須用正確的 52 日共同 manifest。

**選唯一冠軍。** 先合併 Step 1 的三個非基準規則、Step 2 futures/natural、Step 3 正式 Keep 單臂、Step 4 全組。wyckoff、sbl 在本規格只當組件。排除 base_natural、all_zero、早停者、原版 15 格不完整者、decide=Drop。依原版 **15 格 selection_mean** 由大到小（未取整），完全同分以組件數少者優先，再以 candidate_id 字典序。落選原因逐筆留存。winner.json 在讀取 Step 5 結果前封存；Live、Phase1、recent、purged 不破平手。不設第二順位遞補。

**Step 5｜唯一冠軍及必要對照。** 無 Keep：寫 status=no_original_keep，報表寫「維持現用 base RF」，結束。否則固定視角、門檻、種子與權重；只計算冠軍所需組件加 base 配對，All-Zero 由真值計分即可。
1. 五交易日 embargo 的三個相同驗證年、五 seeds；不得以 original OOF 補 purged。若冠軍是門控則僅讀／補 base；組合只讀／補其成員。在 **同一 purged 窗**重新得到 Keep、CI、Top-3、ATR 比例及 DSR。冠軍原版與 purged 的 base/冠軍 OOF 殘差和 EMA 切片並列表；original 冠軍由已保存的原版分數派生。禁止以 original base 對 purged 冠軍。
2. Phase 1 只 fit 一次每組件×seed，訓練日期 ≤2026-05-31；用每一官方日之前的已完成行情動態更新特徵。斷言 84 天、4,200 鍵、每日期 50 檔。輸出 base、冠軍、all_zero 的每日／總分、日均、勝率。
3. recent 為 2026-11-16..27 的十個實際交易日；同樣三行方法。每個 t 各自以最後已完成股票交易日為 train_end，每日重擬 preprocessor 與所需組件，評估鍵 50 檔，合計 500。禁止複製 11/13 凍結預測或 8/31 Live 分數。可用 results/jianxuan_stage11_literature/inputs/futures.csv 的歷史補檔（期貨冠軍）；列每日期、來源日及缺值覆蓋率。將 Phase1 與 recent 明標「已觀測，僅診斷」，不重選候選、不調門檻。

## 5　統計定義與判讀

- **官方分數及兩種五種子口徑**。令 r=(adj_close−adj_open)/adj_open，每一股日貢獻為 (2·bit−1)·r。daily 表保存 window、fold、date、candidate_id、estimand、n_eval、n_long、score、base_score、paired_diff；seed-first 的 n_long 為五 seed 的檔數均值。cells 表保存 fold、seed、official_score、base_official_score、delta、n_eval。每個年分數先按當年全部實際股日平均（等於各日按 n_eval 加權）；三年等權。selection_mean 為逐 seed 決策後的 15 格均值，deploy_mean 為先平均連續分數再決策的三年平均。兩者分欄，均不以 724 天簡單混算。Keep = selection_mean 高於 base、15 格嚴格贏至少 10、任何單年五 seed 平均差 ≥−0.00005。平手不算勝；decide 前 assert 相同完整主鍵，禁止 NaN 被忽略。
- **配對不確定性**。以單日成對差 d_t=候選−同窗 base 建立抽樣母體。固定 NumPy default_rng(42)，10,000 次；每年內均勻有放回抽 ceil(T/5) 個五交易日循環區塊起點，串接後保留前 T 日。各方法／base 共用同一組日期索引；CV 每次按抽中日的 n_eval 加權，在年內取均值、三年等權。CI 為差值抽樣分布的 2.5%、97.5% 分位數，SE 為樣本 SD(ddof=1)。部署 CI 預設取 deploy-first。Live 以 52 天單一序列，SE_total=52×SE_mean；另列歷史 iid 對照 sqrt(52)×sd(d_t,ddof=1)。A0 數字復核要採 literature/a0.py 的整批生成次序。報告明列「SE 是相對 base 的配對總差誤差」，與模型本身日分數 SD 分欄。每次比較的 CI 未作家族校正。
- **OOF 殘差**。用當日全體有效訓練宇宙股票計算未截斷 realized_alpha=r−mean_100_available(r)，以 50 檔評估鍵取子集；報殘差 e=realized_alpha−raw_score。raw_score 為五 seed 及所屬視角的原始均值。門檻、floor、alert 不改 α 預估，因此若門控勝出，其殘差會與同窗 base 完全相同；損益仍依各自 bits。對每個 stock_id×fold 據該年度完整交易日曆重索引；lag k∈{1,2,3} 只收前後與中間 k+1 個 session 均有資料的配對；不跨股、不跨年度、不跨停牌補接。逐股年內分別減去有效配對的 x、y 平均，跨組加總 Sxx、Syy、Sxy，報 rho=Sxy/sqrt(Sxx·Syy)、配對數與 fold，比照 stage11/part4/stats.py 的 residual_stats。無變異記 NA 與原因。
- **EMA 與 ATR 切片**。below=1 與 below=0（含恰等 EMA）分開；各組報部署日分數之等權平均、日數、股日數、與同組 base 的差。缺失狀態不得悄悄歸 0。ATR 使用 t−1 的 atr_normalized，在當日全 100 股票有效列以 rank(pct=True,method='average') 排名後取目標股。低組 ≤0.25，高組 >0.75；各報股日數、填 1 數、比例及缺失數。方向檢核為 purged 低組比例嚴格高於高組，空組不通過。
- **集中度**。Top3_net_share=purged 部署 OOF 全期三個最高「單日官方分數」之和／全期日分數之和，附分子、分母；分母絕對值 <1e−12 記 NA，分母為負時旗標提示不可直讀占比。勝率為 score>0 日數/T；年化 IR=sqrt(252)×日均分/日分數樣本 SD。
- **冠軍 DSR**。以 purged 的 T 個部署日分數、零基準，每日未年化 SR=mean/std(ddof=1)，樣本偏態 g、非超額峰度 K（scipy bias=False）。沿用 literature/stats.py 的公式但顯式傳入本次試驗家族，不能直接套遠端四臂硬編碼數字。M_screen=所有曾以 original CV 檢視的非基準具名配置數，含三個規則、一期貨、兩個 Step 3 臂（早停仍計）、每個已評 Step 4 組合一次；不把 seeds 算獨立策略。寫出名稱清單。兩個情境 M=M_screen 和 M_hist=M_screen+sum(results/jianxuan_stage10_audit_stats/comparison_counts.csv 的 comparisons)+5+results/jianxuan_stage11_part4/reality_check.csv 的單一 m_names（5 為沿用 Stage11 的 Stage10 候選計數口徑）。後者是歷史次數代理，可能重疊；勿宣稱獨立試驗數精確已知。
- DSR 的試驗間 SR 樣本變異 V：在相同 724 個日期對齊本次具完整 original 部署序列的候選與 results/jianxuan_stage11_part4/daily.csv 的歷史 CV 方法；排除 all_zero 診斷列、對完全相同序列去重、排除零 SD；記可用方法、缺少完整序列的試驗及 V。令 SR*=sqrt(V)·[(1−γ)Φ⁻¹(1−1/M)+γΦ⁻¹(1−1/(M·e))]，γ 為 Euler 常數。DSR=Φ((SR−SR*)sqrt(T−1)/sqrt(1−g·SR+(K−1)SR²/4))。分母無效或樣本不足記 NA，升級條件視為未通過。這是多次嘗試之下超過零基準的 Sharpe 診斷；證據來自近似試驗變異，時間相依另由配對區塊 CI 呈現。只以冠軍跑 purged，禁止為估 V 偷跑其他候選的 purged fits。

## 6　固定報表與交付驗收

summary_report.md 使用繁體中文。分數至少 8 位小數，判斷使用未四捨五入原值。每張表標窗、估計口徑、CSV 相對連結、缺值原因；未執行填「未執行」且保留行，不填 0。固定順序及欄位如下。

1. **執行範圍**：資料截止／來源快照、方法、命中 seed-fold 數、實際 fits、CPU 參數、執行與休息時間、未驗證時間戳／修訂。列 original 與 purged 的逐窗 train_end 和首驗證日。
2. **五規則與單組比較**：候選｜角色｜2023、2024、2025（逐 seed 均值）｜selection_mean｜deploy_mean｜Δ 對 base｜配對 95% CI（部署）｜勝格/15｜最差年差｜Keep/Drop。基準角色不自比宣告勝出。
3. **兩階段淘汰**：視角｜seed42 三年逐年分與均值｜同 seed base 均值｜差｜初篩狀態｜實際完成格數｜最終 Keep/Drop｜Live 狀態。
4. **多視角與 Live**：組件與權重｜original 三年均分（兩口徑）｜勝格/15｜CI｜Keep；另表為方法｜estimand｜52日總分｜base總分｜配對總差｜配對日均差｜iid SE_total｜block SE_total｜block SE_mean｜模型日 SD｜涵蓋日數。分別放 Step 2 與通過初篩的 Step 3、所有 Step 4 組合。
5. **唯一冠軍**：id、鎖定時間、選擇分數、平手處理；original／purged｜方法｜各年分｜兩種三年均分｜Keep｜勝格｜對 base 配對 CI｜勝率｜IR｜Top-3 占比｜M_screen/M_hist 與各自 DSR。未作 DSR 的格留 NA。切片表：協定｜方法｜EMA 狀態｜日數｜股日數｜平均日分｜對 base 差；協定｜方法｜lag｜rho｜配對數；ATR 分組｜方法｜股日數｜看多比例。Step 1 base 明列，即使 Step 5 跳過仍有結果。
6. **兩個已觀測視窗**：Phase1／recent｜模型｜train_end 或逐日重訓｜日數｜股日數｜總分｜日均｜勝率。近期再列日期｜訓練截止｜base 日分／累計｜冠軍日分／累計｜All-Zero 日分／累計；Phase1 連結 84 天明細。兩窗只診斷，不回饋選模。
7. **最終一行**：無合格者「維持現用 base RF｜original CV 無 Keep」；資料不足「暫緩判定｜冠軍 ID｜缺少的證據」；否則僅當冠軍 purged 仍 Keep、配對 CI 下界 >0、M_hist 的 DSR >0.95 且低／高 ATR 方向通過時寫「建議列入升級候選｜ID｜purged Δ、CI、DSR、ATR 比例」。其餘寫「維持現用 base RF｜ID｜未過條件」。這是快篩建議，不觸發部署。

後續實作的驗收案例（本次只訂規格）：

- 使用三種順序打亂的快取列比較，結果逐鍵一致；互換 fold、缺一個 seed/股票、同鍵重複、混入 11/19 均應被偵測。已知 S9 wyckoff 額外一天只允許在輸入 adapter 的具名日期篩法剔除。
- 微型分數面板明確測試負值、0、0.00049、恰為 0.0005、0.00051、同分補足三檔；同日翻轉 alert 只改警戒規則；不對 all_zero 套 floor。跨 seed 平均與投票不同的樣例須得到前者的部署決策。
- 修改 t 日全體 OHLC／當日籌碼，重建 t 日特徵應完全相同；變動 t 日 TWII bar，gate_frame(t) 不變。以跨年及缺席一日的面板驗證 lag 不跨缺口。驗證集標籤擾動不可改 fit、預處理或任何原始分數。
- 模擬通過／未過 seed42、同分冠軍與無冠軍：fit 呼叫計數器須證實 Step 1、4 為零、Step 3 拒絕者只評三格、Step 5 只確認被鎖定的唯一配方。改動 Live 分數不可改 winner.json 的候選或決勝鍵。
- 中斷一個 seed 的暫存寫入再啟動，已驗證的其他 seed 不重跑；破壞一個上游 SHA，只有依賴該 SHA 的節點失效。相同輸入第二次完整執行新增 fit 數為零。輸出檔只落在 R，模組載入期間 sys.modules 不得出現 torch。
