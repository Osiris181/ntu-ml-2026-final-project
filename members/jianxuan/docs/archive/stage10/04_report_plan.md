# 「還沒收斂」期末報告寫作底稿

**推薦 retail α RF 迴歸，五個 seed 的分數平均後大於零填 1。** 相同部署規則下三年度 CV 為 0.000970，威科夫特徵集成為 0.000946。市場位移為 0.001014，但相對基準的增益小、跨年度不一致。現用模型只需準備一組特徵和五座森林，代價是每日重訓、晚間資料依賴，以及難以對個股預測給出線性分解。這份推薦凍結在本輪 CV 與運作成本；後續已選版本的結果只能補充報告。研究資料仍有公告時點與歷史修訂限制。[CV 全表](../../../results/jianxuan_stage10_cv/cv_table.csv) [部署建議](05_deploy.md) [資料審核](01_audit.md)

## 七頁內的安排

| 頁 | 要回答的問題與圖表 |
|---|---|
| 1 | 誰要在何時做什麼決策？用一筆股日說明開收盤、0/1 和帶正負號的官方分數。報出推薦及最重要限制。 |
| 2 | 09:00 前看得到什麼？以資料流圖呈現 100 股訓練、50 股驗證、逐股延遲後才截面排名；標出訓練目標使用當日收盤。 |
| 3 | 如何重現各方法？列資料截止、rolling 範圍、前處理、特徵版本、超參數、seed 數、判斷規則及每軌搜尋預算。 |
| 4 | 哪些方法的分數較高？放三年度、命中率和各種穩定度；明示調參時重複使用 CV 的次數。 |
| 5 | 跨期間是否維持？將 Phase 1 凍結回算、真正的 walk-forward、Phase 2 凍結回溯與網站採計分欄。說明沒有相同作法兩階段結果的地方。 |
| 6 | 為何輸贏？展示 ATR 基準、最差列、每日尾端、beta 和特徵群組重要性；說明這些是關聯診斷。 |
| 7 | 推薦理由、擴充與維護成本、運作風險、工作分配與參考文獻。每人按實際完成工作及版本署名。 |

正式規則要求至少四個 ML approach、一個最終推薦、優缺點及團隊分工。一隊一份，可讀字級、最多七頁 A4。全隊使用競賽隊名提交 Gradescope，截止台北 12/30 13:00，報告占 1440/1920 分，程式至少保存至 2027/01/31 23:59。課程動機投影片將「只以已知輸入做決策」、時間切分及監測漂移列為檢驗重點。[正式規則 pp.3–4](../../../final.pdf) [課程動機教材](../../../Financial_Prediction_with_SDAI_Motivation.pdf)

## 四種以上 ML 方法的數字與可比性

CV 主欄採原方法的年度等權官方分數。live 僅引用已選方法的歷史凍結回算，單位為共同期間總分或配對總差，個別列明。破折號代表該版本無可核對的同規格結果。Phase 1 walk-forward 未執行；目前已超過 TA 門檻，沒有為補表新跑 84 日。Jan–May holdout 欄保留，Stage 10 未計分。

| 方法與決策 | CV | Phase 1 逐日重訓 | live 凍結回溯 | RF 本輪 holdout |
|---|---:|---|---|---|
| Ridge α，線性 L2，分數 > 0 | 0.000558 | — | Stage 7，52 日總分 0.133633 | — |
| 加權 RF 分類，p > 0.5 | 0.000912 | — | — | 未執行 |
| LightGBM A，逐輪加樹，分數 > 0 | 0.001054 | — | Stage 9 相對 base 共同日總差 −0.052309，逐 seed 決策 | — |
| LSTM E12，20 個交易日的 F0 序列 | 0.000655 | — | — | — |
| retail RF α，natural | 0.000933 | — | 同期 52 日、五 seed 先平均，總分 0.190658 | 未執行 |
| retail 與威科夫兩組 RF 分數各半 | 0.000968 | — | 同期同規則總分 0.204128 | 未執行 |
| ATR 最低半數填 1，非 ML 參考 | 0.000627 | — | — | — |

RF 兩個主欄的 CV 為逐 seed 決策後統計。LSTM 原實驗只訓練 seed 42；Stage 6 複製該列不會產生五次獨立實驗。Ridge 是確定性模型。各方法的特徵與 lag 有差別，表中比較的是可重現的整條流程。[Ridge、LSTM CV](../../../results/jianxuan_stage6_v1/models_natural_rule.csv) [Stage 7 回算](../../../results/jianxuan_stage7_v2/live_period_table.csv) [LightGBM CV](../../../results/jianxuan_stage9_cv_v1/cv_table.csv) [LightGBM 回算](../../../results/jianxuan_stage9_live_v1/live_table.csv) [RF 同期重算](../../../results/jianxuan_stage10_audit_stats/report_zh.md) [ATR](../../../results/jianxuan_stage0_v1/naive_and_vol_neutral_diagnostic.csv)

**兩階段穩定度的證據上限。** Phase 1 的 0.002357 是固定至 2025 年底、法人 t−2、seed 42、每天 top_half 的檔案回算。對應本地 4,200 格已核對。多次上傳取最大值會偏高。Phase 2 的正式總分 0.034332 是使用者提供的團隊六場快照，期間有版本差異，第 74 名與零次強制繳交都無法還原每日的模型或其貢獻。取得逐場 current 檔與採計分後，僅對有身分證據的已選方案分段呈現。9/1 後答案已經看過並影響過 Stage 7 決定；不同訓練截止日、規則、期間與總天數不能直接相減當成兩階段的泛化差。LightGBM 的 CV 增益在這段已見期間反轉，可能涉及選模偏差及市場差異，現有證據無法識別原因。[Phase 1 配對表](../../../results/jianxuan_stage8_phase1_combo_v1/phase1_scores.csv) [上傳版本盤點](00_inventory.md) [不確定性](01_audit.md)

## 效率、擴充性與解釋

| 方法 | 實作／計算與可擴充性 | 解釋方式與侷限 |
|---|---|---|
| Ridge α | L2=1，解一個線性問題，部署只需係數與前處理；新增大量分類欄時注意 one-hot 維度。 | 展示標準化後係數與符號，說明相關特徵可分攤係數。[實作](../stage4/s4_2_ridge.py) |
| RF 分類／迴歸 | 300 棵、sqrt、leaf ≥100。可按樹平行，訓練時間隨樣本與森林數增加。等權／加權分類各 15 fits 為 334／270 秒牆鐘。兩組特徵集成每天需要兩套五 seed fit。 | 群組 permutation 與最差股日並列，說明模型對特徵的依賴及分數在零附近易翻轉。[逐次計時](../../../results/jianxuan_stage10_cv/parts/) |
| LightGBM A | 31 葉、600 棵、學習率 0.02，其他固定參數見 LGBM_A。逐棵修正殘差，增加分箱、特徵與輪數會改變時間和記憶體。 | 可讀分裂、畫群組置換，保留完整搜尋族群，避免只解釋驗證冠軍。[規格](../stage9/common9.py) |
| LSTM E12 | 每股 20 日序列，32 隱藏單元、dropout 0.2、Adam 0.001、6 epochs。每折含 learning curve 的 CPU 訓練牆鐘 32.5–45.0 秒，另計序列組裝。新股有暖機限制。 | 遮蔽整段同組歷史再評分；隱藏狀態本身無直接金融解釋。[E12 規格](../../zhenci/e12/E12_report.md) [計時](../../zhenci/e12/outputs/runtime.csv) |
| ATR 規則 | 每個交易日依前日 ATR/還原收盤價排序。可直接查前日資料，無訓練成本。 | 解釋低波動偏好，提供無 ML 的選股門檻。[診斷](../stage0/diagnose.py) |

每日更新時間要從下載開始量到模板檢查完成；另列等資料、前處理、訓練、推論、驗檔及使用核心數。表中分類器和 E12 的秒數只涵蓋指定步驟。Ridge、LGBM 與正式每日更新缺同機、同口徑完整計時，維持「未量測」。全體模型的擴充敘述屬資料結構與演算法的判讀，無實測倍速主張。

## 誤差分析與特徵群組

1. 舊 α top_half 的 ATR 最低半數規則為 0.000627，固定每個 ATR 五分組內做 top_half 仍有 0.000418。兩套各自獨立決策，不能相加分解原模型收益。舊 α 最差 100 列中，94 列為預測 0 而上漲，66% 落在當日 ATR 最高五分位；原版日得分對市場代理的斜率約 −0.31。附上含股號、日期、還原報酬及特徵的原始列，另將原始價格品質疑點列出。這些數字適用舊 top_half。[ATR 實驗](../../../results/jianxuan_stage0_v1/naive_and_vol_neutral_diagnostic.csv) [最差列](../../../results/jianxuan_stage0_v1/worst100_alpha.csv) [統計](../../../results/jianxuan_stage0_v1/summary.json) [beta 來源](../stage0/README.md)
2. 主表的日均與樣本標準差取逐日官方分數；日勝率是正分天數占比，另報股日方向命中率。最大回撤用比賽的累加分數，從零起算峰值至其後谷底。beta 以每日策略分數對當日目標股等權日內報酬作含截距迴歸。TAIEX 若只有收盤對收盤，另列不同口徑，不能寫成日內指數 beta。
3. 群組重要性欄要填「官方分數原值 − 整組置換後分數均值」。先固定價格／技術、法人、K 線量價、融資、當沖、威科夫群；凍結模型、僅在 CV 驗證鍵上操作，按日用同一股票排列共同移動同群欄，保持跨股分布與組內相關。跨股共享的全域欄改用日期區塊置換。固定 seed 42、各群 10 次，結果見本頁末的跨方法群組比較；未依排名刪欄。Stage 2 已存的是舊版逐邏輯欄置換，不同口徑不可當群組數字。[舊重要性表](../../../results/jianxuan_stage2_1_v1/permutation_importance.csv)

## 可重現性與揭露清單

- 歸檔程式、輸入 SHA-256、課程原始快照、兩份 FinMind 壓縮快照、套件版本與硬體。FinMind 原檔最後更新時間為台北 11/23 23:06 與 23:08；這是本機修改時間，無法推回每筆歷史的首次下載時間。保存原檔版本、API dataset、請求區間、到達時區與重試紀錄。重現時先驗解壓後 hash，維持正式目錄只讀。[快照與版本](../../../results/jianxuan_stage10_inputs/) [程式與命令](03_results.md)
- 列出 100 股訓練、Top50 驗證、年切分、精確鍵、一折一個中位數／標準化器、one-hot、α 截斷 ±0.04、五 seed 42/64/128/256/512、自然門檻與先後兩種平均順序。沿用全期給定股票母體，對早期可能存在的存活者偏差披露限制。[特徵](00_inventory.md) [事前規則](PREREG.md)
- 每群特徵標示來源時區、原始交易日、首次發布或服務更新證據、延遲、修訂風險。列出本軌三項實際偏離：法人 t−1 用到更近消息但存在延後／修訂；每日重訓想適應近況卻改變凍結協議；Stage 7 曾參考已見 live 改選模型，後續 live 不再有獨立性。月營收時間無法證實的兩組結果整體隔離。[隊規](../../../context/README.md) [偏離紀錄](../daily/daily_retrain.py) [FinMind 公布證據](01_audit.md)
- 隊友 E7 已檢視相同 holdout。團隊若以全隊一次計，沿用既有紀錄並保留本 RF 欄空白。若以每軌一次計，在所有方案及推薦凍結、舊執行紀錄核對與明確授權之後，才可一次性啟動 RF 腳本。新結果仍須標註該期間在團隊層級已見；不能看完後改選。[隊友紀錄](../../zhenci/README.md#L193) [待授權腳本](run_holdout_once.py)
- 方法及軟體文獻列入七頁版面，並引用資料與團隊各自實作。[Breiman，Random Forests](https://link.springer.com/article/10.1023/A:1010933404324) [Ke 等，LightGBM](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) [Hochreiter、Schmidhuber，LSTM](https://pubmed.ncbi.nlm.nih.gov/9377276/) [scikit-learn Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

若未來另獲 RF 單軌授權，指定入口為 `.venv/bin/python -m members.jianxuan.stage10.run_holdout_once --confirm-rf-only-run`。它讀取本輪封存的 FinMind 版本，固定 retail、威科夫各半、市場位移、等權／加權分類五方案，全部預測存檔後才計算 holdout 指標。執行後不能用結果改推薦。這份腳本本輪只作靜態審查。

## 可直接放進報告的風險比較表

取 2023–2025 三個 CV 年的 724 個交易日連接，36,189 個相同股日。五 seed 方法採先平均模型分數再決策；Ridge 與 LSTM 只用已保存的 seed 42。各日等權，故日均與三折等權選模分數略異。回撤以累積分數單位表示正的跌幅。[逐年與合併統計](../../../results/jianxuan_stage10_report/risk_metrics.csv) [每日重算依據](../../../results/jianxuan_stage10_report/daily_contributions.csv) [資料指紋與定義](../../../results/jianxuan_stage10_report/definitions.json)

| 方法 | 每日平均 | 每日標準差 | 最大回撤 | 日勝率 | 股日命中率 | 市場代理 beta |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.000971 | 0.004175 | 0.04296 | 58.1% | 51.2% | -0.114 |
| equal_wyckoff | 0.000947 | 0.004152 | 0.04477 | 59.1% | 51.2% | -0.115 |
| market_offset | 0.001015 | 0.004668 | 0.04108 | 57.9% | 53.2% | -0.429 |
| sign_classifier | 0.000944 | 0.004622 | 0.04972 | 57.7% | 52.4% | -0.384 |
| weighted_classifier | 0.000924 | 0.004137 | 0.04660 | 57.5% | 50.9% | -0.132 |
| ridge_alpha | 0.000559 | 0.004211 | 0.06389 | 55.7% | 49.6% | +0.156 |
| lstm_e12 | 0.000658 | 0.005469 | 0.07577 | 54.3% | 54.9% | -0.534 |
| lgbm_a | 0.001022 | 0.003897 | 0.03829 | 59.1% | 50.8% | +0.025 |

效率與解釋欄配用上方「效率、擴充性與解釋」表。現可填入的訓練及推論牆鐘取自各 fold 的實測紀錄，端到端每日更新時間待量測；八個已列方法的群組 permutation importance 見下方。報告撰寫時保留缺值，勿填零。[逐次計時](../../../results/jianxuan_stage10_report/saved_timing.csv) [重算命令的模組](report_metrics.py)

11/25 補齊現用 α RF（seed 42）的驗證集群組 permutation importance。三年等權分數降幅依序為融資融券 0.000134、價格／技術／成交活動 0.000109、當沖 0.000092、法人 0.000087、K 線量價形態 −0.000018。這是最先完成的基準列。[各年與解讀](followup/results.md) [原表](../../../results/jianxuan_stage10_followup/group_importance.csv)

跨方法群組比較已完成。七個表格模型與 LSTM E12 在共用股日上重現三折原始決策，套用 1,110 次預註冊置換。現用 RF 與 LightGBM A 對融資融券的三年平均降分分別為 1.34、2.64 基點；Ridge 與 LSTM 的最大降幅均來自價格／成交群（4.77、2.41 基點）。此圖可置於報告第六頁，圖說應保留 seed 42、年度等權與模型實際使用欄位的差異。[診斷與逐年來源](diagnostics/results.md) [可直接排版的 SVG](../../../results/jianxuan_stage10_pi/group_importance.svg)
