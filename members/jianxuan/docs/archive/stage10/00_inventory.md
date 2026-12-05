# 11/23 RF 盤點

## 從來源到預測

以預測日 t、股票 s 為鍵。原始市場檔加更新檔 → 逐股刪除全 −1 的佔位列、標示缺值 → 建立全股票 t 日空鍵 → 算因果特徵與截面排名 → 用過去各日 100 股中有紀錄的股票訓練 → 取 Top50 產檔。更新檔的 y 已刪除。每日重訓另從歷史開收盤價取目標。[每日入口](../stage8/daily_retail.py) [清理與載入](../stage7/live_period.py) [每日核心](../daily/daily_retrain.py)

| 進模型的欄位 | 計算所用資料與時間 |
|---|---|
| intraday_return_1d、daily_return_1d、momentum_5d、price_range_1d | 前一個股交易日的還原 OHLC，收盤對照 t−2、t−6，振幅除以前收。 |
| relative_volume_20d、relative_amount_20d、trade_size_ratio_20d | t−1 股數、金額、每筆股數相對 t−20 至 t−1 均值。 |
| foreign_ownership、foreign_net_buy_ratio、trust_net_buy_ratio | 每日版用 t−1 外資持股率、外資與投信淨額，後兩項除以同日股數。持股率若缺才回 t−2。Phase 1 凍結檔三欄皆 t−2。 |
| rsi_normalized、sma_distance、macd_normalized、atr_normalized、bb_width | 供應檔 t−1 的 RSI/100、還原收盤相對 SMA、MACD 與 ATR 相對收盤、布林帶寬度相對中線。 |
| stock_id | 檔名與 metadata 的字串 ID，使用訓練集詞彙做 one-hot。 |
| body_ratio、signed_body_ratio、upper_shadow_ratio、lower_shadow_ratio、intraday_return_mag | t−1 的實體、帶方向實體、兩個影線相對振幅，以及絕對日內報酬。 |
| churn_body、vsa_absorption、vol_lower_pinbar、vol_marubozu_thrust、dist_20d_high、dist_20d_low | 前日相對量與實體、振幅、下影線的組合，以及前收到過去 20 個交易日高低點的距離。 |
| excess_return_1d、rank_intraday_return_1d、rank_relative_volume_20d、rank_foreign_net_buy_ratio | 前日個股收盤對收盤報酬減最近合格的加權指數報酬。其餘三欄將已延遲的值在預測日可用股票間排名。加權指數最新觀測必須嚴格早於 t，最多 5 個日曆日。 |
| margin_change_ratio、margin_change_5d、margin_utilization、short_margin_ratio、short_change_ratio、rank_margin_change_ratio | FinMind 的前日融券、融資餘額與額度，搭配同日市場量。5 日變化用 t−1 對 t−6。先按股日等值左連，再逐股延遲一次，最後做排名。 |
| daytrade_ratio、daytrade_ratio_rel20、daytrade_imbalance、rank_daytrade_ratio | FinMind 當沖股數除以成交量、相對 20 日均比率、買賣金額差除以成交額、截面排名。與融資融券採同一延遲。 |

共 41 個邏輯欄位，等於 F0 保留 16 欄、α 新增 15 欄、融資當沖新增 10 欄。威科夫版再加 effort_result_ratio_3d、price_deceleration、wyckoff_spring、wyckoff_upthrust、no_supply_3d、clv_3d、coiling_compression、rank_clv_3d。前七項按股使用還原價量及 ATR，整組延遲一個交易日，再對 clv_3d 做截面排名。表中 t−1 表示資料所屬交易日，實際到達時間與改版見審核。[F0 公式](../../../shared/features.py) [α 公式](../final/features.py) [法人](../stage5/s5_d_institutional_t1.py) [融資當沖](../stage8/s8_a_retail_flows.py) [威科夫](../stage8/s8_c_wyckoff.py)

## 學習與評分

歷史標籤 α = clip(r − 當日所有訓練列的平均 r, −0.04, 0.04)，r = (還原收盤 − 還原開盤) / 還原開盤。當日已實現截面均值只進訓練目標。官方計分用未截斷的個股 r。每折只對 train 擬合中位數、標準化和類別編碼。森林為 300 棵、葉節點至少 100 筆、特徵抽樣 sqrt、有放回抽樣。每日版在最新歷史資料上為 42、64、128、256、512 各訓練一棵森林，平均連續分數 > 0 才填 1。[目標與模型](../final/model.py) [每日執行](../daily/daily_retrain.py)

三折訓練皆從 2020 開始，分別截至 2022、2023、2024 年底，各驗證次年。先依交易日切，再以官方 50 股過濾驗證列。Stage 1 的 run_cv 對連續分數固定套 top_half，natural 由保存的分數另算。Stage 9 的 common9 按 Spec 選擇額外特徵、模型、目標、權重，只回傳逐折逐 seed 的連續分數，s9_eval 才套決策規則。各年先平均五 seed，再等權平均三年，與每 seed 先等權平均三年再平均五 seed 等價。[切分](../../../shared/splits.py) [Stage 1](../stage1/common.py) [Stage 9](../stage9/common9.py) [評分](../stage9/s9_eval.py)

## 上傳版本的證據

| 場次 | 可核實的內容 |
|---|---|
| 11/16 | Downloads 的 submission-2-2026-11-16.csv 與本地 jianxuan_rf_final_alpha_2026-11-16.csv 全表相同。可辨認的是 2025 年底凍結版。|
| 11/17 | 交接稱凍結 α，工作區內有不同訓練截止日版本，仍待官方 current 紀錄。 |
| 11/18 | 網站下載檔有 9 個 1，本地 daily_alpha_t1 natural 有 13 個，按 ID 比較相差 14 格。下載時間在截止前，後續可能有替換。 |
| 11/19 | 網站下載檔與 retail natural、retail top_half 的 50 格均相同。從 binary 檔無法辨識當天採哪個決策規則。 |
| 11/20、11/23 | 交接記載採 retail natural。本地有相應的 CSV、分數及訓練 JSON。缺截止時的網站紀錄。 |
| 11/24 | 本地備妥現用、威科夫、等權平均三檔。後兩者相同，與現用差兩格。備檔不代表已上傳。 |

三份下載檔的 macOS kMDItemWhereFroms 指向 final.html2026.csie.org/api/submissions/。下載副本本身沒有 current/historical 狀態。可用 pandas.read_csv(dtype=str) 比較日期表頭、順序與逐 ID 的內容。每日入口預設從舊提交取順序並自製日期表頭；實際場次範本與 Submission Status 是最後裁定依據。Phase 1 本機最高檔有 4,200 格，內容逐格符合舊 Stage 10 的 RF seed 42 逐日前半數。產生器限定訓練至 2025-12-31。官方最高分與 TA 門檻仍需團隊帳號紀錄核對。[交接](../CODEX_HANDOFF_zh.md) [提交目錄](../../../submissions/) [Phase 1 產生器](../stage8/phase1_frozen_retail.py) [舊 Stage 10](README.md) [正式規則 pp.2–4](../../../final.pdf)
