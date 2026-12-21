# Stage 10 續跑的 CV 預先登記

在新 fitting 和重算前固定。所有訓練與選擇使用 2020–2025 的原始檔。三個 expanding folds、實際 target evaluation keys、42/64/128/256/512。固定對照為 Stage 9 base/natural（法人 t−1，41 邏輯欄）。用其已存逐列分數及 wyckoff 分數，驗證完整的 fold/date/stock_id/seed 鍵。新分類器採相同資料組裝和前處理。避免把資料版本差異歸因於模型，另外以相同輸入重做 base 的一個 seed/折分數一致性檢查；若不符，重做同版本全對照並揭露差異。本次不接觸 live、Phase 1 與 holdout 評分。

| 候選 | 唯一改動與決策 |
|---|---|
| equal_wyckoff | 固定 1:1 取原始連續分數平均，>0。已知 Stage 9 結果的複核。 |
| market_offset | 每折各交易日先算訓練股票未截斷日內 r 均值，再對所有訓練日等權平均。對保存的 α 分數加此常數，>0。 |
| sign_classifier | 只更換學習形式，sign(clipped α) 的等權 RF 分類，概率 >0.5。 |
| weighted_classifier | 同一分類器加 sample_weight=abs(clipped α)，額外對 sign_classifier 做成對比較以隔離權重。 |

α 為個股日內報酬減同一訓練日全體股票平均，截於 ±0.04。兩種分類器均使用 retail 的 300 棵、min_samples_leaf=100、max_features=sqrt、bootstrap=True、無 class_weight、無調參。零 α 標籤為 0，加權臂權重為零。

各候選與固定 baseline 比較三條件：三個年度等權、各年五個 seed 平均的分數差 > 0，15 格至少 10 勝，任一年平均差 ≥ −0.00005。三者全過才 Keep。加權對等權另報同規則；這項診斷不改變主判定。每 seed 的 CV 為三年等權。另列五 seed 的 CV 樣本標準差與部署版本（先平均分數再二值化）的結果。得分按股日列加權，無論當日實際股票數，鍵與共享評分器一致。

單側 H0 平均差 ≤ 0 的區塊 bootstrap：在每年內以 5 個連續交易日作 circular block，重抽至同年原日數，所有股與 seed 同步；按抽中日期的實際股數合計貢獻與列數，各年等權，B=10000、亂數42。以中心化重抽差 ≥ 觀測差之加一校正比例報 p。p 是附加描述，未做多重校正，不增設 Keep 條件。禁用 Phase 1/live 結果做排序，無後驗延伸實驗。所有模型順序 fit，RF 最多 7 個 worker，BLAS 限 1；正式資料或產檔程序啟動時暫停 CV。
