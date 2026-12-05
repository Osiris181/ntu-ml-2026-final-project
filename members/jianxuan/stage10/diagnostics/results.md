# 跨方法的特徵群組重要性

本表衡量一個已訓練模型在同一批股日上有多依賴某組特徵。每格是原本官方分數減去整組擾動後分數，正值表示擾動使得分下降。每折使用 seed 42，先平均十次置換，再對三個年度等權。所有結果用於報告解釋，訓練、評估、模型推薦各沿用原來的決策。[事前規格](PREREG.md)

Ridge 用原本的法人 t−2 欄位，retail 模型用法人 t−1。LSTM 交換同一天兩檔股票的整段 20 日特徵組；全域行情需要跨日打亂五個交易日的區塊後重建序列。線性與樹模型則在當日各有效股之間共同置換該群所有欄位。表內每列採其原有特徵定義及決策規則；不同列的「價格與成交活動」涵蓋的欄位與時間長度可能不同。負值表示這個模型在這批驗證資料置換後分數較高，不能推論刪除該群重訓的效果。不同群的分數變化不應加總。

## 三年等權結果

單位為基點，1 基點等於 0.0001 官方分數。空缺表示該方法沒有這項特徵群。

| 模型 | 價格／成交 | 法人 | K 線量價 | 融資融券 | 當沖 | 威科夫 | 全域 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 現用 RF | +1.09 | +0.87 | -0.18 | +1.34 | +0.92 | — | — |
| RF 與威科夫平均 | +1.47 | +1.22 | +0.27 | +1.63 | +0.92 | +0.30 | — |
| RF 加市場均值 | +2.54 | +1.17 | +0.99 | +1.95 | +1.24 | — | — |
| 等權 RF 分類 | +2.37 | +1.43 | +1.00 | +2.31 | +0.85 | — | — |
| 加權 RF 分類 | +1.94 | +1.00 | -0.15 | +1.34 | +0.79 | — | — |
| Ridge α | +4.77 | +0.24 | +0.67 | — | — | — | — |
| LightGBM A | +2.46 | +2.11 | +0.94 | +2.64 | +1.87 | — | — |
| LSTM E12 | +2.40 | +0.68 | — | — | — | — | +0.78 |

現用 RF、威科夫平均版與 LightGBM A 三者平均降幅最大的群組都是融資融券。Ridge 與 LSTM 的價格／成交群最大；兩者皆未使用融資融券，LSTM 的全域欄跨日置換也使平均分數下降。RF 加回訓練期市場均值後，價格／成交的置換影響變大，顯示改門檻會改變哪些擾動足以翻轉 0/1 決策。這些差值衡量既有模型在同一批驗證年的反應，不能據以推算換模型的加分。

八個方法各三折，共 24 個模型／折，36,189 個歷史驗證股日上的原始分類均與保存版本一致。LSTM 機率重播最大絕對差為 1.20×10⁻⁷ 以下。共 1,110 次組別置換，現用 RF 的 150 次與前次結果一致。[逐年原表](../../../../results/jianxuan_stage10_pi/group_importance.csv) [表格模型核對](../../../../results/jianxuan_stage10_pi/tabular_parity.csv) [LSTM 核對](../../../../results/jianxuan_stage10_pi/lstm_parity.csv) [報告用圖](../../../../results/jianxuan_stage10_pi/group_importance.svg)

## 重現方式

沿用 Stage 10 已封存的課程檔雜湊與 FinMind 快照。表格模型使用專案環境加 LightGBM 4.7.0；LSTM 使用專案環境加 PyTorch 2.15.0 與原 E12 fold checkpoints。從 repo 根目錄在有相應依賴的環境中依序執行以下命令。guard 會讓正式資料與產檔程序優先。若重播完整批次，使用獨立工作副本及新的 results/jianxuan_stage10_pi 目錄。[輸入與程式指紋](../../../../results/jianxuan_stage10_pi/fingerprints.csv) [專案套件](../../../../results/jianxuan_stage10_inputs/environment.json)

```sh
python -m members.jianxuan.stage10.guard_cv diagnostics.tabular
python -m members.jianxuan.stage10.guard_cv diagnostics.lstm
python -m members.jianxuan.stage10.diagnostics.summarize
python -m members.jianxuan.stage10.diagnostics.plot
```

最後一條命令使用 Matplotlib 3.10.0 製圖。匯總程式會查核每個方法原始預測的重播、各折應有的群組與重複次數、重要性的減法及上一批現用 RF 逐次置換值。
