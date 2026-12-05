# 2023–2025 的預註冊 RF 比較

對照為 retail α RF natural。每一年度都用相同 Top50 驗證鍵，五個 seed 分別以連續分數 > 0 決策。官方分數為每股日帶方向的未截斷日內報酬平均，報告的 CV 對三年等權。另列部署做法的 CV，先平均五個 seed 的連續分數再決定 0/1。兩種聚合順序各回答不同的問題。[預註冊](PREREG.md) [評分實作](eval_cv.py)

2023 年 seed 42 對照重訓後，逐列分數對既有 Stage 9 檔的最大絕對差為 3.47 × 10⁻¹⁸。通過預註冊的核對後，重用三年五個 seed 的原 base 和威科夫分數。分類器共需 30 次新訓練，另有這次重訓核對。三組輸入均排除月營收。讀入課程歷史 CSV 後，在建特徵以前限至 2025 年底。[重訓核對](../../../results/jianxuan_stage10_cv/preflight.json) [兩種分類器](fit_cv.py)

## 重現

在 repo 根目錄用下列兩條命令依序執行。先還原輸入檔與套件版本，核對 SHA-256。若有另一台機器或程式用非標準名稱下載正式資料，可建立 members/jianxuan/stage10/PAUSE_CV 讓實驗等待；待正式流程結束後移除。已完成的折與 seed 會比對輸入及輸出指紋才重用。[輸入檔](../../../results/jianxuan_stage10_inputs/sha256.csv) [套件](../../../results/jianxuan_stage10_inputs/environment.json)

```sh
.venv/bin/python -m members.jianxuan.stage10.guard_cv
.venv/bin/python -m members.jianxuan.stage10.guard_cv eval_cv
```

## 結果

下表為相對 retail 對照的差值。部署差在同一批 CV 股日先平均五個 seed 的連續分數再二值化。23 天情境採選模 CV 差乘 23，供對照任務指定的總分標準差 0.019。[全表](../../../results/jianxuan_stage10_cv/cv_table.csv) [逐年部署分數](../../../results/jianxuan_stage10_cv/deployment_fold_metrics.csv)

| 候選 | CV 分數 | 對照差 | 勝／15 | 最差年差 | 單側 p | 部署差 | 23 天情境 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| equal_wyckoff | 0.00096804 | +0.00003466 | 14 | +0.00002828 | 0.0184 | -0.00002397 | +0.000797 | Keep |
| market_offset | 0.00099192 | +0.00005854 | 10 | -0.00001051 | 0.2728 | +0.00004415 | +0.001346 | Keep |
| sign_classifier | 0.00094349 | +0.00001011 | 8 | -0.00011296 | 0.4787 | -0.00002667 | +0.000232 | Reject |
| weighted_classifier | 0.00091239 | -0.00002099 | 6 | -0.00003809 | 0.7888 | -0.00004640 | -0.000483 | Reject |

p 值未校正多重比較，也未作為第四個 Keep 條件。威科夫重用已看過的 Stage 9 分數，逐 seed 過關，但依照實際部署的聚合順序，其 CV 略低於對照。市場位移剛好達 10 勝，區塊檢定仍有很大不確定性。加權相對等權分類器也未通過預設三條件；無法用這項實驗將 E1 的失利歸因於未加權。分類器學習的是截斷 α 的方向，官方計分採原始 r。[直接配對](../../../results/jianxuan_stage10_cv/summary.json)

2023、2024、2025 折的訓練期市場均值依序為 −0.00064754、−0.00056985、−0.00062052。每年驗證鍵為 11,950、12,099、12,140 股日，保留實際交易鍵。等權與加權分類器 15 次 fit 各用 333.96、269.81 秒牆鐘，另有對照重訓 16.26 秒，每次最多 7 個 worker。實際核心分鐘未量測。每折記錄訓練輸入、前處理狀態、α 指紋及時間。[各折記錄](../../../results/jianxuan_stage10_cv/parts/) [15 格逐項分數](../../../results/jianxuan_stage10_cv/fold_seed_metrics.csv) [每 seed CV](../../../results/jianxuan_stage10_cv/seed_cv.csv)

如需重現舊版 FinMind，請在獨立工作副本內將封存的 margin.csv.gz 與 daytrade.csv.gz 解壓至該副本的 data_finmind/。再核對 sha256.csv 和 code_sha256.csv。產生正式每日檔案的工作副本繼續使用自己的資料版本。[封存副本與清單](../../../results/jianxuan_stage10_inputs/)

11/25 另行預註冊的第五個候選「截面排名目標」已完成，7/15 勝、三年 CV 差 −0.00000581，淘汰。[完整後續實驗](followup/results.md)

### 前五名的部署決策有多大差異

在相同的 724 個交易日、36,189 個股日重播五個 seed 平均後的決策。五個候選相對現用 RF 的三年平均增益均為正，但五交易日配對區塊 bootstrap 的個別 95% 區間都包含零。RF 門檻 0.0005、RF 加借券與威科夫逐年均為正。第一名 LightGBM B 相對第二名 RF 與 LightGBM A 等權平均，分數差 +0.00001089，95% 區間 [−0.00010080, +0.00012136]，每天平均 3.10 檔預測不同。拿掉 2024 或 2025 任一年，剩下兩年平均的名次就會對調。這些區間以先前依 CV 選出的五個方法為條件，完整候選搜尋造成的偏差仍在。[預先登記](diagnostics/top5_prereg.md) · [六組差值、逐年與多重比較區間](../../../results/jianxuan_stage10_top5_diagnostics/comparisons.csv)
