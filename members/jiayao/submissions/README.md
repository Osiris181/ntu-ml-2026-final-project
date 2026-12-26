# 深度學習組提交檔（Phase 1 / Phase 2 / Phase 2 回放）

用 `uv run python -m analysis.export_submissions --phase2-sample <12/23 官網範本> --replay <回放資料夾>` 產生。
每個檔都以官網的 sample_submission 為底稿，只替換 0/1：表頭、股票順序、UTF-8 BOM、CRLF 換行與官網範本逐位元組相同，可以直接上傳。
回放檔用 12/23 的範本，只把表頭日期換成當天。

## 檔名規則

| 檔名 | 規則 |
|---|---|
| `<model>_rank.csv` | 固定比例：每天依 5 個 seed 平均 logit 排序，前 25 檔猜漲。只看選股，不押大盤方向 |
| `<model>_sign.csv` | 不固定比例：logit > 0 猜漲。看漲檔數由模型決定，會押大盤方向 |
| `vote5_sign.csv` | tft、lstm、c1、dtml_scs、s20 五個模型的 sign 預測投票，≥ 3 票猜漲 |
| `hybrid_tftrank_scscount_sign.csv` | 看漲檔數 n 取 dtml_scs sign 規則的看漲數，取 TFT 排序前 n 檔 |

模型代號見 `../models/README.md`。

## 目錄

```
submissions/
├── README.md
├── index.csv                     每個檔的模型、規則、看漲檔數、Phase 1 分數、來源
├── phase1/                       Phase 1（2026-06-01..09-30，84 天），22 檔
├── phase2/2026-12-23/            12/23 正式產生的預測（08:05 官網資料），22 檔
└── phase2_replay/<日期>/          12/15..12/24 共 8 天的回放，每天 22 檔
                                  12/23、12/24 另有訓練到 12/22 的 dtml_scs_1222、dtml_1222、tft_1222
```

## 各資料夾的模型版本

| 資料夾 | 模型 |
|---|---|
| `phase1/` | 逐月 walk-forward：每月用該月之前的資料重新訓練 |
| `phase2/2026-12-23/` | dtml_scs、dtml 用訓練到 12/22 的 final 模型，其他用訓練到 12/14 的 final 模型；vote5 與 hybrid 用這些檔案組合 |
| `phase2_replay/` | 全部用訓練到 12/14 的 final 模型（`*_1222` 除外），用與正式上線相同的 `common.daily --replay` 重播。這些檔案當時沒有上傳，只用來看模型表現 |

## 12/23 建議的有效版本

`phase2/2026-12-23/dtml_scs_rank.csv`：長期平均最高、單日波動最小。12/23 實際得分 +0.00356；當天大盤開低走低，押漲的 sign 版本都是負分。

各檔分數見 `../analysis/README.md`。
