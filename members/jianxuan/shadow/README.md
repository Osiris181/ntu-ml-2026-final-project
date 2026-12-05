# 影子帳本、多空門控與資料稽核（2026-12-01 起）

這裡的程式不寫入 `submissions/`、不讀 holdout，也不修改 Stage 11 凍結的輸入。正式上傳仍由 `stage8/daily_retail.py` 產生，本目錄只做紀錄與診斷。[事前登記](PREREG.md)

## 每日流程（收盤後、隔日 09:00 前）

```sh
# 1. FinMind 增量更新並記錄 manifest（UTC 時間、列數、最後日期、SHA-256）
.venv/bin/python -m members.jianxuan.shadow.finmind_cache refresh --start <t-3> --end <t-1> --only margin daytrade sbl
# 2. 加權指數延長到 t-1（每次下載保存原始 JSON 與 SHA-256）
.venv/bin/python -m members.jianxuan.shadow.taiex fetch
# 3. 照常跑 daily_retail（輸出 submissions/jianxuan_rf_daily_retail_<t>.scores.csv）
# 4. 重建影子帳本：rf、rf_0005、gate_shrink、gate_dual 四種決策與已結算分數
.venv/bin/python -m members.jianxuan.shadow.ledger
```

實際上傳的檔案請記在 `results/jianxuan_shadow/uploads.csv`，對照平台 Submission Status 後把 `confirmed` 改成 `yes`。

## 模組

| 檔案 | 用途 | 輸出 |
|---|---|---|
| `taiex.py` | TWSE 加權指數延長到最新交易日；重現 Phase B 的空頭警示並加上事前登記的多頭警示 | `results/jianxuan_shadow/taiex*.csv`、`taiex_monthly/` |
| `cv_dual.py` | 用 Phase B 回傳的逐 seed RF 分數評估 rf_0005、gate_shrink、gate_dual，不重新擬合 | `results/jianxuan_shadow/cv_dual/` |
| `ledger.py` | 11/16 起的影子帳本與各規則的每日預測檔 | `ledger.csv`、`ledger.md`、`predictions/` |
| `finmind_cache.py` | 唯一 FinMind 快取 `data_finmind/`；合併、更新、記錄 manifest；寫入前備份 | `data_finmind/manifest.csv`、`data_finmind/backup/` |
| `audit_pit.py` | 擾動 t 日所有原始輸入，檢查 t 日特徵是否不變 | `results/jianxuan_shadow/pit_audit.csv` |
| `tradability.py` | 做多檔數、淨曝險、β 與選股分解、決策換手、流動性、漲跌停開盤 | `results/jianxuan_shadow/tradability/` |

## 2026-12-01 結果摘要

- `taiex check`：與凍結的 index features 在 1,677 日完全相同；空頭警示與 Phase B 在 818 日完全相同。
- `cv_dual`：gate_dual（多頭日放寬門檻）在原版 6/15、隔離期 8/15，判定 Drop。多頭日改成多做多，平均分反而下降。
- FinMind：margin、daytrade、sbl 合併到 11/30，重疊列 0 筆不一致；futures 與 per 仍停在 11/19。
- PIT：部署使用的特徵在 6/15 與 11/25 都沒有同日洩漏。非部署欄位 `ex_drop_pct` 會用到 t 日的除權息參考價（屬事前公告資料）；期貨特徵在 11/20 後因快取過期全為缺值。
