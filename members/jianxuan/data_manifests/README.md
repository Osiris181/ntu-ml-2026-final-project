# 外部資料 manifest

原始外部資料不推上 GitHub，只推這裡的 manifest（來源、日期範圍、列數、SHA-256、取得時間）。例外是 `taiex.csv`：TWSE 公開資料、80 KB，直接附上，方便重現 gate_shrink 的空頭警示。

| 檔案 | 資料 | 本機位置（gitignored） | 重新取得 |
|---|---|---|---|
| `taiex.csv`、`taiex_manifest.csv` | TWSE 發行量加權股價指數日 OHLC，2019-12-02 至 2026-12-01（MI_5MINS_HIST） | `results/jianxuan_shadow/taiex.csv` | `.venv/bin/python -m members.jianxuan.shadow.taiex fetch` |
| `finmind_manifest.csv` | FinMind v4 免費 API：融資融券、當沖、借券等（不需 token） | `data_finmind/`（194 MB） | `.venv/bin/python -m members.jianxuan.shadow.finmind_cache refresh --start … --end …`；首次完整下載見 `stage8/fetch_finmind.py` |
| `stage12_data_ext_manifest.csv` | yfinance 1.8.0：TSM、NVDA、AMD、AAPL、^IXIC、^GSPC、^VIX，截至 2025-12-31 | `results/jianxuan_shadow/stage12/data_ext/` | `.venv/bin/python -m members.jianxuan.shadow.stage12.stage12_pipeline fetch-ext`（需 `--extra jianxuan`；只補缺的代號，舊檔先備份） |
| `stage12_coverage_12b_v1_v2.csv` | 12B 改用 yfinance 前後的缺值日數 | — | 由上列快取計算 |

重新取得的資料可能因來源修訂而不同；請以 SHA-256 比對。
