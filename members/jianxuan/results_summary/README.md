# 結果摘要（可推上 GitHub 的輕量版本）

`results/` 整個被 `.gitignore` 擋住（約 1.1 GB，含各折預測 `.pkl`、`scores_*.csv.gz` 與快取）。這裡是 2026-12-05 從中複製的摘要檔，共約 250 KB，內容沒有修改。檔案內的相對連結指向原本的 `results/` 樹，在 GitHub 上會失效；要看完整資料，請在本機重跑對應程式。

| 子資料夾 | 來源 | 內容 |
|---|---|---|
| `ranking_1205/` | `shadow/ranking_1205.py` 產生 | 11/16–12/04 逐日分數與總分；2023–25 CV 依空頭警示、大盤漲跌拆開的對 RF 差 |
| `stage11_phaseA/` | `results/jianxuan_shadow/phaseA_comparison.md`、`results/jianxuan_stage11_v1/` | Stage 11 合併驗收、全方法同口徑比較、DSR |
| `stage11_part4/` | `results/jianxuan_stage11_part4/` | Part 4（A1、A2、B1、B2、cluster_lgbm 等） |
| `cv_dual/` | `results/jianxuan_shadow/cv_dual/` | rf、rf_0005、gate_shrink、gate_dual 的 CV、seed×年、切片 |
| `ledger/` | `results/jianxuan_shadow/ledger.*` | 影子帳本（11/16–12/01） |
| `round1/` | `results/jianxuan_shadow/round1_ab_report.md`、`research_abcd/` | Round 1 方法 A、B 的報告與判定 |
| `stage12/` | `results/jianxuan_shadow/stage12/` | 12B／12C／12D 快篩、判定、配對 CI、Stage 3 稽核 |
| `diverse_vote/`、`top3_vote/` | `results/jianxuan_shadow/*_vote/` | 投票法的 CV、第三票挑選表、近期逐日分數 |
