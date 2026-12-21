# 投票集成（研究紀錄）

當天執行的原始腳本，2026-12-05 從 `/tmp` 救回，只加了說明標頭。日期與輸入路徑都寫死，用來重現 `results/jianxuan_shadow/{top3_vote,diverse_vote}/` 的結果，不是每日流程。規格與結論見 [`../../docs/methods.md`](../../docs/methods.md) §3。

| 檔案 | 用途 |
|---|---|
| `PREREG_top3_vote.md`、`PREREG_diverse_vote.md` | 執行前寫下的規則（從 results 複製，原檔不動） |
| `top3_sbl.py`、`top3_recent.py` | top3_vote：12/01–02 借券補抓；11/16–12/03 逐日分數 |
| `diverse_cv.py` | diverse_vote：只用 2023–24 挑第三票，再算 2023–25 CV 與配對 CI |
| `diverse_fetch.py`、`diverse_recent.py` | diverse_vote：12/04 價格（只用於計分）與借券；11/16–12/04 逐日分數 |

top3_vote 的 CV 腳本沒有找到（當時可能直接在命令列執行），結果檔仍在 `results/jianxuan_shadow/top3_vote/cv.csv`。
