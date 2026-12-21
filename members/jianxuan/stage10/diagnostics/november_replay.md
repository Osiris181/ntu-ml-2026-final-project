# 11/16–24 前五名的歷史回放

報告專用，沿用先前的 CV 名次。共同訓練資料和前處理截至 2026-11-13（11/16 前最後交易日）。四個獨立模型各用固定五個 seed，產生原五項決策。針對「統一用 11/16 之前的資料」先採最嚴格口徑：每檔整段沿用 11/16 開盤前可構建的特徵；五法的輸入都排除了星期欄位，預測在各日相同。採課程歷史還原價及現存 FinMind 檔案按觀察日期切斷。保存檔較晚取得，無法排除歷史修訂。所有預測存檔並記錄 SHA-256 後才讀評分期間的還原開收盤，核對完整 50 檔與七個交易日。各日取 50 檔的官方分數，七日加總。期間已經看過，不調參或改排名。

### 重現方式

從專案根目錄，在有專案依賴與 LightGBM 的 Python 環境執行。第一個命令限制訓練核心並監看正式流程；第二個命令讀已封存預測計分。

```sh
python -m members.jianxuan.stage10.guard_cv diagnostics.november_replay
python -m members.jianxuan.stage10.diagnostics.november_replay --score
```

現有訓練檔比 11/16 更晚取得。產生預測前，逐列篩選 data_new 及 data_finmind，將符合截止日的資料寫入隔離的暫存目錄。manifest.json 保存送入特徵流程的截斷檔雜湊及預測雜湊。第二步另行從 data_new 讀取各股調整後開收盤，使用 shared.evaluation.evaluate_predictions 逐日計分。兩種 RF 與兩種 LightGBM 各用 42、64、128、256、512，模型參數、截面 α 與額外特徵沿用 stage9/common9.py；RF 固定門檻使用原始 α 單位。

已完成。以 Python 3.13.5、LightGBM 4.7.0、scikit-learn 1.9.1、NumPy 2.5.4、pandas 3.1.1 執行。用保存的各 seed 分數重新推導全部 1,750 個方向，並從 Downloads/data 的開收盤價以另一份純 Python 算式核對 35 個官方分數，容許絕對誤差 1e-14，全部通過。[逐日與加總](../../../results/jianxuan_stage10_backtest_1116_1124/scores_by_day.csv) · [預測封存紀錄](../../../results/jianxuan_stage10_backtest_1116_1124/manifest.json)
