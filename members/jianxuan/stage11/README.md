# Stage 11 雙軌實驗

單一入口為 `python -m members.jianxuan.stage11.guard evaluate_all`。從專案根目錄執行，環境要有專案依賴、LightGBM、CatBoost 和 CPU PyTorch，以及 results/jianxuan_stage11_inputs 內 11/26 的借券補檔。輸出在 results/jianxuan_stage11。以日期與 seed 存斷點。當原始檔或模型定義變更，請保留舊結果後用空結果目錄重新跑。

[事前規格](PREREG.md)；[籌碼量價特徵](factors.py)；[跨股注意力與狀態預測](track_b.py)；[統一入口](evaluate_all.py)；[統計口徑](report.py)。日期 embargo 只移除 CV 訓練尾端五個交易日，驗證特徵依然可使用此前已完成的交易行情。Phase 1 固定以 5/31 為訓練上限，近期以每一場前一日為上限。A1 的兩個規則分別列出，增加的表格列屬事前固定的同一模型變體。B2 的市場量能和漲跌家數取自課程百檔股票，是台股市場的代理變數。

所有收益均以 course adjusted open/close 計算。訓練、補值、標準化只用當折；股票截面因子在該日可得的全體課程股票內計算，決策排名只用目標股票。發布時點及資料修訂的界限詳見 [Stage 10 審核](../docs/archive/stage10/01_audit.md)。這是按觀察日重建的模擬；供應商與課程歷史檔未保存每個交易日 09:00 的完整版本。
