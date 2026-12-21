"""Render Phase A tables from the synchronized evaluator's result files."""
from pathlib import Path

import pandas as pd

from members.jianxuan.stage11.literature.run import DEST


def table(frame, digits=6):
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)
    head = "| " + " | ".join(frame.columns) + " |"
    rows = ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False,name=None)]
    return "\n".join([head, "|"+"---|"*len(frame.columns),*rows])


def render(out=DEST):
    out = Path(out)
    summary = pd.read_csv(out/"summary.csv")
    daily = pd.read_csv(out/"daily.csv")
    sections = ["# Stage 11 方法比較", "RF 部署分數取五個種子的連續分數均值。StockMixer 取十個種子均值，門控另套用三檔下限。Keep 依逐 seed 三年平均比較。95% 區間為配對部署分數差，DSR 檢驗相對零分的 Sharpe，歷史試驗數為近似。"]
    for label,title in [("original","原始年度切分"),("purged","五交易日隔離")]:
        rows = summary.loc[summary.protocol.eq(label)]
        sections += ["## "+title,table(rows[["model","deploy_2023","deploy_2024","deploy_2025","ensemble_mean","selection_mean","wins","decision","lo95","hi95","win_rate","annualized_ir","top3_net_share","dsr"]])]
    sections += ["## Phase 1 與近期",
                 table(summary.loc[summary.protocol.isin(["phase1","recent"]),["protocol","model","days","total","ensemble_mean","win_rate","daily_sd","paired_se"]]),
                 "近期為已觀測視窗，僅診斷實戰行為。逐日重訓使用截至前一交易日的訓練資料。",
                 table(daily[daily.protocol.eq("recent")].drop(columns=["protocol","period","bear","n_eval"]))]
    slices = pd.read_csv(out/"slices.csv")
    s = slices[(slices.protocol=="purged") & (slices["slice"].isin(["above_ema","below_ema","high_atr","low_atr"]))]
    s = s.groupby(["model","slice"])[["n","pnl_sum","pred_up"]].sum().reset_index()
    s["平均得分"] = s.pnl_sum/s.n
    s["看多比例"] = s.pred_up/s.n
    sections += ["## 大盤 EMA21 與低波動做多",table(s[["model","slice","n","平均得分","看多比例"]])]
    ac = pd.read_csv(out/"residual_acf.csv")
    sections += ["## 殘差", table(ac[ac.protocol.eq("purged") & (ac.selected_purged | ac.model.eq("rf"))][["model","lag","n","corr"]])]
    sections += ["## Stage 9 歷史 Live", table(pd.read_csv(out/"live_52/summary.csv"))] if (out/"live_52/summary.csv").exists() else []
    sections += ["## 資料時間與限制",
                 "個股日盤採之前一個股票交易日，期交所說明一般時段收盤後公布行情及未沖銷量。FinMind 未提供每筆歷史發布時間，補抓紀錄保留原始回應、UTC 下載時間與 SHA256；每日回測反映按觀察日重建的可得資料。"
                 "  [期交所結算公告](https://www.taifex.com.tw/cht/5/futSetPrice) · [期貨交易作業細節](https://www.taifex.com.tw/cht/4/tradingAndMargingControl) · [本地期貨補檔日期與涵蓋](../jianxuan_stage11_literature/inputs/source_timing.json)",
                 "沿用每日軌道的法人 t−1 與近期逐日重訓。課程還原價、技術指標與籌碼檔均缺完整歷史 09:00 版本紀錄。配對區間與 DSR 的限制詳見 [統計說明](statistics_notes.md)。",
                 "隔夜、日內的持續性與兩時段反轉，是設計拉鋸因子的研究動機。[Lou、Polk 與 Skouras（2019）](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf)"]
    (out/"report.md").write_text("\n\n".join(sections)+"\n")


if __name__ == "__main__":
    render()
