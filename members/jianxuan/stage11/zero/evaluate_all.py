"""Complete the Stage 11 zero-shrink evaluation using the saved Track A and Stage 11 fits."""
from pathlib import Path
import numpy as np
import pandas as pd
from members.jianxuan.stage11.common import ROOT,OUT,KEYS,OPEN,CLOSE,windows
from members.jianxuan.stage11.ema.gate import probabilities
from members.jianxuan.stage11.report import YEARS,report,paired_ci
from members.jianxuan.stage7.live_period import load_inputs
from shared.splits import E1_SEEDS
from shared.evaluation import evaluate_predictions

DEST=ROOT/"results/jianxuan_stage11_zero"
A=ROOT/"results/jianxuan_stage11_zero_a"
EMA=ROOT/"results/jianxuan_stage11_ema"
FIELDS=["taiex_distance","taiex_ema21_slope","taiex_ema21_rejection"]

def run():
    from members.jianxuan.stage11.zero.compare import main as verify_a
    verify_a()
    DEST.mkdir(exist_ok=True)
    old=pd.read_csv(A/"daily.csv",dtype={"period":str},parse_dates=["date"])
    index=pd.read_csv(EMA/"index_features.csv",parse_dates=["date","source_date"]).set_index("date")
    bars=pd.read_csv(ROOT/"results/jianxuan_stage11_ema_inputs/taiex.csv",parse_dates=["date"]).set_index("date").sort_index()
    index["drift"]=index.source_date.map((bars.close/bars.open-1).rolling(5).mean())
    assert (index.source_date.dropna()<index.source_date.dropna().index).all()
    market,_,ids=load_inputs(ROOT/"data",ROOT/"data_new")
    labels=(market[CLOSE]/market[OPEN]-1).groupby(market.date).mean().gt(0)
    output=[]; daily=[]
    for label,end,dates in windows(market.date.unique()):
        period=label if label in YEARS or label=="phase1" else "recent"
        fit=index.loc[index.index.intersection(labels.index)].loc[:end]
        valid=index.loc[dates].copy()
        assert fit.index.max()<dates.min() and valid[FIELDS+["drift"]].notna().all().all()
        for name,cols in [("p3",FIELDS),("p4",FIELDS+["drift"])]:
            valid[name]=probabilities(fit[cols],labels.loc[fit.index],valid[cols])
        source=OUT/"parts"/label
        parts=[]
        for seed in E1_SEEDS:
            parts.append(pd.read_pickle(source/f"controls_{seed}.pkl")[KEYS+["rf"]].merge(
                pd.read_pickle(source/f"track_{seed}.pkl")[KEYS+["B1"]],on=KEYS,validate="one_to_one"))
        avg=pd.concat(parts).groupby(KEYS,as_index=False).mean()
        frame=avg[avg.stock_id.isin(ids)].sort_values(["date","stock_id"]).merge(valid,on="date",validate="many_to_one")
        rf_rank=frame.groupby("date").rf.rank(method="first",ascending=False)
        b1_rank=frame.groupby("date").B1.rank(method="first",ascending=False)
        frame["B1_floor"]=frame.B1.gt(0)|b1_rank.le(3)
        for col,arm in [("p3","B2_three"),("p4","B2_drift")]:
            k=np.select([frame[col]<.45,frame[col]>.55],[15,30],default=23)
            frame[arm]=rf_rank.le(k)
        frame["B2_zero"]=frame.B2_drift.where(frame.taiex_ema21_rejection.ne(1),rf_rank.le(8))
        frame=frame.merge(pd.read_csv(source/"predictions.csv",parse_dates=["date"],dtype={"stock_id":str})[KEYS+["B2"]],on=KEYS,validate="one_to_one").merge(pd.read_csv(EMA/label/"predictions.csv",parse_dates=["date"],dtype={"stock_id":str})[KEYS+["B2_ema"]],on=KEYS,validate="one_to_one")
        arms=["B1_floor","B2_three","B2_drift","B2_zero","B2","B2_ema"]
        output.append(frame[KEYS+arms+["p3","p4","drift","taiex_ema21_rejection"]])
        for day,g in frame.groupby("date"):
            actual=market[market.date.eq(day)&market.stock_id.isin(ids)]
            for arm in arms:
                flags=g[arm].astype(int)
                assert flags.sum()>=3
                metrics=evaluate_predictions(actual,g[KEYS].assign(predicted_y=flags))
                daily.append(dict(period=period,date=day,model=arm,bear=index.loc[day,"taiex_below_ema21"],n_up=flags.sum(),**metrics))
    pd.concat(output).to_csv(DEST/"track_b_predictions.csv",index=False)
    d=pd.concat([old,pd.DataFrame(daily)],ignore_index=True)
    d.to_csv(DEST/"daily.csv",index=False)
    summary=report(DEST)
    bear=d[d.period.isin(YEARS)&d.bear.eq(1)].copy()
    bear["weighted"]=bear.official_score*bear.n_eval
    sums=bear.groupby(["period","model"])[["n_eval","weighted"]].sum()
    summary["bear_cv"]=(sums.weighted/sums.n_eval).groupby("model").mean()
    summary.to_csv(DEST/"summary.csv")
    checks=[]
    for a,b in [("B2_drift","B2_three"),("B2_zero","B2_drift"),("B2_zero","B2_ema")]:
        frames={};counts={};points=[]
        for year in YEARS:
            s=d[d.period.eq(year)]
            frames[year]=s.pivot(index="date",columns="model",values="official_score")[[b,a]].rename(columns={b:"rf"})
            counts[year]=s[s.model.eq(a)].set_index("date").n_eval.reindex(frames[year].index)
            points.append(np.average(frames[year][a]-frames[year].rf,weights=counts[year]))
        lo,hi=paired_ci(frames,counts)
        checks.append((a,b,np.mean(points),lo[1],hi[1]))
    pd.DataFrame(checks,columns=["candidate","reference","diff","lo","hi"]).to_csv(DEST/"ablation_b.csv",index=False)
    for period in ["recent","phase1"]:
        table=d[d.period.eq(period)].pivot(index="date",columns="model",values="official_score")
        table.loc["total"]=table.sum()
        table.to_csv(DEST/f"{period}_by_day.csv")
if __name__=="__main__":run()
