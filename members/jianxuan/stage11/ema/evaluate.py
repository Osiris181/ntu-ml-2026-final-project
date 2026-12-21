"""Replay frozen A2 / B2 controls against the EMA additions on identical keys."""
import numpy as np
import pandas as pd
from members.jianxuan.stage11.common import ROOT,OUT,KEYS,OPEN,CLOSE,inputs,windows
from members.jianxuan.stage11.factors import enrich
from members.jianxuan.stage11.ema.stock_run import DEST
from members.jianxuan.stage11.ema.features import geometry
from members.jianxuan.stage11.ema.gate import predict
from members.jianxuan.stage11.ema.report import report
from shared.splits import E1_SEEDS

def main():
    market,f,ids=inputs()
    panel=enrich(f,market,ROOT/"data_finmind")
    bars=pd.read_csv(ROOT/"results/jianxuan_stage11_ema_inputs/taiex.csv",parse_dates=["date"]).set_index("date").sort_index()
    assert bars.index.is_unique and (bars[["open","high","low","close"]]>0).all().all()
    fields=geometry(bars).filter(regex="^taiex_")
    days=pd.DatetimeIndex(sorted(panel.date.unique()))
    aligned=pd.merge_asof(pd.DataFrame({"date":days}),fields.rename_axis("source_date").reset_index(),left_on="date",right_on="source_date",direction="backward",allow_exact_matches=False)
    stale=aligned.source_date.lt(aligned.date.shift())|aligned.source_date.isna()
    aligned.loc[stale,fields.columns]=np.nan
    aligned.to_csv(DEST/"index_features.csv",index=False)
    full=panel.merge(aligned,on="date",validate="many_to_one").merge(market[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one")
    daily=[]
    for label,end,dates in windows(days):
        valid=full[full.date.isin(dates)&full.stock_id.isin(ids)].sort_values(["date","stock_id"])
        counts=predict(full[full.date<=end],valid.drop(columns=[OPEN,CLOSE]))
        path=OUT/"parts"/label
        scores=pd.concat(pd.read_pickle(path/f"controls_{s}.pkl") for s in E1_SEEDS).groupby(KEYS,as_index=False).rf.mean()
        control=pd.read_csv(path/"predictions.csv",dtype={"stock_id":str},parse_dates=["date"])
        stock=pd.read_csv(DEST/label/"stock.csv",dtype={"stock_id":str},parse_dates=["date"])
        pred=valid[KEYS+[OPEN,CLOSE,"taiex_below_ema21","taiex_ema21_rejection"]].assign(k=counts).merge(scores,on=KEYS,validate="one_to_one").merge(control[KEYS+["A2","B2"]],on=KEYS,validate="one_to_one").merge(stock[KEYS+["A2_ema"]],on=KEYS,validate="one_to_one")
        assert len(pred)==len(control)==len(valid)
        rank=pred.groupby("date").rf.rank(method="first",ascending=False)
        pred["B2_ema"]=(rank<=pred.k).where(pred.taiex_ema21_rejection.notna(),pred.B2)
        pred["rf"]=pred.rf>0
        pred.to_csv(DEST/label/"predictions.csv",index=False)
        r=pred[CLOSE]/pred[OPEN]-1
        for model in ("rf","A2","B2","A2_ema","B2_ema"):
            contrib=(2*pred[model].astype(int)-1)*r
            g=pred.assign(c=contrib).groupby("date")
            rows=g.agg(official_score=("c","mean"),n_eval=("c","size"),bear=("taiex_below_ema21","first"),rejection=("taiex_ema21_rejection","first")).reset_index()
            daily.append(rows.assign(period=label if label in ("2023","2024","2025","phase1") else "recent",model=model))
    table=pd.concat(daily)
    old=pd.read_csv(OUT/"daily.csv",parse_dates=["date"],dtype={"period":str})
    check=table[table.model.isin(["rf","A2","B2"])].merge(old,on=["period","date","model"],validate="one_to_one")
    assert len(check)==3*(724+84+10)
    np.testing.assert_allclose(check.official_score_x,check.official_score_y,atol=1e-14,rtol=0)
    table.to_csv(DEST/"daily.csv",index=False)
    report(DEST)
if __name__=="__main__":main()
