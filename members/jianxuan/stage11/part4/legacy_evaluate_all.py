"""Run with python -m members.jianxuan.stage11.guard evaluate_all in the experiment environment."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from members.jianxuan.stage11.common import ROOT,OUT,KEYS,OPEN,CLOSE,BASE,inputs,windows,matrices,save
from members.jianxuan.stage11 import baseline
from members.jianxuan.stage11.factors import enrich, EXTRA
from members.jianxuan.stage11.track_b import predict_attention,predict_gate
from members.jianxuan.stage11.report import report
from members.jianxuan.stage9.common9 import LGBM_B
from members.jianxuan.final.model import training_target
from shared.splits import E1_SEEDS
from shared.evaluation import evaluate_predictions


def candidates(train,valid,dest):
    alpha,_=training_target(train,BASE)
    x,xt=matrices(train,valid)
    xa,xat=matrices(train,valid,EXTRA)
    result=[]
    for seed in E1_SEEDS:
        path=dest/f"track_{seed}.pkl"
        if not path.exists():
            common=dict(**LGBM_B,random_state=seed,n_jobs=7,verbosity=-1)
            huber=LGBMRegressor(**common,objective="huber").fit(x,alpha*1000)
            cat=CatBoostRegressor(iterations=300,depth=5,learning_rate=.035,thread_count=7,
                                  random_seed=seed,verbose=False,allow_writing_files=False).fit(x,alpha)
            interaction=LGBMRegressor(**common).fit(xa,alpha)
            part=valid[KEYS].assign(huber=huber.predict(xt),cat=cat.predict(xt),
                                    A2=interaction.predict(xat),B1=predict_attention(train,valid,x,xt,seed))
            save(part,path)
        control=pd.read_pickle(dest/f"controls_{seed}.pkl")
        part=control.merge(pd.read_pickle(path),on=KEYS,validate="one_to_one")
        if len(part)!=len(valid): raise ValueError("Incomplete seed scores")
        result.append(part)
        print(dest.name, "candidate seed",seed,flush=True)
    frame=pd.concat(result).groupby(KEYS,as_index=False).mean()
    if not np.isfinite(frame.drop(columns=KEYS)).all().all(): raise ValueError("Nonfinite model scores")
    return frame.merge(valid[KEYS].assign(bull=predict_gate(train,valid)),on=KEYS,validate="one_to_one")


def decisions(frame):
    g=frame.groupby("date")
    n=g.rf.transform("size")
    ranks=g[["rf","huber","cat"]].rank()
    fused=(ranks.sub((n+1)/2,axis=0).div(n,axis=0)).mean(axis=1)
    order=fused.groupby(frame.date).rank(method="first",ascending=False)
    adaptive=frame.rf.gt(0).groupby(frame.date).transform("sum")
    k=np.select([frame.bull<.45,frame.bull>.55],[15,32],default=25)
    return frame[KEYS].assign(rf=frame.rf>0,lgbm_b=frame.lgbm_b>0,A1=fused>0,
        A1_adaptive=order<=adaptive,A2=frame.A2>0,B1=frame.B1>0,
        B2=g.rf.rank(method="first",ascending=False)<=k)


def main():
    from members.jianxuan.stage11.provenance import verify
    OUT.mkdir(exist_ok=True)
    verify()
    market,features,targets=inputs()
    schedules=list(windows(market.date.unique()))
    if any(not (OUT/"parts"/label/f"controls_{seed}.pkl").exists()
           for label,_,_ in schedules for seed in E1_SEEDS):
        baseline.main()
    features=enrich(features,market,ROOT/"data_finmind")
    full=features.merge(market[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    daily=[]
    for label,end,dates in schedules:
        dest=OUT/"parts"/label
        train=full[full.date<=end]
        valid=full[full.date.isin(dates)].drop(columns=[OPEN,CLOSE])
        frame=candidates(train,valid,dest)
        pred=decisions(frame[frame.stock_id.isin(targets)].sort_values(["date","stock_id"]))
        pred.to_csv(dest/"predictions.csv",index=False)
        for day,group in pred.groupby("date"):
            truth=market[market.date.eq(day)&market.stock_id.isin(targets)]
            for model in pred.columns.difference(KEYS):
                metrics=evaluate_predictions(truth,group[KEYS].assign(predicted_y=group[model].astype(int)))
                daily.append(dict(period=label if label in ("2023","2024","2025","phase1") else "recent",
                                  date=day,model=model,**metrics))
        pd.DataFrame(daily).to_csv(OUT/"daily.csv",index=False)
    print(report(OUT).to_string())
if __name__=="__main__": main()
