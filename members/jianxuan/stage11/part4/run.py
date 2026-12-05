from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from lightgbm import LGBMRegressor
from members.jianxuan.stage11.common import ROOT,OUT,KEYS,BASE,OPEN,CLOSE,inputs,windows,matrices
from members.jianxuan.stage11.part4.clusters import ClusterPanel,COLS
from members.jianxuan.stage11.provenance import verify
from members.jianxuan.final.model import FinalPreprocessor
from members.jianxuan.stage9.common9 import LGBM_B
from shared.splits import E1_SEEDS
from shared.evaluation import evaluate_predictions
from members.jianxuan.stage11.report import YEARS

DEST=ROOT/"results/jianxuan_stage11_part4"
NEW=["huber_control","lgbm_huber_weighted","elastic_net_alpha","cluster_lgbm","rank_ensemble"]
def linear(train,valid):
    days=np.sort(train.date.unique())
    edges=np.linspace(len(days)//2,len(days),4,dtype=int)
    splits=[]
    for a,b in zip(edges,edges[1:]):
        splits.append((np.flatnonzero(train.date<days[a-5]),np.flatnonzero(train.date.isin(days[a:b]))))
    pre=FinalPreprocessor(BASE.extra,BASE.drop).fit(train.iloc[splits[0][0]])
    model=ElasticNetCV(alphas=[.0008,.0002,.00005],l1_ratio=[.2,.8],cv=splits,n_jobs=1,max_iter=3000)
    model.fit(pre.transform(train).to_numpy(),train.alpha)
    return model.predict(pre.transform(valid).to_numpy()),(model.alpha_,model.l1_ratio_)
def blend(group):
    experts=group[["rf","lgbm_huber_weighted","elastic_net_alpha","cluster_lgbm"]]
    ranks=experts.rank().mean(axis=1).rank(method="first").astype(int)-1
    magnitudes=np.sort(experts.to_numpy(),axis=0).mean(axis=1)
    return pd.Series(magnitudes[ranks],index=group.index)
def main():
    verify()
    DEST.mkdir(exist_ok=True)
    market,f,targets=inputs()
    r=market[CLOSE]/market[OPEN]-1
    panel=ClusterPanel(market)
    full=f.merge(market[KEYS+[OPEN,CLOSE]].assign(alpha=r-r.groupby(market.date).transform("mean")),on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    bear=pd.read_csv(ROOT/"results/jianxuan_stage11_ema/index_features.csv",parse_dates=["date"]).set_index("date").taiex_below_ema21
    daily=[];oof=[];tuning=[]
    for label,end,dates in windows(full.date.unique()):
        period=label if label in (*YEARS,"phase1") else "recent"
        data=full.merge(panel.features(end,dates),on=KEYS,validate="one_to_one")
        train=data[data.date<=end]; valid=data[data.date.isin(dates)&data.stock_id.isin(targets)]
        raw=train.alpha.to_numpy();y=np.clip(raw,-.04,.04)
        w=1+.5*np.minimum(np.abs(y)/np.abs(y).mean(),2);w/=w.mean()
        x,xt=matrices(train,valid)
        xc,xct=matrices(train,valid,COLS)
        pred=valid[KEYS+["alpha"]].copy()
        pred["elastic_net_alpha"],params=linear(train,valid)
        tuning.append((label,*params))
        hs=[];cs=[];cached=[]
        for seed in E1_SEEDS:
            config=dict(**LGBM_B,n_jobs=7,random_state=seed,verbosity=-1)
            h=LGBMRegressor(**config,objective="huber").fit(x,y*1000,sample_weight=w)
            hs.append(h.predict(xt)/1000)
            c=LGBMRegressor(**config).fit(xc,y)
            cs.append(c.predict(xct))
            src=OUT/"parts"/label
            cached.append(pd.read_pickle(src/f"controls_{seed}.pkl")[KEYS+["rf"]].merge(pd.read_pickle(src/f"track_{seed}.pkl")[KEYS+["huber"]],on=KEYS,validate="one_to_one"))
        pred["lgbm_huber_weighted"]=np.mean(hs,axis=0)
        pred["cluster_lgbm"]=np.mean(cs,axis=0)
        pred=pred.merge(pd.concat(cached).groupby(KEYS,as_index=False).mean(),on=KEYS,validate="one_to_one")
        assert len(pred)==len(valid)
        pred["huber_control"]=pred.pop("huber")/1000
        pred["rank_ensemble"]=pd.concat([blend(g) for _,g in pred.groupby("date")])
        pred["bear"]=pred.date.map(bear)
        pred["fold"]=label
        assert np.isfinite(pred[NEW+["alpha","rf","bear"]]).all().all()
        if label in YEARS:oof.append(pred)
        pred.to_csv(DEST/f"scores_{label}.csv.gz",index=False)
        for day,g in pred.groupby("date"):
            truth=valid[valid.date.eq(day)]
            for name in NEW:
                bits=(g[name]>0)|(g[name].rank(method="first",ascending=False)<=3)
                daily.append(dict(period=period,date=day,model=name,bear=g.bear.iloc[0],n_up=int(bits.sum()),**evaluate_predictions(truth,g[KEYS].assign(predicted_y=bits.astype(int)))))
        print(label,params,flush=True)
    old=pd.read_csv(ROOT/"results/jianxuan_stage11_zero/daily.csv",dtype={"period":str},parse_dates=["date"])
    pd.concat([old,pd.DataFrame(daily)],ignore_index=True).to_csv(DEST/"daily.csv",index=False)
    pd.concat(oof).to_csv(DEST/"oof.csv.gz",index=False)
    pd.DataFrame(tuning,columns=["period","penalty","l1_ratio"]).to_csv(DEST/"elastic_choices.csv",index=False)
    from members.jianxuan.stage11.part4.stats import finish
    finish(DEST)
if __name__=="__main__":main()
