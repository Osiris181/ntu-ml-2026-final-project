import hashlib
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from members.jianxuan.stage11.common import ROOT, OUT, OPEN, CLOSE, KEYS, BASE, inputs, matrices, windows
from members.jianxuan.stage11.factors import EXTRA,enrich
from members.jianxuan.stage11.ema.features import NAMES,stocks
from members.jianxuan.stage11.report import report
from members.jianxuan.final.model import training_target,RF_PARAMS
from members.jianxuan.stage9.common9 import LGBM_B
from shared.splits import E1_SEEDS
from shared.evaluation import evaluate_predictions

DEST=ROOT/"results/jianxuan_stage11_zero_a"
GAPS=("rank_gap_reversal_1d","rank_gap_reversal_5d")
FAMILIES=["rf","huber","cat"]
def gaps(m):
    m=m.sort_values(["stock_id","date"])
    prior=m.groupby("stock_id")[CLOSE].shift()
    v=m[CLOSE]/m[OPEN]-m[OPEN]/prior
    g=v.groupby(m.stock_id)
    out=m[KEYS].copy()
    for col,raw in zip(GAPS,(v,g.transform(lambda x:x.rolling(5).mean()))):
        out[col]=raw.groupby(m.stock_id).shift().groupby(m.date).rank(pct=True)
    return out

def fused(frame):
    groups=frame.groupby("date")[FAMILIES]
    scale=groups.transform("std",ddof=0).replace(0,np.nan)
    return ((frame[FAMILIES]-groups.transform("mean"))/scale).fillna(0).mean(axis=1)

def decide(frame,score,threshold):
    order=score.groupby(frame.date).rank(method="first",ascending=False)
    return score.gt(threshold)|order.le(3)

def calibrate(train,ids,label):
    dates=pd.Index(sorted(train.date.unique()))
    fit=train[train.date<dates[-65]]
    valid=train[train.date.isin(dates[-60:])&train.stock_id.isin(ids)].sort_values(["date","stock_id"])
    x,xt=matrices(fit,valid)
    y,_=training_target(fit,BASE)
    rf=RandomForestRegressor(**(RF_PARAMS|{"n_jobs":7}),random_state=42)
    hub=LGBMRegressor(**LGBM_B,n_jobs=7,verbosity=-1,objective="huber",random_state=42)
    cat=CatBoostRegressor(iterations=300,depth=5,learning_rate=.035,thread_count=7,random_seed=42,verbose=False,allow_writing_files=False)
    f=valid[KEYS].assign(rf=rf.fit(x,y).predict(xt),huber=hub.fit(x,1000*y).predict(xt),cat=cat.fit(x,y).predict(xt))
    z=fused(f)
    r=valid[CLOSE]/valid[OPEN]-1
    records=[dict(fold=label,tau=t,score=((2*decide(f,z,t).astype(int)-1)*r).mean(),train_end=fit.date.max(),inner_start=valid.date.min(),inner_end=valid.date.max()) for t in (0,.25,.5,.75)]
    return max(records,key=lambda row:row["score"])["tau"],records

def main():
    DEST.mkdir(exist_ok=True)
    manifest=json.loads((OUT/"input_hashes.json").read_text())
    for name,expected in manifest.items():
        if name.startswith(("data/","data_new/","data_finmind/","results/")) and hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Saved scores use different inputs: {name}")
    m,f,ids=inputs()
    full=enrich(f,m,ROOT/"data_finmind").merge(stocks(m)[KEYS+list(NAMES)],on=KEYS,validate="one_to_one").merge(gaps(m),on=KEYS,validate="one_to_one").merge(m[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    records=[]; daily=[]; tau=None
    ix=pd.read_csv(ROOT/"results/jianxuan_stage11_ema/index_features.csv",parse_dates=["date"]).set_index("date").taiex_below_ema21
    for label,end,dates in windows(full.date.unique()):
        period=label if label in ("2023","2024","2025","phase1") else "recent"
        train=full[full.date<=end]
        test=full[full.date.isin(dates)&full.stock_id.isin(ids)]
        if label in ("2023","2024","2025"):
            tau,inner=calibrate(train,ids,label)
            records.extend(inner)
            pd.DataFrame(records).to_csv(DEST/"inner.csv",index=False)
        path=OUT/"parts"/label
        means=[]
        x,xt=matrices(train,test,EXTRA+NAMES+GAPS)
        y,_=training_target(train,BASE)
        gap_scores=[]
        for seed in E1_SEEDS:
            a=pd.read_pickle(path/f"controls_{seed}.pkl")[KEYS+["rf"]]
            b=pd.read_pickle(path/f"track_{seed}.pkl")[KEYS+["cat","huber"]]
            means.append(a.merge(b,on=KEYS,validate="one_to_one"))
            model=LGBMRegressor(**LGBM_B,n_jobs=7,verbosity=-1,random_state=seed)
            gap_scores.append(model.fit(x,y).predict(xt))
        f=test[KEYS].merge(pd.concat(means).groupby(KEYS,as_index=False)[FAMILIES].mean(),on=KEYS,validate="one_to_one")
        assert f[KEYS].reset_index(drop=True).equals(test[KEYS].reset_index(drop=True))
        score=fused(f)
        p=f[KEYS].assign(z=score,tau=tau,A1_z0=decide(f,score,0),A1_zero=decide(f,score,tau),gap_score=np.mean(gap_scores,axis=0))
        p["A2_gap"]=decide(p,p.gap_score,0)
        models=["A1_z0","A1_zero","A2_gap"]
        assert p.groupby("date")[models].sum().min().min()>=3
        p.to_csv(DEST/f"{label}_candidates.csv",index=False)
        old=pd.read_csv(path/"predictions.csv",parse_dates=["date"],dtype={"stock_id":str})
        ema=pd.read_csv(ROOT/f"results/jianxuan_stage11_ema/{label}/predictions.csv",parse_dates=["date"],dtype={"stock_id":str})
        models+=["rf","lgbm_b","A1","A1_adaptive","A2","A2_ema"]
        p=p.merge(old[KEYS+["rf","lgbm_b","A1","A1_adaptive","A2"]],on=KEYS,validate="one_to_one").merge(ema[KEYS+["A2_ema"]],on=KEYS,validate="one_to_one")
        assert len(p)==len(test)
        for day,g in p.groupby("date"):
            truth=test[test.date.eq(day)]
            for arm in models+["all_zero"]:
                flags=np.zeros(len(g),dtype=int) if arm=="all_zero" else g[arm].astype(int)
                metrics=evaluate_predictions(truth,g[KEYS].assign(predicted_y=flags))
                daily.append(dict(period=period,date=day,model=arm,bear=ix.loc[day],n_up=int(flags.sum()),**metrics))
        print(label,tau,flush=True)
    d=pd.DataFrame(daily)
    d.to_csv(DEST/"daily.csv",index=False)
    result=report(DEST)
    bear=d[d.period.isin(["2023","2024","2025"])&d.bear.eq(1)].copy()
    bear["weighted"]=bear.official_score*bear.n_eval
    sums=bear.groupby(["period","model"])[["weighted","n_eval"]].sum()
    result["bear_cv"]=(sums.weighted/sums.n_eval).groupby("model").mean()
    result.to_csv(DEST/"summary.csv")
    for period in ("recent","phase1"):
        table=d[d.period.eq(period)].pivot(index="date",columns="model",values="official_score")
        table.loc["total"]=table.sum()
        table.to_csv(DEST/f"{period}_by_day.csv")
if __name__=="__main__":main()
