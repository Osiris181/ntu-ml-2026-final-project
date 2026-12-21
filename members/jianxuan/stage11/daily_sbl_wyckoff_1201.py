"""Prepare isolated FinMind inputs, then run the Dec 1 five-seed Stage 9 RF."""
import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from shared.data_loader import KEYS, load_metadata
from shared.splits import E1_SEEDS
from members.jianxuan.stage11.common import ROOT, BASE, OPEN, CLOSE, matrices
from members.jianxuan.stage8.fetch_finmind import DATASETS, URL
from members.jianxuan.stage9.common9 import build_features, SPECS
from members.jianxuan.final.model import training_target, RF_PARAMS
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.daily.daily_retrain import check_inputs
from members.jianxuan.final.features import add_all_stock_keys
from members.jianxuan.final.cv import join_features

DAY="2026-12-01"
END="2026-11-30"
DEST=ROOT/"results/jianxuan_stage11_1201"
FIN=DEST/"inputs"
FILE=DEST/"Phase2_2026-12-01_RF_SBL_Wyckoff.csv"

def prepare():
    target, ids=load_metadata(ROOT/"data")
    raw=FIN/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    for name in ("margin","daytrade","sbl"):
        olddir=ROOT/"data_finmind" if name=="sbl" else ROOT/"results/jianxuan_stage11_1130/inputs"
        old=pd.read_csv(olddir/f"{name}.csv",dtype={"stock_id":str})
        old=old[old.date<=END]
        start=(pd.Timestamp(old.date.max())+pd.Timedelta(days=1)).date().isoformat()
        records=[]
        for sid in ids:
            file=raw/f"{name}_{sid}_{start}.json"
            if start>END:break
            if not file.exists():
                args=dict(dataset=DATASETS[name],data_id=sid,start_date=start,end_date=END)
                for attempt in range(3):
                    try:
                        with urlopen(URL+"?"+urlencode(args),timeout=20) as res: body=json.load(res)
                        if body["status"]!=200:raise RuntimeError(str(body.get("msg")))
                        break
                    except Exception:
                        if attempt==2:raise
                        time.sleep(2**attempt)
                file.write_text(json.dumps(body["data"]))
            records.extend(json.loads(file.read_text()))
        new=pd.DataFrame(records)
        if not new.empty:
            if not new.date.between(start,END).all():raise ValueError("Unexpected source dates")
            old=pd.concat([old,new[old.columns]],ignore_index=True)
        if old.duplicated(KEYS).any():raise ValueError(name+" duplicate stock/day")
        latest=old[old.date.eq(END)]
        missing=sorted(set(target)-set(latest.stock_id))
        print(name,len(latest), "targets missing:",missing,flush=True)
        if latest.empty or (name in ("sbl","margin") and missing):raise ValueError("Incomplete "+name)
        old.to_csv(FIN/f"{name}.csv",index=False)
    # Stage 8 loads these two tables even though this configuration uses no valuation or dividend fields.
    for name in ("per","dividend"):
        pd.read_csv(ROOT/"data_finmind"/f"{name}.csv",nrows=0).to_csv(FIN/f"{name}.csv",index=False)

def fit(jobs, retail_threshold=False):
    output = DEST/"Phase2_2026-12-01_RF_0005.csv" if retail_threshold else FILE
    score_path = DEST/"RF_0005.scores.csv" if retail_threshold else DEST/"scores.csv"
    threshold = 0.0005 if retail_threshold else 0.0
    market,glob,ids=load_inputs(ROOT/"data",ROOT/"data_new")
    market=market[market.date.le(END)]
    glob=glob[glob.date.le(END)]
    last=check_inputs(market,glob,ids,pd.Timestamp(DAY),False)
    assert last==pd.Timestamp(END)
    _,universe=load_metadata(ROOT/"data")
    assert set(market.loc[market.date.eq(last),"stock_id"])==set(universe)
    extended=add_all_stock_keys(market,[DAY],universe)
    spec=SPECS["base" if retail_threshold else "sbl_wyckoff"]
    features=build_features(extended,glob,set(spec.groups),FIN)
    train=join_features(market,features,KEYS+[OPEN,CLOSE])
    rows=features[features.date.eq(DAY)&features.stock_id.isin(ids)].sort_values("stock_id")
    assert rows.stock_id.tolist()==sorted(ids)
    x,xt=matrices(train,rows,spec.extra())
    y,_=training_target(train,BASE)
    scores=rows[KEYS].copy()
    for seed in E1_SEEDS:
        forest=RandomForestRegressor(**(RF_PARAMS|{"n_jobs":jobs}),random_state=seed)
        scores[str(seed)]=forest.fit(x,y).predict(xt)
        print("fit",seed,flush=True)
    scores["mean_alpha"]=scores[list(map(str,E1_SEEDS))].mean(axis=1)
    assert np.isfinite(scores[list(map(str,E1_SEEDS))]).all().all()
    scores["predicted_y"]=(scores.mean_alpha>threshold).astype(int)
    order=pd.read_csv(ROOT/"sample_submission.csv",usecols=["id"],dtype=str).id
    submit=scores.set_index("stock_id").predicted_y.loc[order].rename(DAY).rename_axis("id").reset_index()
    assert submit.id.tolist()==order.tolist() and set(order)==set(ids) and len(submit)==50 and submit[DAY].sum()>0
    scores.to_csv(score_path,index=False)
    submit.to_csv(output,index=False)
    print(output, "ones",submit[DAY].sum())

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","fit"]);p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--retail-threshold",action="store_true",help="Use the base retail RF with threshold 0.0005")
    a=p.parse_args()
    prepare() if a.action=="prepare" else fit(a.jobs, a.retail_threshold)
