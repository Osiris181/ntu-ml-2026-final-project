"""diverse_vote recent window: cluster_lgbm + RF + A2_gap vote, 11/16–12/04, with 12/04 refit to 12/03.

Rescued verbatim from /tmp/diverse_recent.py (run on 2026-12-05) on 2026-12-05; only this header was added.
Run from the repository root: .venv/bin/python -m members.jianxuan.shadow.votes.diverse_recent
Date-specific research record: the dates and input paths are the ones used for the archived results in
results/jianxuan_shadow/diverse_vote/. Writes only under results/ (gitignored).
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
import pandas as pd,numpy as np
from pathlib import Path
from lightgbm import LGBMRegressor
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage11.common import matrices,BASE,KEYS,OPEN,CLOSE
from members.jianxuan.stage9.common9 import build_features,LGBM_B
from members.jianxuan.stage11.ema.features import stocks,NAMES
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


from members.jianxuan.stage11.factors import enrich,EXTRA
from members.jianxuan.stage11.part4.clusters import ClusterPanel,COLS
from members.jianxuan.final.model import training_target
from shared.splits import E1_SEEDS

from members.jianxuan.final.features import add_all_stock_keys
R=Path("results");D=R/"jianxuan_shadow/diverse_vote";fin=D/"inputs";fin.mkdir(exist_ok=True)
cache=R/"jianxuan_shadow/top3_vote/recent"
assert (D/"winner.txt").read_text().strip()=="A2_gap"
day=pd.Timestamp("2026-12-04");end=pd.Timestamp("2026-12-03")
m,glob,targets=load_inputs(Path("data"),Path("data_new"));m=m[m.date<=end]; assert m.date.max()==end
ids=set(m.stock_id)
raw=pd.DataFrame([json.loads((D/f"raw/sbl_{sid}.json").read_text()) for sid in ids])
assert len(raw)==100 and raw.date.eq(str(end.date())).all() and set(raw.stock_id)==ids
sbl=pd.read_csv(cache/"inputs/sbl.csv",dtype={"stock_id":str});assert sbl.date.max()=="2026-12-02"
pd.concat([sbl,raw]).to_csv(fin/"sbl.csv",index=False)
for nm in ["margin","daytrade"]:
 link=fin/f"{nm}.csv"
 if not link.exists():link.symlink_to((R/f"jianxuan_stage11_1204/inputs/{nm}.csv").resolve())
m=add_all_stock_keys(m,[str(day.date())],list(sorted(ids)))
f=build_features(m,glob[glob.date<=end],set(),fin)
f=enrich(f,m,fin).merge(stocks(m)[KEYS+list(NAMES)],on=KEYS,validate="one_to_one").merge(gaps(m),on=KEYS,validate="one_to_one").merge(m[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one")
data=f.merge(ClusterPanel(m).features(end,pd.DatetimeIndex([day])),on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
tr=data[data.date<=end];v=data[(data.date==day)&data.stock_id.isin(targets)]
assert tr.date.max()==end and len(v)==50 and v[[OPEN,CLOSE]].isna().all().all() and v[list(EXTRA+NAMES+GAPS+COLS)].notna().any().all()
y,_=training_target(tr,BASE);r=tr[CLOSE]/tr[OPEN]-1;yc=(r-r.groupby(tr.date).transform("mean")).clip(-.04,.04)
z=pd.read_csv(R/"jianxuan_stage11_1204/scores.csv",dtype={"stock_id":str}).set_index("stock_id")
assert set(z.index)==set(targets) and z.date.eq(str(day.date())).all()
z=z[["predicted_y"]].rename(columns={"predicted_y":"rf"})
for k,cols in [("cluster",COLS),("gap",EXTRA+NAMES+GAPS),("ema",EXTRA+NAMES)]:
 x,xt=matrices(tr,v,cols);a=np.mean([LGBMRegressor(**LGBM_B,n_jobs=3,verbosity=-1,random_state=s).fit(x,yc if k=="cluster" else y).predict(xt) for s in E1_SEEDS],axis=0)
 assert np.isfinite(a).all()
 a=pd.Series(a,index=v.stock_id);z[k]=a.gt(0)|(a.rank(method="first",ascending=False).le(3) if k=="gap" else False)
 print("fit",k,flush=True)
z["date"]=day;z["train_end"]=end;z.to_csv(D/"pred_1204.csv")
p=pd.DataFrame([json.loads((D/f"raw/price_{sid}.json").read_text()) for sid in targets]).set_index("stock_id")
assert p.index.is_unique and p.date.eq(str(day.date())).all() and (p[["open","close"]]>0).all().all()
z["r"]=p.close/p.open-1
z["vote"]=z[["cluster","gap","ema"]].sum(axis=1)>=2
daily=[]; stock=[]
for g in [*(pd.read_csv(path,dtype={"stock_id":str}).set_index("stock_id") for path in sorted(cache.glob("2026-*.csv"))),z]:
 assert len(g)==50 and set(g.index)==set(targets)
 t=pd.Timestamp(g.date.iloc[0]);g=g.copy();g["new"]=g[["cluster","rf","gap"]].sum(axis=1)>=2
 assert g[["rf","cluster","gap","ema","vote","new"]].isin([0,1]).all().all() and pd.Timestamp(g.train_end.iloc[0])<t
 q=(g[["new","vote","rf","cluster","gap"]].astype(int)*2-1).mul(g.r,axis=0)
 daily.append(dict(date=t.date(),train_end=pd.Timestamp(g.train_end.iloc[0]).date(),n_long=int(g.new.sum()),price_source="FinMind" if t==day else "course",**q.mean().to_dict()))
 g["date"]=t;stock.append(g.reset_index())
d=pd.DataFrame(daily);assert len(d)==15 and d.date.is_unique
pd.concat(stock).to_csv(D/"recent_stocks.csv",index=False);d.to_csv(D/"recent_daily.csv",index=False)
print(d.to_string(index=False),d.select_dtypes("number").sum())
