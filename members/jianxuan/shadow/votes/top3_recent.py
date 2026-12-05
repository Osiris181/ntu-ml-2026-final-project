"""top3_vote recent window: cluster_lgbm + A2_gap + A2_ema majority vote, 11/16–12/03 rolling to t−1.

Rescued verbatim from /tmp/top3_recent.py (run on 2026-12-03) on 2026-12-05; only this header was added.
Run from the repository root: .venv/bin/python -m members.jianxuan.shadow.votes.top3_recent
Date-specific research record: the dates and input paths are the ones used for the archived results in
results/jianxuan_shadow/top3_vote/. Writes only under results/ (gitignored).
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
R=Path('results'); out=R/'jianxuan_shadow/top3_vote/recent'; fin=out/'inputs'
def rd(p):return pd.read_csv(p,dtype={'stock_id':str},parse_dates=['date'])
market,glob,targets=load_inputs(Path('data'),Path('data_new'))
ids=set(market.stock_id); assert len(ids)==100
days=sorted(market.date.unique()); use=[pd.Timestamp(t) for t in days if t>=pd.Timestamp('2026-11-16')];assert len(use)==14 and use[-1]==pd.Timestamp('2026-12-03')
def read_key(p,day):
 z=rd(p); assert z.date.eq(day).all() and len(z)==50 and set(z.stock_id)==set(targets)
 return z.set_index('stock_id').sort_index()
def score(day,z,origin):
 assert z.index.is_unique and set(z.index)==set(targets)
 z=z.copy(); z['vote']=(z[['cluster','gap','ema']].astype(int).sum(axis=1)>=2)
 prices=market[(market.date==day)&market.stock_id.isin(targets)].set_index('stock_id').loc[z.index]
 assert (prices[[OPEN,CLOSE]]>0).all().all()
 ret=prices[CLOSE]/prices[OPEN]-1
 z['date']=day;z['train_end']=pd.Timestamp(days[days.index(day)-1]);z['r']=ret
 z.to_csv(out/f'{day:%Y-%m-%d}.csv')
 vals={k:((2*z[k].astype(int)-1)*ret).mean() for k in ['vote','rf','cluster','gap','ema']}
 return dict(date=day.date(),train_end=z.train_end.iloc[0].date(),source=origin,n_long=int(z.vote.sum()),**vals)
daily=[]
for t in use[:10]:
 label=t.strftime('%Y-%m-%d'); c=read_key(R/f'jianxuan_stage11_part4/scores_{label}.csv.gz',t)
 z=pd.DataFrame(dict(cluster=c.cluster_lgbm>0,rf=c.rf>0,gap=read_key(R/f'jianxuan_stage11_zero_a/{label}_candidates.csv',t).A2_gap,ema=read_key(R/f'jianxuan_stage11_ema/{label}/predictions.csv',t).A2_ema))
 assert z.isin([0,1]).all().all()
 daily.append(score(t,z,'archived_rolling'))
def save():
 d=pd.DataFrame(daily);d['cum_vote']=d.vote.cumsum();d['cum_rf']=d.rf.cumsum();d.to_csv(out/'daily.csv',index=False);print(d.tail(1).to_string(index=False),flush=True)
save()
sbl=rd(R/'jianxuan_stage11_1201/inputs/sbl.csv'); new=pd.DataFrame([row for sid in ids for row in json.loads((fin/f'raw/{sid}.json').read_text())]);new.date=pd.to_datetime(new.date)
assert set(new.stock_id)==ids and new.groupby('date').size().tolist()==[100,100] and new.date.min()>sbl.date.max()
sbl=pd.concat([sbl,new],ignore_index=True);assert not sbl.duplicated(KEYS).any()
sbl.to_csv(fin/'sbl.csv',index=False)
for name in ('margin','daytrade'):
 p=fin/f'{name}.csv'
 if not p.exists():p.symlink_to((R/f'jianxuan_stage11_1203/inputs/{name}.csv').resolve())
m=market[market.date<=use[-1]].copy()
f=build_features(m,glob[glob.date<=use[-1]],set(),fin)
f=enrich(f,m,fin).merge(stocks(m)[KEYS+list(NAMES)],on=KEYS,validate='one_to_one').merge(gaps(m),on=KEYS,validate='one_to_one').merge(m[KEYS+[OPEN,CLOSE]],on=KEYS,validate='one_to_one').sort_values(['date','stock_id'])
cp=ClusterPanel(m)
rfpaths=['1130/inputs/retail_natural.scores.csv','1201/RF_0005.scores.csv','1202/scores.csv','1203/scores.csv']
for t,rfpath in zip(use[10:],rfpaths):
 end=pd.Timestamp(days[days.index(t)-1]);assert end<t
 cf=cp.features(end,pd.DatetimeIndex([t])); data=f.merge(cf,on=KEYS,validate='one_to_one')
 tr=data[data.date<=end];v=data[(data.date==t)&data.stock_id.isin(targets)].sort_values('stock_id')
 assert tr.date.max()==end and set(v.stock_id)==set(targets) and v[list(EXTRA+GAPS+NAMES+COLS)].notna().any().all()
 y,_=training_target(tr,BASE); ret=tr[CLOSE]/tr[OPEN]-1; yc=(ret-ret.groupby(tr.date).transform('mean')).clip(-.04,.04)
 rf=read_key(R/f'jianxuan_stage11_{rfpath}',t);z=pd.DataFrame({'rf':rf.get('mean_alpha',rf.get('score'))>0})
 for k,cols in [('cluster',COLS),('ema',EXTRA+NAMES),('gap',EXTRA+NAMES+GAPS)]:
  x,xt=matrices(tr,v,cols)
  a=np.mean([LGBMRegressor(**LGBM_B,n_jobs=3,verbosity=-1,random_state=s).fit(x,yc if k=='cluster' else y).predict(xt) for s in E1_SEEDS],axis=0)
  assert np.isfinite(a).all();s=pd.Series(a,index=v.stock_id);z[k]=s.gt(0)|(s.rank(method='first',ascending=False).le(3) if k=='gap' else False)
  print(t.date(),k,flush=True)
 daily.append(score(t,z,'retrospective_rolling'));save()
