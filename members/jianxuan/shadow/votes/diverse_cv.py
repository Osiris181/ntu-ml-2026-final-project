"""diverse_vote CV: third-vote selection on 2023–24 purged OOF (see diverse_vote/PREREG.md), then 2023–25 scores and paired CIs.

Rescued verbatim from /tmp/diverse_cv.py (run on 2026-12-05) on 2026-12-05; only this header was added.
Run from the repository root: .venv/bin/python -m members.jianxuan.shadow.votes.diverse_cv
Date-specific research record: the dates and input paths are the ones used for the archived results in
results/jianxuan_shadow/diverse_vote/. Writes only under results/ (gitignored).
"""
import numpy as np,pandas as pd,json
from pathlib import Path
from members.jianxuan.stage11.literature.stats import paired_stats
R=Path('results');D=R/'jianxuan_shadow/diverse_vote'; key=['date','stock_id']; names=['A2_gap','A2_ema','wyckoff','structure','tug','futures']
def panel(y):
 def rd(path):
  z=pd.read_csv(path,dtype={'stock_id':str},parse_dates=['date']).set_index(key).sort_index(); assert z.index.is_unique;return z
 a=pd.read_pickle(R/f'jianxuan_stage11_v1/scores_A/purged_{y}.pkl').groupby(key).mean(numeric_only=True).sort_index()
 c=rd(R/f'jianxuan_stage11_part4/scores_{y}.csv.gz');g=rd(R/f'jianxuan_stage11_zero_a/{y}_candidates.csv');e=rd(R/f'jianxuan_stage11_ema/{y}/predictions.csv')
 assert all(a.index.equals(z.index) for z in (c,g,e))
 p=a[['rf','wyckoff','structure','tug','futures']].gt(0);p['cluster']=c.cluster_lgbm>0;p['A2_gap']=g.A2_gap;p['A2_ema']=e.A2_ema;assert p.isin([0,1]).all().all()
 p=p.astype(int);p['old']=p[['cluster','A2_gap','A2_ema']].sum(axis=1)>=2;p['r']=a.r;return p
p=pd.concat([panel(y) for y in (2023,2024)]);yr=p.index.get_level_values('date').year;split=p.cluster!=p.rf
strength=lambda c:((2*p[c]-1)*p.r).groupby(yr).mean().mean()
rows=[]
for name in names:
 d1=(p.cluster!=p[name]).mean();d2=(p.rf!=p[name]).mean(); alpha=((2*p[name]-1)*p.r)[split].groupby(level='date').mean()
 score=strength(name);rows.append(dict(name=name,cv=score,vs_cluster=d1,vs_rf=d2,min_disagree=min(d1,d2),split_days=len(alpha),split_score=alpha.mean(),passed=score>=.95*strength('rf') and min(d1,d2,split.mean())>.05 and alpha.mean()>0))
tab=pd.DataFrame(rows).sort_values(['min_disagree','split_score','name'],ascending=[False,False,True]);tab.to_csv(D/'selection.csv',index=False);print('anchors disagreement',split.mean(),'threshold',.95*strength('rf'));print(tab.to_string(index=False))
if not tab.passed.any():raise SystemExit(2)
win=tab[tab.passed].iloc[0]['name'];(D/'winner.txt').write_text(win+'\n')
p=pd.concat([p,panel(2025)]);p['new']=p[['cluster','rf',win]].sum(axis=1)>=2
cols=['new','old','rf','cluster',win];contrib=p[cols].astype(int).mul(2).sub(1).mul(p.r,axis=0)
annual=contrib.groupby(p.index.get_level_values('date').year).mean();annual.loc['mean']=annual.mean();print(annual);annual.to_csv(D/'cv.csv')
days=contrib.groupby(level='date').mean();days['n_eval']=contrib.groupby(level='date').size();days.to_csv(D/'cv_daily.csv')
for ref in ['rf','old','cluster']:
 print(ref,paired_stats([x.assign(rf=x[ref]) for _,x in days.groupby(days.index.year)],['new']).to_dict('records'))
print('agreement',p[['cluster','rf',win]].nunique(axis=1).eq(1).mean())
