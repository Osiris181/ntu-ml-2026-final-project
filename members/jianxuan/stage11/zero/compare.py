"""Verify unchanged references and quantify marginal effects on identical CV dates."""
from pathlib import Path
import pandas as pd
import numpy as np
from members.jianxuan.stage11.common import ROOT,OUT
from members.jianxuan.stage11.report import paired_ci,YEARS

def main():
    dest=ROOT/"results/jianxuan_stage11_zero_a"
    d=pd.read_csv(dest/"daily.csv",dtype={"period":str})
    for parent,models in [(OUT,["rf","lgbm_b","A1","A1_adaptive","A2"]),(ROOT/"results/jianxuan_stage11_ema",["A2_ema"])]:
        left=d[d.model.isin(models)]
        ref=pd.read_csv(parent/"daily.csv",dtype={"period":str})
        matched=left.merge(ref,on=["date","model","period"],validate="one_to_one")
        assert len(matched)==len(left)==818*len(models)
        np.testing.assert_allclose(matched.official_score_x,matched.official_score_y,rtol=0,atol=1e-14)
    records=[]
    for arm,ref in [("A1_zero","A1_z0"),("A1_zero","A1"),("A2_gap","A2_ema")]:
        frames={}; counts={}; point=[]
        for year in YEARS:
            rows=d[d.period.eq(year)]
            frames[year]=rows.pivot(index="date",columns="model",values="official_score")[[ref,arm]].rename(columns={ref:"rf"})
            n=rows[rows.model.eq(ref)].set_index("date").n_eval.reindex(frames[year].index)
            counts[year]=n
            point.append(np.average(frames[year][arm]-frames[year].rf,weights=n))
        lo,hi=paired_ci(frames,counts)
        records.append(dict(candidate=arm,reference=ref,delta=np.mean(point),ci_low=lo[1],ci_high=hi[1]))
    pd.DataFrame(records).to_csv(dest/"ablation.csv",index=False)
if __name__=="__main__": main()
