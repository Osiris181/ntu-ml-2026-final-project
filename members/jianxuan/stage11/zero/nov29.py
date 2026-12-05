"""Reproduce the frozen Phase 1 winner and compare current methods through Sunday Nov 29."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from members.jianxuan.stage8.phase1_frozen_retail import DATA,UPDATE,TEMPLATE,FINMIND,VARIANTS,OUTPUT
from members.jianxuan.stage11.common import ROOT,OUT,KEYS,OPEN,CLOSE
from members.jianxuan.final.model import RF_PARAMS,FinalPreprocessor,training_target,top_half_by_day
from members.jianxuan.final.features import add_alpha_features
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import retail_features
from shared.features import build_f0_dataset
from shared.submission import load_submission_template,build_submission
from shared.splits import E1_SEEDS
from shared.evaluation import evaluate_predictions

def main():
    dest=ROOT/"results/jianxuan_stage11_nov29"
    dest.mkdir(exist_ok=True)
    market,glob,ids=load_inputs(DATA,UPDATE)
    f=add_alpha_features(build_f0_dataset(market,glob),market).merge(retail_features(market,FINMIND),on=KEYS,validate="one_to_one")
    full=market[KEYS+[OPEN,CLOSE]].merge(f,on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    train=full[full.date<"2026-01-01"]
    _,phase=load_submission_template(TEMPLATE,ids)
    recent=sorted(full.loc[full.date.between("2026-11-16","2026-11-29"),"date"].unique())
    assert len(recent)==10 and pd.Timestamp(recent[-1])==pd.Timestamp("2026-11-27")
    test=full[full.stock_id.isin(ids)&full.date.isin(list(pd.to_datetime(phase))+recent)]
    conf=VARIANTS["retail"]
    pre=FinalPreprocessor(conf.extra,conf.drop).fit(train)
    y,_=training_target(train,conf)
    forecasts={}
    x,xt=pre.transform(train).to_numpy(),pre.transform(test).to_numpy()
    for seed in (42,256):
        forest=RandomForestRegressor(**(RF_PARAMS|{"n_jobs":7}),random_state=seed)
        score=forest.fit(x,y).predict(xt)
        pred=test[KEYS].assign(predicted_y=top_half_by_day(test.date,score))
        phase_pred=pred[pred.date.isin(pd.to_datetime(phase))]
        exported=build_submission(phase_pred,TEMPLATE,ids)
        original=OUTPUT if seed==42 else OUTPUT.with_name("jianxuan_rf_final_alpha_retail_seed256_phase1.csv")
        assert exported.astype(str).equals(pd.read_csv(original,dtype=str))
        exported.to_csv(dest/f"phase1_frozen_rf_seed{seed}.csv",index=False)
        forecasts[f"phase1_frozen_{seed}"]=pred
        print("Phase1",seed,evaluate_predictions(test[test.date.isin(pd.to_datetime(phase))],phase_pred),flush=True)
    rows=[]
    for date in recent:
        label=pd.Timestamp(date).strftime("%Y-%m-%d")
        truth=test[test.date.eq(date)]
        src=OUT/"parts"/label
        em=ROOT/"results/jianxuan_stage11_ema"/label/"predictions.csv"
        a=ROOT/"results/jianxuan_stage11_zero_a"/f"{label}_candidates.csv"
        b=ROOT/"results/jianxuan_stage11_zero/track_b_predictions.csv"
        frame=truth[KEYS].copy()
        for path,arms in [(src/"predictions.csv",["rf","lgbm_b","A1","A1_adaptive","A2"]),
                          (em,["A2_ema"]),(a,["A1_z0","A1_zero","A2_gap"]),
                          (b,["B1_floor","B2_three","B2_drift","B2_zero","B2","B2_ema"])]:
            data=pd.read_csv(path,dtype={"stock_id":str},parse_dates=["date"],usecols=KEYS+arms)
            frame=frame.merge(data[data.date.eq(date)],on=KEYS,validate="one_to_one")
        rf=pd.concat(pd.read_pickle(src/f"controls_{s}.pkl") for s in E1_SEEDS).groupby(KEYS).rf.mean().gt(.0005)
        frame=frame.merge(rf.rename("rf_threshold_0005"),on=KEYS,validate="one_to_one")
        for arm,pred in forecasts.items():
            frame=frame.merge(pred[pred.date.eq(date)].rename(columns={"predicted_y":arm}),on=KEYS,validate="one_to_one")
        assert len(frame)==50
        frame["all_zero"]=0
        for arm in frame.columns.difference(KEYS):
            flags=frame[arm].astype(int)
            metrics=evaluate_predictions(truth,frame[KEYS].assign(predicted_y=flags))
            rows.append(dict(date=label,model=arm,n_up=flags.sum(),**metrics))
    daily=pd.DataFrame(rows)
    old=pd.read_csv(ROOT/"results/jianxuan_stage11_zero/daily.csv")
    check=old[old.period.eq("recent")].merge(daily,on=["date","model"],validate="one_to_one")
    assert len(check)==160
    np.testing.assert_allclose(check.official_score_x,check.official_score_y,atol=1e-14,rtol=0)
    table=daily.pivot(index="date",columns="model",values="official_score")
    summary=pd.DataFrame(dict(total=table.sum(),positive_days=table.gt(0).sum(),min_ones=daily.groupby("model").n_up.min())).sort_values("total",ascending=False)
    table.to_csv(dest/"daily_scores.csv")
    summary.to_csv(dest/"ranking.csv")
    print(summary)
if __name__=="__main__":main()
