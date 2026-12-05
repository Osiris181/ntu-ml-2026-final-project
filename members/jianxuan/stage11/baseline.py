from sklearn.ensemble import RandomForestRegressor
from members.jianxuan.stage11.common import *
from members.jianxuan.final.model import training_target, RF_PARAMS
from members.jianxuan.stage9.common9 import SPECS,_model
from shared.splits import E1_SEEDS

def main():
    market,features,_=inputs()
    full=features.merge(market[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    for label,end,dates in windows(full.date.unique()):
        dest=OUT/"parts"/label
        dest.mkdir(parents=True,exist_ok=True)
        train=full[full.date<=end]
        test=full[full.date.isin(dates)]
        x,xt=matrices(train,test)
        y,_=training_target(train,BASE)
        for seed in E1_SEEDS:
            path=dest/f"controls_{seed}.pkl"
            if path.exists(): continue
            rf=RandomForestRegressor(**(RF_PARAMS|{"n_jobs":7}),random_state=seed)
            gb=_model(SPECS["lgbm_b"],seed).set_params(n_jobs=7)
            save(test[KEYS].assign(rf=rf.fit(x,y).predict(xt),lgbm_b=gb.fit(x,y).predict(xt)),path)
            print(label,seed,flush=True)
if __name__=="__main__": main()
