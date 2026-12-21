from lightgbm import LGBMRegressor
import pandas as pd
from members.jianxuan.stage11.common import ROOT, OUT, inputs, windows, matrices, KEYS, OPEN, CLOSE, BASE
from members.jianxuan.stage11.factors import enrich,EXTRA
from members.jianxuan.stage11.ema.features import stocks,NAMES
from members.jianxuan.final.model import training_target
from members.jianxuan.stage9.common9 import LGBM_B
from shared.splits import E1_SEEDS

DEST=ROOT/"results/jianxuan_stage11_ema"
def run():
    market,features,targets=inputs()
    f=enrich(features,market,ROOT/"data_finmind").merge(stocks(market),on=KEYS,validate="one_to_one")
    full=f.merge(market[KEYS+[OPEN,CLOSE]],on=KEYS,validate="one_to_one").sort_values(["date","stock_id"])
    for label,end,dates in windows(full.date.unique()):
        path=DEST/label
        path.mkdir(parents=True,exist_ok=True)
        train=full[full.date<=end]
        test=full[full.date.isin(dates)&full.stock_id.isin(targets)]
        x,xt=matrices(train,test,EXTRA+NAMES)
        y,_=training_target(train,BASE)
        pred=test[KEYS].copy()
        for seed in E1_SEEDS:
            model=LGBMRegressor(**LGBM_B,n_jobs=7,verbosity=-1,random_state=seed)
            pred[str(seed)]=model.fit(x,y).predict(xt)
        pred["A2_ema"]=pred[[str(s) for s in E1_SEEDS]].mean(axis=1)>0
        pred.to_csv(path/"stock.csv",index=False)
        print(label,flush=True)
if __name__=="__main__":run()
