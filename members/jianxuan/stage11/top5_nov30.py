"""Score sealed Nov13 signals, or reconstruct the Nov30 forecast on Linux only."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from members.jianxuan.stage10.diagnostics import november_replay as previous
from shared.data_loader import load_metadata
from shared.evaluation import OPEN, CLOSE, evaluate_predictions

ROOT = previous.ROOT
OUT = ROOT / "results/jianxuan_stage11_top5_1130"
ARCHIVE = ROOT / "results/jianxuan_stage11_1130"
DAY = "2026-11-30"
KEY = ["stock_id", "date"]


def truth():
    target, _ = load_metadata(ROOT/"data")
    parts = []
    for stock in target:
        data = pd.read_csv(ROOT/"data_new/market"/f"{stock}.csv", usecols=["date", OPEN, CLOSE])
        parts.append(data[data.date.between("2026-11-16", DAY)].assign(stock_id=stock))
    frame = pd.concat(parts)
    if frame.duplicated(KEY).any() or not frame.groupby("date").size().eq(50).all() or frame.date.nunique()!=11:
        raise ValueError("Incomplete November evaluation keys")
    return frame


def frozen():
    folder = previous.OUT
    file = folder/"predictions.csv"
    manifest = json.loads((folder/"manifest.json").read_text())
    assert previous.digest(file)==manifest["prediction_sha256"] and manifest["train_end"]=="2026-11-13"
    old = pd.read_csv(file,dtype={"stock_id":str})
    groups = old.groupby(["method","stock_id"])
    assert len(groups)==250 and groups.score.nunique().eq(1).all() and groups.predicted_y.nunique().eq(1).all()
    base = old[old.date.eq("2026-11-16")].drop(columns="date")
    data = truth()
    rows = []
    for model, group in base.groupby("method"):
        for date, day in data.groupby("date"):
            result = evaluate_predictions(day,group.assign(date=date))
            rows.append(dict(method=model,date=date,n_long=group.predicted_y.sum(),**result))
    OUT.mkdir(exist_ok=True)
    daily = pd.DataFrame(rows).pivot(index="date",columns="method",values="official_score")[previous.ARMS]
    ref = pd.read_csv(folder/"scores_by_day.csv",index_col="date").drop("total")
    np.testing.assert_allclose(daily.loc[ref.index,ref.columns],ref,atol=1e-14)
    daily.to_csv(OUT/"frozen_origin_daily.csv")
    base.assign(date=DAY).to_csv(OUT/"frozen_origin_1130.csv",index=False)
    print(pd.DataFrame({"11/16-27":daily.iloc[:-1].sum(),"11/30":daily.iloc[-1],"total":daily.sum()}))


def remote():
    if not sys.platform.startswith("linux"):
        raise SystemExit("Run training on Andrea only")
    from members.jianxuan.stage8.fetch_finmind import fetch
    from members.jianxuan.stage9.common9 import fit_predict, SPECS
    from members.jianxuan.final.features import add_all_stock_keys
    from members.jianxuan.final.cv import join_features
    from members.jianxuan.stage7.live_period import load_inputs
    from shared.splits import E1_SEEDS
    cutoff="2026-11-27"
    ids, universe = load_metadata(ROOT/"data")
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        for path in [Path("global/global_data.csv"),*(Path("market")/f"{s}.csv" for s in universe)]:
            previous.copy_through(ROOT/"data_new"/path,directory/path,cutoff)
        fin=directory/"finmind"
        for name in ("daytrade","margin","sbl","dividend","per"):
            source=ARCHIVE/"inputs" if name in ("daytrade","margin") else ROOT/"data_finmind"
            previous.copy_through(source/f"{name}.csv",fin/f"{name}.csv",cutoff)
        path=fin/"sbl.csv"
        sbl=pd.read_csv(path,dtype={"stock_id":str})
        for stock in universe:
            for day in ("2026-11-26",cutoff):
                if ((sbl.stock_id==stock)&(sbl.date==day)).any(): continue
                receipt=OUT/f"sbl_{stock}_{day}.json"
                if not receipt.exists():
                    raw=fetch("TaiwanDailyShortSaleBalances",stock,day,day)
                    if len(raw)!=1 or raw[0]["date"]!=day or str(raw[0]["stock_id"])!=stock:
                        raise ValueError(f"Missing source for {stock} {day}")
                    receipt.write_text(json.dumps(raw))
                sbl=pd.concat([sbl,pd.DataFrame(json.loads(receipt.read_text()))],ignore_index=True)
        sbl.to_csv(path,index=False)
        market,glob,_=load_inputs(ROOT/"data",directory)
        assert market.date.max()==pd.Timestamp(cutoff) and glob.date.max()<=pd.Timestamp(cutoff)
        ext=add_all_stock_keys(market,[DAY],universe)
        features=previous.build_features(ext,glob,{"sbl","wyckoff"},fin)
        train=join_features(market,features,KEY+[OPEN,CLOSE])
        valid=features[features.date.eq(DAY)&features.stock_id.isin(ids)].sort_values("stock_id")
        assert valid.stock_id.tolist()==sorted(ids)
        scores=pd.read_csv(ARCHIVE/"inputs/retail_natural.scores.csv",dtype={"stock_id":str}).set_index("stock_id").loc[valid.stock_id,["score"]].rename(columns={"score":"retail_thr_0005"})
        from dataclasses import replace
        for method in ("lgbm_a","lgbm_b","sbl_wyckoff"):
            spec=SPECS[method]
            if spec.model=="rf":
                spec=replace(spec,params=spec.params|{"n_jobs":8})
            scores[method]=np.mean([fit_predict(spec,train,valid,seed) for seed in E1_SEEDS],axis=0)
        scores["ens_base_lgbm_a"]=(scores.retail_thr_0005+scores.lgbm_a)/2
    assert np.isfinite(scores).all().all()
    predictions=pd.concat([scores[[method]].rename(columns={method:"score"}).assign(
        method=method,date=DAY,predicted_y=(scores[method]>(.0005 if method=="retail_thr_0005" else 0)).astype(int)
    ).reset_index() for method in previous.ARMS])
    predictions.to_csv(OUT/"prior_session_1130.csv",index=False)
    data=truth().query("date == @DAY")
    results=pd.DataFrame([dict(method=m,**evaluate_predictions(data,g)) for m,g in predictions.groupby("method")])
    results.to_csv(OUT/"prior_session_scores.csv",index=False)
    print(results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-refit",action="store_true")
    remote() if parser.parse_args().remote_refit else frozen()
