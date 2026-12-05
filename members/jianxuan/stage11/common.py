from pathlib import Path
import numpy as np
import pandas as pd
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage9.common9 import BASE, build_features
from members.jianxuan.final.model import FinalPreprocessor, OPEN, CLOSE
from shared.data_loader import KEYS

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"results/jianxuan_stage11"
def inputs():
    market, glob, targets=load_inputs(ROOT/"data", ROOT/"data_new")
    features=build_features(market,glob,set())
    return market,features,targets

def windows(days):
    days=pd.DatetimeIndex(sorted(days))
    for year in (2023,2024,2025):
        test=days[days.year==year]
        yield str(year), days[days<test.min()][-6],test
    phase=pd.to_datetime(pd.read_csv(ROOT/"sample_submission.csv",nrows=0).columns[1:])
    assert len(phase)==84 and phase.isin(days).all()
    yield "phase1",pd.Timestamp("2026-05-31"),phase
    recent=days[(days>="2026-11-16")&(days<="2026-11-27")]
    assert len(recent)==10
    for date in recent:
        yield date.strftime("%Y-%m-%d"),days[days<date][-1],pd.DatetimeIndex([date])

def matrices(train,test,extra=()):
    pre=FinalPreprocessor(BASE.extra+tuple(extra),BASE.drop).fit(train)
    return pre.transform(train).to_numpy(),pre.transform(test).to_numpy()

def save(frame,path):
    tmp=path.with_suffix(".tmp")
    frame.to_pickle(tmp)
    tmp.replace(path)
