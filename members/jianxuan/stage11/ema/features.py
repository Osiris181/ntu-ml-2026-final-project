import numpy as np
import pandas as pd

NAMES=("rank_stock_ema21_bear_reject","rank_trendline_slope_20d","rank_trendline_break_zscore")
def geometry(group):
    o,h,l,c=(group[k] for k in ("open","high","low","close"))
    prev=c.shift()
    atr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1).rolling(20).mean()
    atr=atr.where(atr>0)
    ema=c.ewm(span=21,adjust=False,min_periods=21).mean()
    slope=(ema-ema.shift(5))/atr
    hit=(slope<0)&(h>=ema*.995)
    spread=(h-l).replace(0,np.nan)
    body=(o-c).clip(lower=0)/spread
    shadow=(h-pd.concat([o,c],axis=1).max(axis=1))/spread
    strength=(slope*pd.concat([body,shadow],axis=1).max(axis=1)).where(hit,0).where(slope.notna())
    center=c.rolling(20).mean()
    weights=np.arange(20)-9.5
    trend=c.rolling(20).apply(lambda x: np.dot(x,weights)/665,raw=True)
    resid=c-center-trend*9.5
    variance=(c.rolling(20).var()*19-trend.pow(2)*665)/18
    z=resid/np.sqrt(variance.where(variance>1e-12*c.pow(2)))
    return pd.DataFrame(dict(stock_ema21_bear_reject=strength,trendline_slope_20d=trend/atr,
        trendline_break_zscore=z,trendline_break_down=(z< -1.5).where(z.notna()),trendline_break_up=(z>1.5).where(z.notna()),
        taiex_below_ema21=(c<ema).astype(float).where(ema.notna()),taiex_distance=(c-ema)/atr,
        taiex_ema21_slope=slope,taiex_ema21_rejection=(hit&(c<o)&(c<ema)).astype(float).where(slope.notna())))
def stocks(market):
    parts=[]
    for stock,g in market.sort_values("date").groupby("stock_id"):
        raw=g.rename(columns={f"etl:adj_{k}":k for k in ("open","high","low","close")})
        f=geometry(raw).shift(1).iloc[:,:5].copy()
        parts.append(f.assign(stock_id=stock,date=g.date))
    frame=pd.concat(parts,ignore_index=True)
    for k in NAMES: frame[k]=frame.groupby("date")[k[5:]].rank(pct=True)
    return frame
