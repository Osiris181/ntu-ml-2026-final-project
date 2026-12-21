import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

COLS=("cluster_residual_return_1d","cluster_momentum_5d")
class ClusterPanel:
    def __init__(self,market):
        prices=market.pivot(index="date",columns="stock_id",values="etl:adj_close").sort_index()
        returns=prices.pct_change(fill_method=None).to_numpy()
        self.dates=prices.index
        self.ids=prices.columns
        self.x=np.full((*returns.shape,21),np.nan)
        for i in range(20,len(prices)):
            history=returns[i-20:i].T
            self.x[i,:,:20]=history
            self.x[i,:,20]=history.std(axis=1)
        self.train=np.full((*returns.shape,2),np.nan)
        fitted=None
        for i in range(len(prices)):
            if fitted is None or self.dates[i].month!=self.dates[i-1].month:
                fitted=self.fit(i)
            if fitted is not None:
                self.train[i]=self.values(i,fitted)
    def fit(self,i):
        z=self.x[max(0,i-19):i+1].reshape(-1,21)
        z=z[np.isfinite(z).all(axis=1)]
        if len(z)<6:return None
        scaler=StandardScaler().fit(z)
        model=KMeans(n_clusters=6,n_init=3,random_state=42).fit(scaler.transform(z))
        return scaler,model
    def values(self,i,fitted):
        x=self.x[i]
        ok=np.isfinite(x).all(axis=1)
        result=np.full((len(x),2),np.nan)
        if not ok.any():return result
        z=x[ok]
        scaler,model=fitted
        groups=model.predict(scaler.transform(z))
        day=z[:,19]; mom=np.prod(1+z[:,15:20],axis=1)-1
        result[ok,0]=day-pd.Series(day).groupby(groups).transform("mean")
        result[ok,1]=pd.Series(mom).groupby(groups).transform("mean")-mom.mean()
        return result
    def features(self,end,dates):
        n=self.dates.searchsorted(end,side="right")
        idx=self.dates.get_indexer(dates)
        assert (idx>=n).all()
        fitted=self.fit(n-1)
        arr=np.concatenate((self.train[:n],np.stack([self.values(i,fitted) for i in idx])))
        keys=pd.MultiIndex.from_product([self.dates[:n].append(self.dates[idx]),self.ids],names=["date","stock_id"])
        return pd.DataFrame(arr.reshape(-1,2),index=keys,columns=COLS).reset_index()
