"""Run with python forecast.py path/to/realized_variance_stocks_20261030.csv"""
import sys
import numpy as np
import pandas as pd
from scipy.special import betainc

def exponent(x,q):
    lag=np.arange(1,21)
    moment=[np.mean(abs(x[k:]-x[:-k])**q) for k in lag]
    return np.polyfit(np.log(lag),np.log(moment),1)[0]/q

def score(g):
    g=g.sort_values('date')
    assert g.date.is_unique and (g[['rv5','rk']]>0).all().all()
    n=g.date.searchsorted('2024-01-01')
    x=np.log(g.rv5.to_numpy())
    h=exponent(x[:n],2)
    assert 0<h<.5
    # Integrate the one-day fractional prediction kernel in daily bins.
    u=np.arange(253,dtype=float)
    w=np.diff(betainc(.5-h,.5+h,u/(1+u)))
    w/=w.sum()
    hist=np.lib.stride_tricks.sliding_window_view(x,252)[:-1,::-1]
    y=x[252:]
    train=n-252
    har=np.column_stack([np.ones(len(y))]+[hist[:,:k].mean(1) for k in (1,5,22)])
    rough=hist@w
    def loss(X):
        b=np.linalg.lstsq(X[:train],y[:train],rcond=None)[0]
        e=y-X@b
        e=e[train:]-np.log(np.exp(e[:train]).mean())
        return np.exp(e)-e-1
    a,b,c=map(loss,[har,np.column_stack([np.ones(len(y)),rough]),np.column_stack([har,rough])])
    return [h,exponent(x[:n],1),exponent(np.log(g.rk.to_numpy()[:n]),2),len(a),a.mean(),b.mean(),c.mean()],c-a
d=pd.read_csv(sys.argv[1],usecols=['date','symbol','rv5','rk'])
assert d.pivot(index='date',columns='symbol',values='rv5').notna().all().all()
rows=[]; diffs=[]
for s,g in d.groupby('symbol'):
    row,diff=score(g)
    rows.append([s,*row]); diffs.append(diff)
out=pd.DataFrame(rows,columns='symbol H2 H1 H2rk days HAR Rough Combined'.split())
out.to_csv('results.csv',index=False)
print(out.median(numeric_only=True),out.mean(numeric_only=True),(out.Combined<out.HAR).sum())
# Circular block bootstrap, preserving cross-sectional dependence
z=np.mean(diffs,axis=0)
start=np.random.default_rng(42).integers(len(z),size=(3000,(len(z)+19)//20))
idx=(start[:,:,None]+np.arange(20))%len(z)
print(np.quantile(z[idx.reshape(len(idx),-1)[:,:len(z)]].mean(1),[.025,.975]))
