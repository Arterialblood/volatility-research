"""Reduced-form physical-measure comparison, not filtering latent Q states."""
import numpy as np,pandas as pd,sys
from scipy.stats import norm
from scipy.special import gamma
d=pd.read_csv(sys.argv[1],usecols='date symbol open_price close_price rv5'.split())
assert d.pivot(index='date',columns='symbol',values='rv5').notna().all().all()
names=['HAR','Exponential','Fractional','Quadratic']
rows=[]; panel=[]
for symbol,g in d.groupby('symbol'):
    g=g.sort_values('date')
    r=np.log(g.close_price.to_numpy()/g.open_price.to_numpy())
    x=np.log(g.rv5.to_numpy())
    def lag(z):return np.lib.stride_tricks.sliding_window_view(z,252)[:-1,::-1]
    y=x[252:]; hist=lag(x); returns=lag(r)
    train=g.date.searchsorted('2024-01-01')-252
    valid=g.date.searchsorted('2022-01-01')-252
    base=np.column_stack([np.ones(len(y))]+[hist[:,:k].mean(1) for k in (1,5,22)])
    def predict(X,n):
        b=np.linalg.lstsq(X[:n],y[:n],rcond=None)[0]
        e=y-X@b
        gap=e[n:]-np.log(np.exp(e[:n]).mean())
        return np.exp(gap)-gap-1
    losses=[]
    for name in names:
        choices=[]
        for p in ([0] if name=='HAR' else [5,22,63] if name=='Exponential' else [.55,.65,.8]):
            X=base
            if name!='HAR':
                t=np.arange(253)/252
                if name=='Exponential': w=np.exp(-np.arange(252)/p)
                else:
                    w=np.diff(t**p)/gamma(p+1)
                    if name=='Quadratic':
                        # Discrete resolvent of state = K*(returns - lambda*state*dt).
                        for i in range(1,len(w)):
                            w[i]-=1.5*np.dot(w[:i][::-1],np.diff(t[:i+1]**p)/gamma(p+1))
                state=returns@(w/np.linalg.norm(w))
                X=np.column_stack([base,state])
                if name=='Quadratic': X=np.column_stack([X,state**2])
            choices.append((predict(X,valid)[:train-valid].mean(),p,X))
        _,p,X=min(choices,key=lambda a:a[0])
        loss=predict(X,train); losses.append(loss)
        rows.append([symbol,name,p,loss.mean()])
    panel.append(losses)
pd.DataFrame(rows,columns=['symbol','model','selected','QLIKE']).to_csv('stock_scores.csv',index=False)
a=np.array(panel)
daily=a.mean(0)
pd.DataFrame(daily.T,index=g.date.to_numpy()[252+train:],columns=names).to_csv('daily_losses.csv')
out=[]
for k,name in enumerate(names):
    diff=daily[k]-daily[0]
    z=diff-diff.mean()
    lr=z@z+2*sum((1-j/21)*(z[j:]@z[:-j]) for j in range(1,21))
    se=np.sqrt(lr)/len(z)
    out.append([name,daily[k].mean(),(a[:,k].mean(1)<a[:,0].mean(1)).sum(),diff.mean(),se,2*norm.sf(abs(diff.mean()/se)) if se else np.nan])
o=pd.DataFrame(out,columns='model QLIKE wins delta HAC_SE p'.split())
print(o);o.to_csv('forecast.csv',index=False)
