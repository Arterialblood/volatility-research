"""One-date ATM benchmark. Run with OPENBLAS_NUM_THREADS=1 python pricing.py."""
import numpy as np, pandas as pd
from scipy.special import ndtr,ndtri,gamma
from scipy.stats import qmc
from scipy.optimize import least_squares
from time import perf_counter
from multiprocessing import Pool
months=np.array([1,2,3,6,9,15,21])
T=months/12
# SPX ATM summaries, 2005-09-15. Omit overnight.
vol=np.sqrt([.0123,.0149,.0161,.0183,.0195,.0209,.022])
slope=-np.array([.1601,.1372,.1221,.0945,.0815,.0679,.0594])/(2*vol)
train=np.array([0,2,3,5])
test=np.array([1,4,6])
def bs(k,v):
    s=v*np.sqrt(T)
    return ndtr(-k/s+s/2)-np.exp(k)*ndtr(-k/s-s/2)
def iv(k,c):
    lo=np.zeros(len(T)); hi=lo+2
    for _ in range(32):
        m=(lo+hi)/2
        ok=bs(k,m)<c
        lo=np.where(ok,m,lo); hi=np.where(ok,hi,m)
    return (lo+hi)/2
def innovations(m,p,seed):
    n=21*m
    z=ndtri(qmc.Sobol(2*n,scramble=True,seed=seed).random_base2(p-1)).T
    return np.ascontiguousarray(np.hstack((z,-z)))
def simulate(name,x,m,z):
    # All models have four fitted coordinates. Forward 1, zero rates.
    n=21*m; dt=1/(12*m); N=z.shape[1]
    y=np.zeros(N); totals=[]; neg=0
    if name=='Heston':
        s,l,nu,rho=x; v=np.full(N,s*s)
    if name=='rBergomi':
        s,l,eta,rho=x; h=.1
        w=np.sqrt(2*h)*dt**h*np.diff(np.arange(n+1)**(.5+h))/(.5+h)
        past=np.cumsum(w*w)
    if name=='QRH':
        s,l,eta,alpha=x
        # a=1, c=.30*s^2, b=s*sqrt(.70); constant theta0 chosen for
        # long-run deterministic volatility l. Lambda=1.5.
        c=.30*s*s; b=s*np.sqrt(.70); theta=b-np.sqrt(l*l-c)
        w=dt**alpha*np.diff(np.arange(n+1)**alpha)/gamma(1+alpha)
        hist=np.empty((n,N))
    for j in range(n):
        if name=='Heston':
            neg+=(v<0).mean()
            u=np.maximum(v,0)
        elif name=='rBergomi':
            g=np.einsum('i,ij->j',w[:j][::-1],z[:j]) if j else 0
            u=(l*l+(s*s-l*l)*np.exp(-3*j*dt))*np.exp(eta*g-.5*eta**2*(past[j-1] if j else 0))
        else:
            state=np.einsum('i,ij->j',w[:j][::-1],hist[:j]) if j else 0
            u=(np.minimum(state-b,2))**2+c
            hist[j]=1.5*(theta-state)+eta*np.sqrt(u/dt)*z[j]
        shock=z[j] if name=='QRH' else rho*z[j]+np.sqrt(1-rho*rho)*z[n+j]
        y+=np.sqrt(u*dt)*shock-.5*u*dt
        if name=='Heston': v+=3*(l*l-u)*dt+nu*np.sqrt(u*dt)*z[j]
        if (j+1) in months*m: totals.append(np.exp(y.copy()))
    f=np.array(totals)
    mart=max(abs(f.mean(1)-1))
    f/=f.mean(1)[:,None]
    return f,mart,neg/n
def measure(f):
    def get(k):return iv(k,np.maximum(f-np.exp(k),0).mean(1))
    return get(0),(get(.01)-get(-.01))/.02
bounds={'Heston':([.07,.115,.05,-.98],[.16,.22,.85,-.1],[.105,.16,.35,-.65]),
        'rBergomi':([.07,.115,.1,-.98],[.16,.22,2.4,-.1],[.105,.16,1.3,-.65]),
        'QRH':([.07,.115,.05,.53],[.16,.22,1.15,.94],[.105,.16,.45,.7])}
def fit(args):
    name,seed=args
    z=innovations(4,12,seed)
    low,high,x=bounds[name]
    def cost(x):
        a,b=measure(simulate(name,x,4,z)[0])
        return np.r_[(a-vol)[train]/.01,(b-slope)[train]/.1]
    t=perf_counter()
    res=least_squares(cost,x,bounds=(low,high),diff_step=.002,max_nfev=32,ftol=1e-5)
    elapsed=perf_counter()-t
    rows=[]
    for m in [4,8]:
        f,err,neg=simulate(name,res.x,m,innovations(m,15,1000+seed))
        a,b=measure(f)
        for i,k in enumerate(months):
            rows.append([name,seed,m,k,'test' if i in test else 'fit',vol[i],a[i],slope[i],b[i],bs(0,vol)[i],bs(0,a)[i],err,neg,elapsed,res.nfev,res.success,*res.x])
    return rows
if __name__=='__main__':
    assert np.allclose(iv(0,bs(0,vol)),vol)
    with Pool(3) as pool:
        rows=sum(pool.map(fit,[(name,i) for i in [3,11,29] for name in bounds]),[])
    d=pd.DataFrame(rows,columns='model seed steps_month months split target_iv iv target_skew skew target_call call mart_error neg_freq seconds nfev success s l param3 param4'.split())
    d.to_csv('pricing.csv',index=False)
    for k in ['iv','skew','call']: d[k]=(d[k]-d['target_'+k])**2
    print(np.sqrt(d.groupby(['model','steps_month','split'])[['iv','skew','call']].mean()))
    print(d[d.months.eq(1)&d.steps_month.eq(8)].iloc[:,[0,1,11,12,13,15,16,17,18,19]].to_string(index=False))
