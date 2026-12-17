"""Simulated rough Bergomi calls, normalized forward 1, zero rates."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.signal import fftconvolve
import pandas as pd

def call(f,k,s):
    d=np.log(f/k)/s+s/2
    return f*ndtr(d)-k*ndtr(d-s)

def smile(H,n,seed,eta=1.3,rho=-.7):
    rng=np.random.default_rng(seed)
    dt=.25/n
    z=rng.normal(size=(2048,n))
    z=np.vstack([z,-z])
    dw=z*np.sqrt(dt)
    # Exact newest kernel cell conditional on dW, cell averages elsewhere.
    p=H+.5
    w=np.sqrt(2*H)*dt**H*np.diff(np.arange(n+1)**p)/p
    noise=rng.normal(size=(2048,n))
    g=fftconvolve(z,w[None,:],axes=1)[:,:n]
    g+=np.sqrt(max(dt**(2*H)-w[0]**2,0))*np.vstack([noise,-noise])
    var=dt**(2*H)+np.cumsum(w[1:]**2)
    v=.04*np.exp(eta*np.column_stack([np.zeros(len(z)),g[:,:-1]])-.5*eta**2*np.r_[0,dt**(2*H),var[:-1]])
    result=[]
    for m in [n//12,n//3,n]:
        T=m*dt
        I=v[:,:m].sum(1)*dt
        J=(np.sqrt(v[:,:m])*dw[:,:m]).sum(1)
        f=np.exp(rho*J-.5*rho**2*I)
        iv=[]
        for k in np.exp([-.005,0,.005]):
            price=call(f,k,np.sqrt((1-rho**2)*I)).mean()
            iv.append(brentq(lambda s:call(1,k,s*np.sqrt(T))-price,.001,2))
        result.append([H,n,seed,T,iv[1],(iv[2]-iv[0])/.01])
    return result

assert all(abs(a[-2]-.2)<1e-8 and abs(a[-1])<1e-7 for a in smile(.1,48,0,0,0))
r=pd.DataFrame([row for h in [.1,.5] for n in [96,192] for seed in range(12)
                for row in smile(h,n,seed)],columns='H steps seed T ATM skew'.split())
r.to_csv('smiles.csv',index=False)
print(r.groupby(['H','steps','T'])['skew'].agg(['mean','sem']))
