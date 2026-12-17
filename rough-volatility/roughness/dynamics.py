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
        # Exact strike derivative of the conditional call gives the digital.
        s=np.sqrt((1-rho*rho)*I)
        digital=ndtr(np.log(f)/s-s/2).mean()
        total=iv[1]*np.sqrt(T)
        vega=np.sqrt(T/(2*np.pi))*np.exp(-total**2/8)
        skew=(ndtr(-total/2)-digital)/vega
        # Project the forward variance shock on log spot. Average the
        # singular kernel over each time cell including the first one.
        direction=eta*rho*w[:m]/np.sqrt(dt*.04)
        def shifted(b):
            vb=v[:,:m]*np.exp(b*direction)
            ib=vb.sum(1)*dt
            jb=(np.sqrt(vb)*dw[:,:m]).sum(1)
            fb=np.exp(rho*jb-.5*rho**2*ib)
            c=call(fb,1,np.sqrt((1-rho**2)*ib)).mean()
            return brentq(lambda a:call(1,1,a*np.sqrt(T))-c,.001,2)
        def beta(b):
            return (shifted(b)-shifted(-b))/(2*b)
        spread=(call(f,.999,s)-call(f,1.001,s)).mean()/.002
        result.append([H,n,seed,T,skew,(iv[2]-iv[0])/.01,beta(.0001),
                       beta(.00005),digital,spread])
    return result

if __name__=="__main__":
    check=np.array(smile(.1,96,0,eta=0,rho=0))
    assert np.max(abs(check[:,4:8]))<1e-8
    rows=[row for h in [.1,.5] for n in [192,768] for seed in range(12)
          for row in smile(h,n,seed)]
    df=pd.DataFrame(rows,columns="H steps seed T skew finite beta half digital spread".split())
    df.to_csv("batches.csv",index=False)
    summary=[]
    for keys,g in df.groupby(["H","steps","T"]):
        ratio=g.beta.mean()/g["skew"].mean()
        se=(g.beta-ratio*g["skew"]).sem()/abs(g["skew"].mean())
        summary.append([*keys,g["skew"].mean(),g.beta.mean(),ratio,se,
                        abs(g.beta.mean()-g.half.mean()),abs(g.digital.mean()-g.spread.mean())])
    out=pd.DataFrame(summary,columns="H steps T skew beta SSR SE bump_gap digital_gap".split())
    out.to_csv("dynamics.csv",index=False)
    print(out.round(6).to_string(index=False))
