"""Steady-state replication: AHKR firm dynamics + CES young/old (eps) + robots (form (7))."""
import numpy as np, sys
from dataclasses import dataclass, replace
from scipy.optimize import fsolve, least_squares
Y5=5
@dataclass
class P:
    theta: float=0.67; R: float=1.04**5; g_e: float=1.02**5
    gz: float=1.0195*(1.02**5)**0.64/(1.02**5)
    delta: float=1-0.965**5; xi: float=3.77; f: float=1.03
    gamma: float=0.22; eps: float=1.0; alpha: float=0.022; sigma: float=2.0
    u: float=0.01; kappa_a: float=7.8; automation: bool=True
    sub:int=8; n:int=8*800
    @property
    def kappa(s): return 0.82*s.f/5
    @property
    def beta(s): return (1-s.delta)*s.g_e/s.R
def grid(p):
    step=-np.log(p.gz)/p.sub
    lz=np.log(0.3)+step*np.arange(p.n); z=np.exp(lz)
    edges=np.exp(np.append(lz,lz[-1]+step))
    cdf=np.where(edges>=1,1-edges**(-p.xi),0.0)
    return z,np.diff(cdf),step
def ces_cost(a,b,g,e):
    if abs(e-1)<1e-9: return (a/(1-g))**(1-g)*(b/g)**g
    return ((1-g)**e*a**(1-e)+g**e*b**(1-e))**(1/(1-e))
def given_w(wM,wO,p):
    z,prob,step=grid(p); th=p.theta; g=p.gamma; e=p.eps; s=p.sigma
    c_h=(wM**(1-s)+p.alpha**s*p.u**(1-s))**(1/(1-s))
    c_n=ces_cost(wM,wO,g,e); c_a=ces_cost(c_h,wO,g,e)
    def stat(c):
        B=(th*z/c)**(1/(1-th)); y=z*B**th; return B,y,y-c*B
    Bn,yn,pin=stat(c_n); Ba,ya,pia=stat(c_a)
    K=(1-th)*th**(th/(1-th)); gc=K*(c_a**(-th/(1-th))-c_n**(-th/(1-th)))
    if p.automation and gc>0:
        lzs=(1-th)*np.log(p.kappa_a/gc)
        wa=np.clip((np.log(z)+step-lzs)/step,0,1)
    else: wa=np.zeros_like(z)
    pi=wa*(pia-p.kappa_a)+(1-wa)*pin-p.f
    k=p.sub; nr=len(z)//k; pim=pi.reshape(nr,k); Vm=np.zeros((nr,k)); prev=np.zeros(k)
    for j in range(nr):
        prev=np.maximum(0.0,pim[j]+p.beta*prev); Vm[j]=prev
    V=Vm.reshape(-1)
    ih=int(np.argmax(V>0))
    fe=np.sum(prob*V)-p.kappa
    pm=prob.reshape(nr,k); am=np.zeros((nr,k)); nxt=np.zeros(k)
    for j in range(nr-1,-1,-1):
        nxt=pm[j]+(1-p.delta)*nxt; am[j]=nxt
    mu=am.reshape(-1).copy(); mu[:ih]=0.0
    # shares in bundle cost
    def shares(cy,c):
        if abs(e-1)<1e-9: return 1-g,g
        sy=(1-g)**e*cy**(1-e)/c**(1-e); return sy,1-sy
    syn,son=shares(wM,c_n); sya,soa=shares(c_h,c_a)
    lMn=syn*c_n*Bn/wM; lOn=son*c_n*Bn/wO
    h=sya*c_a*Ba/c_h; lOa=soa*c_a*Ba/wO
    lMa=(wM/c_h)**(-s)*h; ma=p.alpha**s*(p.u/c_h)**(-s)*h
    return dict(z=z,mu=mu,wa=wa,y=wa*ya+(1-wa)*yn,lM=wa*lMa+(1-wa)*lMn,lO=wa*lOa+(1-wa)*lOn,
                m=wa*ma,fe=fe,c_n=c_n,c_a=c_a,c_h=c_h,lMa=lMa,lOa=lOa,lMn=lMn,lOn=lOn,step=step,ya=ya,yn=yn)
def ss(M,O,p,guess=None):
    if guess is None: guess=(0.2,0.2)
    def res(lw):
        wM,wO=np.exp(lw); s=given_w(wM,wO,p)
        return [s['fe']/p.kappa, np.log(np.sum(s['mu']*s['lM'])/np.sum(s['mu']*s['lO']))-np.log(M/O)]
    lw,info,ier,msg=fsolve(res,np.log(guess),full_output=True,xtol=1e-12)
    if ier!=1 or max(abs(np.array(res(lw))))>1e-7:
        for g0 in [(0.1,0.1),(0.3,0.3),(0.5,0.5),(0.15,0.25),(1,1),(0.05,0.05)]:
            lw,info,ier,msg=fsolve(res,np.log(g0),full_output=True,xtol=1e-12)
            if ier==1 and max(abs(np.array(res(lw))))<1e-7: break
    wM,wO=np.exp(lw); s=given_w(wM,wO,p)
    Me=M/np.sum(s['mu']*s['lM']); mu=s['mu']*Me
    L=M+O; lf=s['lM']+s['lO']
    # firm employment by status for 50+ threshold (interpolated in log z)
    def above50(l):  # fraction of each cell with employment>=50; l increasing in z
        ll=np.log(np.maximum(l,1e-300)); d=np.gradient(ll)
        return np.clip((ll+d/2-np.log(50))/np.maximum(d,1e-12),0,1)
    la=s['lMa']+s['lOa']; ln=s['lMn']+s['lOn']
    big_a=above50(la); big_n=above50(ln)
    firms=mu.sum(); 
    big_firms=np.sum(mu*(s['wa']*big_a+(1-s['wa'])*big_n))
    big_emp=np.sum(mu*(s['wa']*big_a*la+(1-s['wa'])*big_n*ln))
    big_adopt=np.sum(mu*s['wa']*big_a)
    Y=np.sum(mu*s['y']); K=np.sum(mu*s['m'])
    return dict(ok=(ier==1),resid=max(abs(np.array(res(lw)))),wM=wM,wO=wO,Y=Y,K=K,L=L,YL=Y/L,rpw=K/L,
        size=L/firms,emp50=big_emp/L,adopt50=big_adopt/big_firms,adopt_all=np.sum(mu*s['wa'])/firms,
        share50=big_firms/firms,adopt_emp=np.sum(mu*s['wa']*la)/L,rent_Y=p.u*K/Y,
        rent_wb=p.u*K/(wM*M+wO*O),gain=(s['c_a']/s['c_n'])**(-p.theta/(1-p.theta))-1,
        elas=None)
W={2025:(3.339,1.169,51.68),2040:(2.681,1.206,50.06)}