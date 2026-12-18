from model_ss import *
from scipy.optimize import brentq
import json, itertools
b=(1-0.1)**5*1.02**5/1.04**5
def rent_factor(g):
    lam=(1-g)**5
    if g==0: return 1.04**5/1.02**5-(0.9**5)
    S=lam+b*lam**2+b**2*lam**3/(1-b)
    return (1.04**5/1.02**5)/S
P_OVER_W=28.63/(92.4*5)   # robot price / five-year labor cost
def calibrate(eps,sigma,mult,g,gamma_rule='ratio',adopt=0.057,p0=None):
    M,O,_=W[2025]; ratio=P_OVER_W*rent_factor(g)*mult
    base=P(eps=eps,sigma=sigma)
    x0=np.log([1.03,3.77,0.022*mult**0.5,7.8,0.45/(1-0.45) if gamma_rule=='ratio' else 0.22/0.78]) if p0 is None else p0
    state={'w':(1.0,1.0)}
    def mk(x):
        f,xi,al,ka,go=np.exp(x); gam=go/(1+go)
        if gamma_rule!='ratio': gam=gamma_rule
        return replace(base,f=f,xi=xi,alpha=al,kappa_a=ka,gamma=gam)
    def res(x):
        p=mk(x)
        # fixed point on u = ratio*wM
        wM=state['w'][0]
        for it in range(40):
            q=replace(p,u=ratio*wM); r=ss(M,O,q,state['w'])
            if abs(r['wM']/wM-1)<1e-10: break
            wM=r['wM']
        state['w']=(r['wM'],r['wO']); state['r']=r; state['p']=q
        out=[r['size']/8.2-1, r['emp50']/0.43-1, r['rpw']/0.089-1, r['adopt50']/adopt-1]
        out.append(r['wO']/r['wM']/1.007-1 if gamma_rule=='ratio' else x[4]-x0[4])
        return out
    # start wages from no-robot economy
    r0=ss(M,O,replace(mk(x0),automation=False)); state['w']=(r0['wM'],r0['wO'])
    sol=least_squares(res,x0,xtol=1e-12,ftol=1e-12,gtol=1e-12,x_scale=0.1)
    res(sol.x)
    return state['p'],state['r'],np.max(np.abs(sol.fun)),sol.x
def experiment(p,r25,g):
    out={}
    M0,O0,P0=W[2025]; M1,O1,P1=W[2040]
    n25=ss(M0,O0,replace(p,automation=False),(r25['wM'],r25['wO']))
    n40=ss(M1,O1,replace(p,automation=False),(n25['wM'],n25['wO']))
    p40=replace(p,u=p.u*(1-g)**15)
    d40=ss(M1,O1,p40,(n40['wM'],n40['wO']))
    q=lambda r,Pp: np.log(r['Y']/Pp)
    loss_n=100*(q(n40,P1)-q(n25,P0)); loss_d=100*(q(d40,P1)-q(r25,P0))
    lp=100*(np.log((M1+O1)/P1)-np.log((M0+O0)/P0))
    out=dict(loss_norobot=loss_n,workers=lp,composition=loss_n-lp,loss_robots=loss_d,contribution=loss_d-loss_n,
             rpw40=d40['rpw'],adopt40=d40['adopt50'],rel_wage_change=100*(np.log(n40['wM']/n40['wO'])-np.log(n25['wM']/n25['wO'])),
             wMu=100*np.log((d40['wM']/p40.u)/(r25['wM']/p.u)),ok=d40['ok'] and d40['resid']<1e-7 and n40['resid']<1e-7,adopt_emp40=d40['adopt_emp'])
    return out