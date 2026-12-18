import pandas as pd,numpy as np,json,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # reads the panel written by build_panel.py in this folder
w=pd.read_csv('kosis_PAYN32_PAYN42_mfg_wages_edu_sex_age_2009_2025_long.csv')
AGES=['20 ~ 24','25 ~ 29','30 ~ 34','35 ~ 39','40 ~ 44','45 ~ 49','50 ~ 54','55 ~ 59','60세 ~']
EDU=['중졸이하','고졸','전문대졸','대졸이상']
OLD=['55 ~ 59','60세 ~']

def ols_iv(y,X,cl,Z=None,names=None):
    """2SLS if Z given (Z replaces endog col 0 of X). returns beta0, se(cluster), se(HC1), n"""
    y=np.asarray(y,float);X=np.asarray(X,float);n,k=X.shape
    if Z is None: Xh=X
    else:
        Z=np.asarray(Z,float);P=Z@np.linalg.pinv(Z.T@Z)@Z.T;Xh=P@X
    XtXi=np.linalg.pinv(Xh.T@Xh);b=XtXi@Xh.T@y;e=y-X@b
    # cluster
    meat=np.zeros((k,k));G=0
    for g in pd.unique(cl):
        m=cl==g;s=Xh[m].T@e[m];meat+=np.outer(s,s);G+=1
    rank=np.linalg.matrix_rank(Xh)
    c=G/(G-1)*(n-1)/(n-rank)
    Vc=c*XtXi@meat@XtXi
    Vh=n/(n-rank)*XtXi@(Xh.T*(e**2))@Xh@XtXi
    return b[0],np.sqrt(Vc[0,0]),np.sqrt(Vh[0,0]),n,G
def dummies(s,prefix):
    return pd.get_dummies(s,prefix=prefix,drop_first=False).astype(float)

def eps_txt(b,se):
    lo,hi=b-1.96*se,b+1.96*se
    e=-1/b if b<0 else np.inf
    # CI for eps: invert beta CI over negative region
    ehi=np.inf if hi>=0 else -1/hi
    elo=-1/lo if lo<0 else np.inf
    return e,elo,ehi

res=[]
def add(name,group,b,sec,seh,n,G,note=''):
    e,elo,ehi=eps_txt(b,sec)
    res.append(dict(spec=name,group=group,beta=b,se_cluster=sec,se_hc1=seh,n=n,clusters=G,eps=e,eps_lo=elo,eps_hi=ehi,note=note))

# ---------- cell panel ----------
def cells(sex='전체',hourly=False):
    c=w[(w.sex==sex)&w.edu.isin(EDU)&w.age.isin(AGES)].dropna(subset=['workers','wage_month_krw1000']).copy()
    if hourly:
        c['lw']=np.log(c.wage_month_krw1000/c.hours_month); c['ln']=np.log(c.workers*c.hours_month)
    else:
        c['lw']=np.log(c.wage_month_krw1000); c['ln']=np.log(c.workers)
    c['ye']=c.year.astype(str)+'_'+c.edu; c['ae']=c.age+'_'+c.edu
    c['post']=(c.year>=2020).astype(float); c['t']=c.year-2017
    c['ai']=c.age.map({a:i for i,a in enumerate(AGES)})
    return c.reset_index(drop=True)

def cl_reg(c,trend=False,brk=False,weight=False):
    X=[c[['ln']],dummies(c.ye,'ye'),dummies(c.ae,'ae')]
    if trend: X.append(dummies(c.ae,'tr').mul(c.t,axis=0))
    if brk: X.append(dummies(c.ae,'bk').mul(c.post,axis=0))
    X=pd.concat(X,axis=1)
    y=c.lw.values;Xv=X.values
    if weight:
        sw=np.sqrt(c.workers.values/c.workers.mean());y=y*sw;Xv=Xv*sw[:,None]
    return ols_iv(y,Xv,c.ae.values)

c=cells()
add('C1 기본: 연도×학력, 연령×학력 고정효과','연령 9구간×학력 4',*cl_reg(c))
add('C2 + 연령×학력별 선형 추세','연령 9구간×학력 4',*cl_reg(c,trend=True))
add('C3 + 2020년 표 교체 단절','연령 9구간×학력 4',*cl_reg(c,trend=True,brk=True))
add('C4 C2를 근로자 수로 가중','연령 9구간×학력 4',*cl_reg(c,trend=True,weight=True))
ch=cells(hourly=True)
add('C5 C2를 시간당 임금·총시간으로','연령 9구간×학력 4',*cl_reg(ch,trend=True))
cm=cells(sex='남')
add('C6 C2를 남성만','연령 9구간×학력 4',*cl_reg(cm,trend=True))

# IV: lagged cohort size: same cohort 5 yrs earlier = age index-1, year-5
lag=c[['ai','edu','year','ln']].copy();lag['ai']+=1;lag['year']+=5;lag=lag.rename(columns={'ln':'zlag'})
ci=c.merge(lag,on=['ai','edu','year']).reset_index(drop=True)
ci=ci[ci.ai>=2].reset_index(drop=True)   # 30-34 이상 (학력 이동이 끝난 뒤)
for trend,nm in [(False,'C7 IV: 5년 전 같은 출생 집단 크기 (C1 고정효과)'),(True,'C8 IV + 연령×학력 추세')]:
    W=[dummies(ci.ye,'ye'),dummies(ci.ae,'ae')]
    if trend: W.append(dummies(ci.ae,'tr').mul(ci.t,axis=0))
    W=pd.concat(W,axis=1)
    X=pd.concat([ci[['ln']],W],axis=1).values;Z=pd.concat([ci[['zlag']],W],axis=1).values
    # first-stage F (partial)
    def resid(v,M): return v-M@np.linalg.lstsq(M,v,rcond=None)[0]
    zr=resid(ci.zlag.values,W.values);xr=resid(ci.ln.values,W.values)
    pi=(zr@xr)/(zr@zr);er=xr-pi*zr
    # cluster F
    num=0;den=0
    meat=sum((zr[ci.ae.values==g]@er[ci.ae.values==g])**2 for g in ci.ae.unique())
    F=pi**2/(meat/(zr@zr)**2)
    add(nm,'연령 30세 이상 7구간×학력 4',*ols_iv(ci.lw.values,X,ci.ae.values,Z=Z),note=f'1단계 F={F:.1f}, 1단계 계수 {pi:.2f}')

# ---------- two-group (model definition) ----------
def two(sex='전체',by_edu=False):
    a=w[(w.sex==sex)&(w.age!='전체')].copy()
    a=a[a.edu.isin(EDU)] if by_edu else a[a.edu=='전학력']
    a['old']=a.age.isin(OLD);a['bill']=a.workers*a.wage_month_krw1000
    g=a.groupby(['edu','year','old'])[['bill','workers']].sum().reset_index()
    g['wg']=g.bill/g.workers
    p=g.pivot_table(index=['edu','year'],columns='old',values=['wg','workers'])
    o=pd.DataFrame({'y':np.log(p['wg'][True]/p['wg'][False]),'x':np.log(p['workers'][True]/p['workers'][False])}).reset_index()
    o['t']=o.year-2017;o['post']=(o.year>=2020).astype(float)
    return o
o=two()
for nm,cols in [('A1 집계: 추세 없음',[]),('A2 집계: + 선형 추세',['t']),('A3 집계: + 추세 + 2020 단절',['t','post'])]:
    X=np.column_stack([o.x]+[o[c] for c in cols]+[np.ones(len(o))])
    b,sec,seh,n,G=ols_iv(o.y.values,X,o.year.values)  # year clusters = HC
    add(nm,'55세 이상 vs 미만 (모형 정의)',b,seh,seh,n,n,note='시계열 17개, HC1 표준오차')
ob=two(by_edu=True)
X=pd.concat([ob[['x']],dummies(ob.year.astype(str),'y'),dummies(ob.edu,'e')],axis=1).values
add('B1 학력별: 연도·학력 고정효과','55세 이상 vs 미만 × 학력 4',*ols_iv(ob.y.values,X,ob.edu.values))
X=pd.concat([ob[['x']],dummies(ob.year.astype(str),'y'),dummies(ob.edu,'e'),dummies(ob.edu,'tr').mul(ob.t,axis=0)],axis=1).values
r=ols_iv(ob.y.values,X,ob.edu.values)
add('B2 + 학력별 추세','55세 이상 vs 미만 × 학력 4',r[0],r[2],r[2],r[3],r[4],note='군집 4개뿐이라 HC1 표준오차')
# fix B1 too: few clusters -> use HC1
res[-2]['se_cluster']=res[-2]['se_hc1'];res[-2]['note']='군집 4개뿐이라 HC1 표준오차'
e,lo,hi=eps_txt(res[-2]['beta'],res[-2]['se_hc1']);res[-2].update(eps=e,eps_lo=lo,eps_hi=hi)

R=pd.DataFrame(res);pd.set_option('display.width',250);pd.set_option('display.max_colwidth',40)
print(R[['spec','beta','se_cluster','se_hc1','n','clusters','eps','eps_lo','eps_hi','note']].round(3).to_string())
R.to_csv('eps_estimates.csv',index=False,encoding='utf-8-sig')

# ---------- composition: education upgrading among old ----------
a=w[(w.sex=='전체')&w.edu.isin(EDU)&(w.age!='전체')].copy()
a['old']=a.age.isin(OLD);a['bill']=a.workers*a.wage_month_krw1000
g=a.groupby(['year','old','edu'])[['bill','workers']].sum().reset_index();g['wg']=g.bill/g.workers
g['sh']=g.workers/g.groupby(['year','old']).workers.transform('sum')
comp=[]
for y in sorted(g.year.unique()):
    row={'year':y}
    for old in [True,False]:
        cur=g[(g.year==y)&(g.old==old)].set_index('edu');base=g[(g.year==2009)&(g.old==old)].set_index('edu')
        row[('act',old)]=(cur.sh*cur.wg).sum();row[('fix',old)]=(base.sh*cur.wg).sum()
    comp.append(dict(year=y,actual_ratio=row[('act',True)]/row[('act',False)],fixed2009_edu_ratio=row[('fix',True)]/row[('fix',False)]))
comp=pd.DataFrame(comp);comp['composition_lp']=100*np.log(comp.actual_ratio/comp.fixed2009_edu_ratio)
print(comp.round(3).to_string())
sh=g[g.year.isin([2009,2025])].pivot_table(index=['old','edu'],columns='year',values='sh');print(sh.round(3))
comp.to_csv('older_relative_wage_edu_composition_2009_2025.csv',index=False,encoding='utf-8-sig')
