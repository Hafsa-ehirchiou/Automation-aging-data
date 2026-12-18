import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT='fig'; os.makedirs(OUT,exist_ok=True)
INK,MUTED,GRID,RULE='#1F2328','#5B6168','#E3E6EA','#C9CDD2';BLUE,GRAY,AMBER='#1F5FAD','#9AA0A8','#C9822B'
plt.rcParams.update({'font.family':'Noto Sans CJK KR','axes.unicode_minus':False,'font.size':9})
def style(ax,ygrid=True):
    for s in('top','right'):ax.spines[s].set_visible(False)
    for s in('left','bottom'):ax.spines[s].set_color(RULE)
    ax.tick_params(labelsize=8.5,colors=MUTED)
    if ygrid:ax.grid(axis='y',color=GRID,lw=0.6)
    ax.set_axisbelow(True)
c=pd.read_csv('older_relative_wage_edu_composition_2009_2025.csv')
fig,ax=plt.subplots(figsize=(7.0,3.1))
ax.plot(c.year,c.actual_ratio,color=BLUE,lw=2,marker='o',ms=3.5)
ax.plot(c.year,c.fixed2009_edu_ratio,color=GRAY,lw=2,ls=(0,(4,2)),marker='o',ms=3.5,mfc='white')
ax.axvline(2019.5,color=RULE,lw=0.8);ax.text(2019.6,0.865,'표 교체\n(PAYN32→42)',fontsize=7.5,color=MUTED,va='bottom')
ax.text(2025.2,c.actual_ratio.iloc[-1],'실제\n%.3f'%c.actual_ratio.iloc[-1],color=INK,fontsize=8,va='center')
ax.text(2025.2,c.fixed2009_edu_ratio.iloc[-1],'2009년 학력\n구성 고정\n%.3f'%c.fixed2009_edu_ratio.iloc[-1],color=MUTED,fontsize=8,va='center')
ax.set_xlim(2008.5,2027.3);ax.set_ylim(0.85,1.07);ax.set_xticks(range(2009,2026,2))
ax.set_ylabel('55세 이상 ÷ 55세 미만 월 임금',color=MUTED,fontsize=8.5);style(ax)
fig.savefig(f'{OUT}/f_relwage.png',dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)

R=pd.read_csv('eps_estimates.csv')
lab={'C1':'C1 기본','C2':'C2 + 셀별 추세','C3':'C3 + 2020 단절','C4':'C4 인원 가중','C5':'C5 시간당','C6':'C6 남성만','C7':'C7 IV','C8':'C8 IV + 추세','B1':'B1 55+ vs 미만, 학력별','B2':'B2 B1 + 학력별 추세','A1':'A1 집계','A2':'A2 집계 + 추세','A3':'A3 + 단절'}
R['k']=R.spec.str[:2];R=R[R.k.isin(['B1','B2','C1','C2','C3','C4','C5','C6','C7','C8','A1','A3'])]
order=['B1','B2','C1','C2','C3','C4','C5','C6','C7','C8','A1','A3'];R=R.set_index('k').loc[order].reset_index()
fig,ax=plt.subplots(figsize=(7.0,3.9));y=np.arange(len(R))[::-1]
for e,txt in[(2.5,'ε=2.5'),(5,'ε=5'),(10,'ε=10')]:
    ax.axvline(-1/e,color=AMBER,lw=1,ls=(0,(3,2)));ax.text(-1/e,len(R)-0.3,txt,color=AMBER,fontsize=8,ha='center')
ax.axvline(0,color=INK,lw=0.8);ax.text(0,len(R)-0.3,'ε=∞',color=INK,fontsize=8,ha='center')
col=[BLUE if k[0] in'BC' else GRAY for k in R.k]
ax.errorbar(R.beta,y,xerr=1.96*R.se_cluster,fmt='none',ecolor=col,elinewidth=1.6,capsize=0)
ax.scatter(R.beta,y,color=col,s=28,zorder=3,edgecolor='white',lw=1)
ax.set_yticks(y);ax.set_yticklabels([lab[k] for k in R.k],fontsize=8.3,color=INK)
ax.set_xlabel('ln(인원)에 대한 계수 β = −1/ε (점: 추정치, 막대: 95% 구간)',color=MUTED,fontsize=8.5)
ax.set_ylim(-0.7,len(R)-0.1);style(ax,ygrid=False);ax.grid(axis='x',color=GRID,lw=0.6)
ax.set_xlim(-0.45,0.55)
fig.savefig(f'{OUT}/f_coef.png',dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)
