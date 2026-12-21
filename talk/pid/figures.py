"""Use LCG 109a with the extracted pid-analysis directory as argument."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
root=Path(sys.argv[1])
out=Path(__file__).parent
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
colors=['#26648a','#cf6720','#007c66']
names=[r'$\gamma$',r'$e^-$',r'$\pi^+$']
def data(tag):
    x=pd.read_parquet(root/tag/'events.parquet')
    return x[(x.split=='test')&(x.energy==50)]
old=data('legacy')
cdf=pd.read_csv(root/'legacy/cdf.csv')
cdf=cdf[cdf.scope=='pooled']
fig,(a,b)=plt.subplots(2,1,figsize=(6,4.7),layout='constrained',sharex=True)
for l in [0,1]:
    v=old[old.label==l].SPD
    a.hist(v,bins=np.linspace(0,10,51),weights=np.full(len(v),.1),histtype='step',color=colors[l],lw=1.8,label=names[l])
a.legend(frameon=False,ncol=2)
a.set(ylabel='Test events / bin [%]',xlim=(0,10))
b.plot(cdf.t,cdf.eff_sum,color=colors[2],lw=2)
b.set(ylabel=r'Train $\epsilon_\gamma+\epsilon_e$',xlabel='SPD threshold or deposit [MeV]')
for ax in (a,b): ax.axvline(3.1,color='#52687a',ls='--')
b.annotate('3.1 MeV',(3.1,cdf.eff_sum.max()),(4.6,1.55),arrowprops={'arrowstyle':'->'})
fig.savefig(out/'threshold.pdf')
new=data('five')
roc=pd.read_csv(root/'five/roc.csv')
fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
for l in [0,1,2]:
    sub=new[new.label==l]
    axes[0].hist(sub.C35,bins=np.linspace(0,1,101),histtype='step',weights=np.full(len(sub),.1),color=colors[l],lw=1.6,label=names[l])
    axes[1].scatter(sub.ECAL,sub.M2,s=5,color=colors[l],alpha=.32,lw=0,rasterized=True)
axes[0].set(yscale='log',xlabel=r'$E_{3\times3}/E_{5\times5}$',ylabel='Test events / bin [%]')
axes[0].legend(frameon=False,ncol=3,fontsize=10,loc='upper left')
axes[1].set(xlabel='ECAL deposit [GeV]',ylabel=r'$M_2$ [mm$^2$]',yscale='symlog')
axes[1].set_yscale('symlog',linthresh=1000)
axes[1].set_ylim(0,100000)
axes[1].set_yticks([0,1000,10000,100000],['0','1k','10k','100k'])
axes[1].plot([8.00094,8.00094,10],[1,2206.55,2206.55],ls='--',color='k')
for m,n,c in zip(['C13','C35','M2','ECAL'],['1×1 / 3×3','3×3 / 5×5',r'$M_2$','ECAL'],colors+['#774186']):
    r=roc[(roc.energy==50)&(roc.role=='test')&(roc.method==m)]
    assert len(r)
    axes[2].plot(r.pi_pass,r.em_pass,label=n,color=c,lw=2)
axes[2].legend(frameon=False,loc='lower right',fontsize=10)
axes[2].set(xlabel=r'$\pi^+$ acceptance',ylabel='EM acceptance',xlim=(0,1),ylim=(0,1.025))
fig.savefig(out/'shape.pdf')
