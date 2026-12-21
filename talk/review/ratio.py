"""LCG 109a. Supply the five-energy events.parquet as argument."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path
a=pd.read_parquet(sys.argv[1])
out=Path(__file__).parent
fig,ax=plt.subplots(figsize=(5.6,3.7),layout='constrained')
for label,name,color in zip(range(3),[r'$\gamma$',r'$e^-$',r'$\pi^+$'],['#26648a','#cf6720','#007c66']):
    x=a[(a.energy==50)&(a.split=='test')&(a.label==label)].R.values*100
    assert len(x)==1000
    print(name,((x>=.7381277868360605)&(x<3.863088306349896)).sum())
    edges=np.arange(0,10.5,.25)
    ax.stairs(np.histogram(np.minimum(x,10.1),edges)[0]/10,edges,label=name,color=color,lw=1.8)
ax.set(yscale='log',ylim=(.07,105),xlabel=r'$E_{\rm PS}/E_{\rm ECAL}$ [%]',ylabel='Events per bin [%]',xticks=[0,2,4,6,8,10.125],xticklabels=['0','2','4','6','8','≥10'])
ax.spines[['right','top']].set_visible(False)
ax.axvspan(.7381277868360605,3.863088306349896,color='#5c92b0',alpha=.12)
ax.legend(frameon=False,ncol=3,loc='upper center')
fig.savefig(out/'ratio.pdf')
