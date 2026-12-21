"""Regenerate the Beamer vector plots from run_pipeline.py --output DIR."""
from pathlib import Path
import sys, json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'code/analysis/reco'))
from energy_inputs import ENERGIES
from energy_fit import core, estimate, resolution, model
from calibration import position_terms
from reconstruct import direction

data = Path(sys.argv[1])
out = here / 'fig'
out.mkdir(exist_ok=True)
fit = json.loads((data/'calibration.json').read_text())
single, pairs, mass = (np.load(data/name) for name in ('single.npz','pi0.npz','pi0_masses.npz'))
ink, blue, teal, orange = '#183447','#316886','#007C78','#C45A32'
mpl.rcParams.update({'font.size':14, 'axes.spines.top':False,'axes.spines.right':False,
    'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':ink, 'ytick.color':ink,
    'axes.edgecolor':ink, 'legend.frameon':False, 'pdf.fonttype':42, 'legend.fontsize':12})
def panel(w=6.5,h=4.35):
    fig,ax=plt.subplots(figsize=(w,h),layout='constrained')
    ax.grid(axis='y',alpha=.19)
    ax.set_axisbelow(True)
    return ax
def save(name):
    plt.savefig(out/(name+'.pdf'))
    plt.close()

# Draw the same pi0 event on the opening and reconstruction pages.
def shower(sample, i, name):
    xy=sample['plane_mev'][i].reshape(10,10)
    ax=panel(5.1,4.3)
    ax.grid(False)
    m=ax.pcolormesh(np.linspace(-202,202,11),np.linspace(202,-202,11),xy,
        cmap='Blues',norm=mpl.colors.PowerNorm(.35),edgecolors='#c9d6dc',linewidth=.55)
    ax.figure.colorbar(m,ax=ax,shrink=.85,label='PS + ECAL [MeV]',ticks=[0,5,50,200,400,600] if xy.max()>600 else None)
    ax.set(aspect='equal',xlabel='x [mm]',ylabel='y [mm]',xticks=[-200,-100,0,100,200],yticks=[-200,-100,0,100,200])
    for j,seed in enumerate(np.atleast_1d(sample['seed'][i])):
        x,y=40.4*(seed%10-4.5),40.4*(4.5-seed//10)
        ax.add_patch(Rectangle((x-60.6,y-60.6),121.2,121.2,fill=False,ec=orange,lw=2))
    ax.scatter(*sample['xy_mm'][i].T,marker='+',color='#ffb545',s=165,lw=2.5)
    save(name)
i=50
assert pairs['event_id'][i]==50 and pairs['file_name'][i].endswith('part000.root')
shower(pairs,i,'pair')
u=direction(mass['xy_separate_mm'][i])
print('opening mrad',1000*np.arccos(u[0]@u[1]), 'mass',mass['mass_separate_MeV'][i])
narrow=(single['particle']=='gamma')&(single['beam']=='uniform_cone')&(single['raw_GeV']>0)
test=single['split']=='test'
one=np.flatnonzero(narrow&test&(single['total_GeV']==10))[0]
shower(single,one,'single')
print('single',one,[(k,single[k][one]) for k in ['file_name','event_id','raw_GeV','xy_mm','seed']])

e=np.array(ENERGIES)
groups=[narrow&(single['total_GeV']==v) for v in e]
raw=single['raw_GeV']
train=np.array([core(raw[g&~test]) for g in groups])
ax=panel()
xp=np.linspace(0,51)
ax.plot(xp,np.polyval(fit['energy_scale'],xp),color=teal,lw=2)
ax.errorbar(train[:,0],e,xerr=train[:,1]/np.sqrt(train[:,2]),fmt='o',c=ink,ms=7)
ax.set(xlabel='Raw peak [GeV]',ylabel='Photon energy [GeV]',xlim=(-1,52),ylim=(-6,315))
inset=ax.inset_axes([.13,.51,.34,.43])
inset.plot(xp[:4],np.polyval(fit['energy_scale'],xp[:4]),color=teal)
inset.scatter(train[:4,0],e[:4],c=ink)
inset.set(xlim=(0,1.9),ylim=(0,11),xticks=[0,1],yticks=[0,5,10])
inset.tick_params(labelsize=11)
save('scale')
rng=np.random.default_rng(42690)
fits=[estimate(np.polyval(fit['energy_scale'],raw[g&test]),rng,200) for g in groups]
rep=np.array([f[3] for f in fits])
err=(rep[:,:,1]/rep[:,:,0]).std(axis=1,ddof=1)
r=np.array([f[1]/f[0] for f in fits])
pars=resolution(e,r,err)
x=np.geomspace(1,300,300)
ax=panel()
ax.plot(x,100*model(x,pars**2),lw=2.4,c=teal,label='Resolution fit')
ax.errorbar(e,100*r,yerr=100*err,fmt='o',color=ink,capsize=3,label='Held-out photons')
ax.set(xlabel='Photon energy [GeV]',ylabel=r'$\sigma/\mu$ [%]',xscale='log',ylim=(0,11))
ax.set_xticks([1,2,5,10,50,100,300],['1','2','5','10','50','100','300'])
ax.legend()
save('resolution')
np.savetxt(out/'energy.csv',np.column_stack([e,train, [f[0] for f in fits],r,err]),delimiter=',',
    header='GeV,train_mu_GeV,train_sigma_GeV,train_kept,test_mu_GeV,test_resolution,test_resolution_se',comments='')
print('energy',pars,train[3])

wide=(single['particle']=='gamma')&(single['beam']=='wideCone60mrad')&test
wide &= (abs(single['true_xy'])<=202).all(1)&(raw>0)
t=single['true_xy'][wide].ravel()
c=single['xy_mm'][wide].ravel()
cal=position_terms(c)@fit['position_separate']
ax=panel()
ax.scatter(t,c,s=6,alpha=.42,c=blue,edgecolors='none')
ax.plot([-202,202],[-202,202],ls='--',c=orange,lw=1.5)
for v in [-181.8,181.8]: ax.axhline(v,ls=':',color=ink)
ax.set(xlabel='True front-face coordinate [mm]',ylabel='Raw centroid [mm]',xlim=(-208,208),ylim=(-208,208))
save('raw')
ax=panel()
x=np.linspace(-181.8,181.8,1600)
ax.scatter(c,t-c,c=blue,alpha=.22,s=7,edgecolors='none',label='Held-out photons')
ax.plot(x,position_terms(x)@fit['position_separate']-x,color=orange,label='Fitted correction',lw=2.3)
ax.set(xlabel='Raw centroid [mm]',ylabel='Front face − centroid [mm]',xlim=(-190,190))
ax.legend(loc='upper center',ncols=2)
save('correction')
ax=panel()
for a,color,label in [(c,blue,'Raw'),(cal,teal,'Calibrated')]:
    ax.hist(a-t,bins=np.arange(-36,37,1),label=label,color=color,histtype='step',lw=2.3)
    print('position',np.sqrt(np.mean((a-t)**2)),np.count_nonzero(abs(a-t)>36))
ax.set(xlabel='Reconstructed − true [mm]',ylabel='Coordinates / mm')
ax.legend()
save('residual')
ax=panel()
bins=np.arange(0,201,1.5)
totals=[]
for key,color,label in [('energy_only',blue,'Raw centroids'),('separate',teal,'Calibrated positions')]:
    values=mass['mass_'+key+'_MeV'][mass['valid_all']]
    n,_=np.histogram(values,bins)
    assert n.sum()==8253
    totals.append(n)
    ax.stairs(n,bins,color=color,label=label,linewidth=2.1)
ax.axvline(134.9768,color=orange,ls='--',lw=1.5,label=r'$m_{\pi^0}$')
ax.set(xlim=(39,178),xlabel=r'$m_{\gamma\gamma}$ [MeV]',ylabel='Candidates / 1.5 MeV')
ax.legend(loc='upper left')
save('mass')
np.savetxt(out/'mass.csv',np.column_stack([bins[:-1],bins[1:],*totals]),delimiter=',',
    header='low_MeV,high_MeV,raw_direction,separate',comments='',fmt='%g')

# Refit nested position maps on the same wide training photons.
from scipy.optimize import least_squares
train_wide=(single['particle']=='gamma')&(single['beam']=='wideCone60mrad')&~test
train_wide &= (abs(single['true_xy'])<=202).all(1)&(raw>0)
design=position_terms(single['xy_mm'][train_wide]).reshape(-1,6)
target=single['true_xy'][train_wide].ravel()
with (out/'position_models.csv').open('w') as stream:
    print('terms,rmse_all_mm,rmse_interior_mm,rmse_outer_mm',file=stream)
    for k in (0,1,3,6):
        if k:
            coef=least_squares(lambda b:(design[:,:k]@b-target)/3,np.zeros(k),loss='soft_l1').x
            pred=position_terms(c)[:,:k]@coef
        else:
            pred=c
        outer=(abs(single['true_xy'][wide])>161.6).any(1).repeat(2)
        print(k,*(np.sqrt(np.mean((pred[use]-t[use])**2)) for use in
                  (np.ones(len(t),bool),~outer,outer)),file=stream,sep=',')
