"""Run from project root with the v02 reconstruction output directory as argument."""
import os
from pathlib import Path
import sys,csv
import numpy as np
import uproot, awkward as ak
from scipy.special import ndtr
from scipy.stats import chi2
import matplotlib.pyplot as plt
sys.path.insert(0,'code/analysis/reco')
from energy_fit import core
from pi0_clusters import CELL_INDEX as C,find_pairs
from pi0_mass import mass
from reconstruct import direction
out=Path(__file__).resolve().parent
cache=Path(sys.argv[1])
p=dict(np.load(cache/'pi0.npz'))
a=dict(np.load(cache/'pi0_masses.npz'))
s=dict(np.load(cache/'single.npz'))
for k in ('file_name','event_id','run_id'):
    np.testing.assert_array_equal(p[k],a[k])
base=Path(os.environ.get('CALO_DATA', 'code/output/calo-reco-20261215-v02_G4_POLYSTYRENE'))
rows=[r for r in csv.DictReader(open(base/'manifest.csv')) if r['particle']=='pi0']
assert len(rows)==50
lead=np.zeros((len(p['event_id']),2))
for r in rows:
    ind=p['file_name']==r['file']
    with (base/'root'/r['file']).open('rb') as f,uproot.open(f,use_threads=False) as file:
        ev=file['events'].arrays(filter_name=['GEN_*','event_id','run_id','RAW_Converter_Energy','RAW_Absorber_Energy'])
    lead[ind]=np.stack([ev.RAW_Converter_Energy.to_numpy(),ev.RAW_Absorber_Energy.to_numpy()],1)
    assert len(ev)==ind.sum()==200 and ak.all(ev.GEN_pdgid==111) and ak.all(ev.GEN_decay_pdgid==22)
    assert ak.all(ak.num(ev.GEN_decay_pdgid)==2)
    for k in ('event_id','run_id'):
        np.testing.assert_array_equal(ev[k].to_numpy(),p[k][ind])
    for i,k in enumerate('xyz'):
        np.testing.assert_allclose(ev['GEN_'+k+'_init'].to_numpy(),[0,0,-5000][i])
        np.testing.assert_array_equal(ev['GEN_decay_p'+k].to_numpy(),p['true_p'][ind,:,i])
    np.testing.assert_array_equal(ev.GEN_decay_E.to_numpy(),p['true_energy'][ind])
v=p['true_p']
impact=5000*v[:,:,:2]/v[:,:,2:]
inside=(v[:,:,2]>0)&(abs(impact)<202).all(2)
np.testing.assert_array_equal(inside,p['inside'])
u=a['valid_all']
assert np.array_equal(u,(p['raw_GeV']>=.1).all(1))
d=np.linalg.norm(p['xy_mm'][:,:,None]-impact[:,None],axis=-1)
straight=np.maximum(d[:,0,0],d[:,1,1])
swap=np.maximum(d[:,0,1],d[:,1,0])
match=u&inside.all(1)&(np.minimum(straight,swap)<40.4)
np.testing.assert_array_equal(match,a['matched'])
print('0/1/2 photons inside, all and selected',np.bincount(inside.sum(1)),np.bincount(inside[u].sum(1)),match.sum())
m=a['mass_separate_MeV'][u]
j=a['mass_joint_MeV'][u]
E=a['energy_separate_GeV'][u]
J=a['energy_joint_GeV'][u]
xy=a['xy_separate_mm'][u]
alt=mass(J*1000,direction(xy))
fig,axes=plt.subplots(2,3,figsize=(12,4.8),height_ratios=[3,1],layout='constrained')
for i,(label,x) in enumerate(zip(['Raw centroid','Calibrated position','Joint calibration'],[a['mass_energy_only_MeV'][u],m,j])):
    q,med,z=np.percentile(x,[16,50,84])
    lo,hi=med+np.array([-1,1])*1.25*(z-q)
    mu,sig,n=core(x)
    bins=np.linspace(lo,hi,25)
    y=np.histogram(x,bins)[0]
    pr=np.diff(ndtr((bins-mu)/sig))
    pred=n*pr/pr.sum()
    assert y.sum()==n
    print(label,'window',lo,hi,'N, mu, sigma, low, high',n,mu,sig,(x<lo).sum(),(x>hi).sum(),'Pearson',sum((y-pred)**2/pred),len(y)-3)
    ax,b=axes[:,i]
    for panel in (ax,b):
        panel.spines[['top','right']].set_visible(False)
        panel.set_xlim(94,176)
        for boundary in (lo,hi):panel.axvline(boundary,color='#80939e',ls=':',lw=1)
    ax.stairs(np.histogram(x,lo+np.arange(-40,67)*(hi-lo)/24)[0],lo+np.arange(-40,67)*(hi-lo)/24,fill=True,color='#cce0ef')
    ax.stairs(pred,bins,color='#007c78',lw=2)
    mid=(bins[1:]+bins[:-1])/2
    errors=[y-chi2.ppf(.15865,2*y)/2,chi2.ppf(.84135,2*(y+1))/2-y]
    ax.errorbar(mid,y,yerr=errors,fmt='.',color='#183447',ms=4)
    ax.set_title(label,loc='left')
    ax.set_ylabel('Events / %.2f MeV'%(bins[1]-bins[0]))
    ax.tick_params(labelbottom=False)
    b.axhline(0,color='#007c78')
    b.errorbar(mid,y-pred,yerr=errors,fmt='.',color='#183447')
    b.set(xlabel=r'$m_{\gamma\gamma}$ [MeV]',ylabel='Data $-$ fit')
    if i==1:cut=lo; high=hi
fig.savefig(out/'mass.pdf')
fig.savefig(out/'mass.png',dpi=130)
edge=(np.abs(impact[u])>161.6).any((1,2))
soft=p['true_energy'][u].min(1)/1000
g=match[u]
low=m<cut
te=p['true_energy'][u]/1000
te=np.where((straight[u]<=swap[u])[:,None],te,te[:,::-1])
ei=np.sqrt(np.prod(E/te,axis=1))
ai=m/(134.9768*ei)
for name,k in [('all',g),('tail',low),('matched tail',g&low),('tail edge',g&low&edge),('tail inner',g&low&~edge),('peak',g&~low&(m<=high)),('energy deficient',g&(E.sum(1)<9))]:
    print(name,k.sum(),'edge,soft<2,shared',edge[k].sum(),(soft[k]<2).sum(),(p['shared_mev'][u][k]>0).sum(),'medians E sum, corrected, soft, mass, alt,joint,energy factor,angle factor',np.median(np.stack([E.sum(1),J.sum(1),soft,m,alt,j,ei,ai])[:,k],axis=1).round(4),'above cut alt/joint',sum(alt[k]>=cut),sum(j[k]>=cut),'in window joint',sum((j[k]>=cut)&(j[k]<=high)))
print('tails all, energy only, joint; new joint entries, unmatched low',sum(low),sum(alt<cut),sum(j<cut),sum((j<cut)&~low),sum(low&~g))
print('energy <9 before after, low mass with <9',sum(E.sum(1)<9),sum(J.sum(1)<9),sum(low&(E.sum(1)<9)))
print('tail matched edge vs inner totals',sum(g&edge),sum(g&~edge))
with open(Path(sys.argv[2])/'candidates.csv','w') as f:
    w=csv.writer(f)
    w.writerow('file event matched edge low m_MeV m_joint_E_MeV m_joint_MeV E_GeV joint_E_GeV soft_true_GeV energy_factor angle_factor'.split())
    w.writerows(zip(p['file_name'][u],p['event_id'][u],g,edge,low,m,alt,j,E.sum(1),J.sum(1),soft,ei,ai))
soft_idx=te.argmin(1)
def soft_value(y):
    return y[np.arange(len(y)),soft_idx]
for key,k in [('edge tail',g&low&edge),('inner tail',g&low&~edge),('matched peak',g&~low&(m<=high))]:
    print(key,'soft photon E reco/true, joint; mass below/in/above; energy dominates',np.median(soft_value(E/te)[k]),np.median(soft_value(J/te)[k]),sum(k&(j<cut)),sum(k&(j>=cut)&(j<=high)),sum(k&(j>high)),sum(k&(ei<ai)))
print('joint above fixed window, low to high, low to window',sum(j>high),sum(low&(j>high)),sum(low&(j>=cut)&(j<=high)))
print('low before -> after <9 GeV',sum((E.sum(1)<9)&(J.sum(1)<9)))
# Same overlay and peak assignment as the two-template study.
valid=(s['particle']=='gamma')&np.isin(s['total_GeV'],[1,2,5,10])&(s['split']=='test')&(abs(s['true_xy'])<202).all(1)
ids=np.flatnonzero(valid)
np.random.default_rng(42690).shuffle(ids)
ids=ids[:len(ids)//2*2].reshape(-1,2)
parts=s['plane_mev'][ids]
plane=parts.sum(1)
seed,w3,_=find_pairs(plane)
keep=(seed>=0).all(1)&((plane[:,None]*w3).sum(2)>=100).all(1)
seed,w3,plane,parts,truth=[x[keep] for x in [seed,w3,plane,parts,s['true_xy'][ids]]]
d=np.linalg.norm(((C[seed]-4.5)*[40.4,-40.4])[:,:,None]-truth[:,None],axis=-1)
flip=np.maximum(d[:,0,0],d[:,1,1])>np.maximum(d[:,0,1],d[:,1,0])
parts=np.where(flip[:,None,None],parts[:,::-1],parts)
delta=C-C[seed,None]
dist=(delta**2).sum(3)
h=np.take_along_axis(plane,seed,1)
frac=h/h.sum(1,keepdims=True)
split=np.where(dist==dist[:,::-1],frac[:,:,None],dist<dist[:,::-1])
ratios=[]
for r in (1,2):
    win=(abs(delta)<=r).all(3)
    shared=win.all(1)
    w=np.where(shared[:,None],split,win)
    np.testing.assert_allclose(w.sum(1),win.any(1))
    if r==1: np.testing.assert_allclose(w,w3)
    shared_events=(shared*plane).sum(1)>0
    target=parts*win.any(1)[:,None]
    errs=[]
    for method,weight in [('unshared windows',win),('equal',np.where(shared[:,None],.5,win)),('nearest',w)]:
        err=(weight*plane[:,None]-target).sum(2)
        errs.append((weight*plane[:,None]).sum(2))
        print(2*r+1,method,'n, shared, MAE both, peak1, sum bias',len(w),sum(shared_events),np.mean(abs(err[shared_events])),np.mean(abs(err[shared_events,0])),np.mean(err[shared_events].sum(1)))
    ratios.append([*errs,(parts*win).sum(2)])
for method,numer,denom in zip(['unshared windows','equal','nearest'],*ratios):
    isolated=ratios[0][-1]/np.maximum(ratios[1][-1],1e-20)
    mask=shared_events[:,None]&(ratios[1][-1]>0)
    print('ratio vs isolated',method,mask.sum(),abs(numer/denom-isolated)[mask].mean())
outer_seed=np.isin(C[p['seed'][u]], [0,9]).any(2)
for label,mask in [('outer seed',outer_seed),('outer centroid',(abs(p['xy_mm'][u])>161.6).any(2))]:
    switched=mass(1000*np.where(mask,J,E),direction(np.where(mask[...,None],a['xy_joint_mm'][u],xy)))
    q,med,z=np.percentile(switched,[16,50,84])
    print(label,mask.any(1).sum(),med,(z-q)/2,sum(switched<cut),sum(switched>high))
plane=p['plane_mev'][u].sum(1)
miss=plane-1000*p['raw_GeV'][u].sum(1)
invisible=10000-plane-p['spd_mev'][u].sum(1)-lead[u].sum(1)
for label,k in [('peak',g&~low&(m<=high)),('edge low',g&low&edge),('inner low',g&low&~edge),('sum <9',g&(E.sum(1)<9))]:
    print(label,'median unaccounted, outside windows, converter, absorber, SPD MeV',np.median(np.column_stack([invisible,miss,lead[u],p['spd_mev'][u].sum(1)])[k],axis=0).round(2))
for i in np.flatnonzero(g&(E.sum(1)<9)):
    print('deficit',p['file_name'][u][i][-12:],p['event_id'][u][i],*[round(x,1) for x in (E[i].sum(),m[i],miss[i],invisible[i],lead[u][i,0],p['spd_mev'][u][i].sum())])
