"""Run from the v02 project root with talk/env.sh. All deposits in MeV."""
from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path('code/analysis/reco').resolve()))
from pi0_clusters import CELL_INDEX as C, PITCH, HALF, find_pairs
from tower_inputs import cluster_observables
from pi0_mass import mass, estimate
from reconstruct import evaluate, direction

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cache = Path(sys.argv[1])
model = json.loads((cache/'calibration.json').read_text())
s = dict(np.load(cache/'single.npz'))
p = dict(np.load(cache/'pi0.npz'))
xy = (C - 4.5) * [PITCH, -PITCH]
edge = np.isin(C, [0,9])
delta = C[None] - C[:,None]
radius = abs(delta).max(-1)
offset = (delta+2) @ [1,5]
rows, audit = [], []

def write(name, records):
    with (out/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

def descriptor(seed, raw, center):
    return np.column_stack(((center-xy[seed])/PITCH, 0.12*np.log(raw),
                            0.3*np.sign(C[seed]-4.5)*edge[seed]))

gamma = (s['particle']=='gamma') & np.isin(s['total_GeV'], [1,2,5,10])
train = gamma & (s['split']=='train') & (s['seed']>=0)
test = gamma & (s['split']=='test')
assert not set(s['file_name'][train]) & set(s['file_name'][test])
seed = s['seed'][train]
tree = cKDTree(descriptor(seed,s['raw_GeV'][train],s['xy_mm'][train]))
bank = np.zeros((len(seed),25))
i,j = np.nonzero(radius[seed]<=2)
bank[i,offset[seed[i],j]] = s['plane_mev'][train][i,j]
bank /= bank.sum(1,keepdims=True)
print('training events',len(seed))

def fit(plane, seeds, base, prefix):
    # Compute templates in local coordinates, clip to the detector and union.
    union = base.sum(1)>0
    features = cluster_observables(base*plane[:,None],xy,edge)
    t = np.zeros_like(base)
    for k in range(2):
        z = seeds[:,k]
        query = descriptor(z,features['raw_GeV'][:,k],features['xy_mm'][:,k])
        _,idx = tree.query(query,k=32)
        profiles = bank[idx].mean(1)
        i,j = np.nonzero((radius[z]<=2)&union)
        t[i,k,j] = profiles[i,offset[z[i],j]]
    t /= t.sum(2,keepdims=True)
    gram = t @ t.transpose(0,2,1)
    rhs = (t*plane[:,None]).sum(-1)
    valid = np.linalg.det(gram)>1e-12
    amp = np.zeros_like(rhs)
    amp[valid] = np.linalg.solve(gram[valid],rhs[valid,:,None])[:,:,0]
    # Positive templates and observations allow at most one negative coefficient.
    for k in (0,1):
        mask = valid & (amp[:,k]<=0)
        amp[mask,k] = 0
        amp[mask,1-k] = rhs[mask,1-k]/gram[mask,1-k,1-k]
    good = valid & (amp>0).all(1)
    pred = t * amp[:,:,None]
    total = pred.sum(1)
    use = (total>0)&good[:,None]
    weights = np.divide(pred,total[:,None],out=base.copy(),where=use[:,None])
    np.testing.assert_allclose(weights.sum(1),union,rtol=0,atol=1e-12)
    diff = (weights*plane[:,None]).sum(1)-plane*union
    assert np.all(weights>=0) and np.max(abs(diff))<1e-9
    print(prefix,'max cell and event differences',abs(diff).max(),abs(diff.sum(1)).max())
    assert abs(diff.sum(1)).max()<1e-9
    return weights, pred, good, valid, (union & (plane>0) & (total==0)).sum(1)

def example(name, row, obs, pred, mask):
    idx = np.flatnonzero(mask)
    y = obs[idx]
    a,b = pred[:,idx]
    residual = y-a-b
    np.savetxt(out/(name+'.csv'), np.c_[idx,y,a,b,a+b,residual], delimiter=',',
               header='cell,observed_MeV,A_MeV,B_MeV,total_MeV,residual_MeV',comments='')
    fig,(ax,bot) = plt.subplots(2,1,figsize=(8,4.6),sharex=True,
                                gridspec_kw={'height_ratios':[2.4,1]},layout='constrained')
    x = np.arange(len(y))
    ax.bar(x,a,color='#3569a0',label='Template A')
    ax.bar(x,b,bottom=a,color='#eea44b',label='Template B')
    ax.scatter(x,a+b,marker='_',s=140,color='#a92949',label='Sum')
    ax.scatter(x,y,s=21,facecolor='white',edgecolor='black',label='Observed')
    ax.set_ylabel('PS + ECAL (MeV)')
    ax.set_title(f'{name}  ·  event index {row}',loc='left')
    ax.legend(ncol=4,frameon=False,loc='upper center')
    ax.set_ylim(0,max(y.max(),(a+b).max())*1.32)
    bot.axhline(0,color='grey',lw=1)
    bot.scatter(x,residual,color='#243c59',s=18)
    bot.set_ylabel('Obs. − sum\n(MeV)')
    bot.set_xticks(x,idx)
    bot.set_xlabel('Tower ID in the two-window union')
    for fmt in ['png','pdf']:
        fig.savefig(out/(name+'.'+fmt),dpi=160)
    plt.close(fig)

def study(name,plane,truth=None,components=None,inside=None):
    seeds,base,shared = find_pairs(plane)
    pair = (seeds>=0).all(1)
    ids = np.flatnonzero(pair)
    plane,seeds,base,shared = (v[pair] for v in [plane,seeds,base,shared])
    temp,pred,good,valid,zero = fit(plane,seeds,base,name)
    union = base.sum(1)>0
    r = radius[seeds]
    w5 = (r<=2).all(1)
    shared3 = (shared*plane).sum(1)
    shared5 = (w5*plane).sum(1)
    e3,e5 = [(plane*(r<=n).any(1)).sum(1) for n in [1,2]]
    fixed = (base*plane[:,None]).sum(2).min(1)>=100
    if name=='pi0':
        np.testing.assert_array_equal(fixed,p['selected'][pair])
        np.testing.assert_allclose(shared3,p['shared_mev'][pair])
        assert fixed.sum()==8253 and ((shared3>0)&fixed).sum()==315
    for label,mask in [('two_peaks',np.ones_like(fixed)),('baseline100',fixed)]:
        audit.append(dict(sample=name,set=label,generated=len(pair),missing_pair=(~pair).sum(),
                          count=mask.sum(),geom3=shared[mask].any(1).sum(),positive3=(shared3[mask]>0).sum(),
                          geom5=w5[mask].any(1).sum(),positive5=(shared5[mask]>0).sum(),
                          mean_union3_over5=(e3/e5)[mask].mean(),mean_extra_MeV=(e5-e3)[mask].mean(),
                          singular=(~valid&mask).sum(),boundary=(valid&~good&mask).sum(),
                          zero_prediction_cells=zero[mask&good].sum()))
    if truth is not None:
        truth = truth[pair]
        inside = inside[pair]
        if components is not None:
            components = components[pair]
        ex = np.flatnonzero(fixed&good&(shared3>0))[0]
        example(name,ids[ex],plane[ex],pred[ex],union[ex])
        print(name,'example',ids[ex],pred[ex].sum(1))
    d = np.linalg.norm(C[seeds[:,0]]-C[seeds[:,1]],axis=1)
    raw = (base*plane[:,None]).sum(2)
    asym = abs(raw[:,0]-raw[:,1])/raw.sum(1)
    border = edge[seeds].any((1,2))
    strata = dict(all=np.ones_like(fixed),distance_lt3=d<3,distance_ge3=d>=3,
                  asym_lt05=asym<0.5,asym_ge05=asym>=0.5,edge=border,interior=~border,
                  no_share=shared3==0,positive=shared3>0,
                  small_share=(shared3>0)&(shared3/e3<0.05),large_share=shared3/e3>=0.05)
    dump = dict(index=ids,seed=seeds,amplitudes_MeV=pred.sum(2),positive_fit=good,
                shared3_MeV=shared3,shared5_MeV=shared5,ratio=e3/e5)
    for method,weights in [('base',base),('template',temp)]:
        dep = weights*plane[:,None]
        data = cluster_observables(dep,xy,edge)
        minimum = data['raw_GeV'].min(1)*1000
        dump[method+'_minimum']=minimum
        if truth is not None:
            reco = data['xy_mm']
            dist = np.linalg.norm(reco[:,:,None]-truth[:,None],axis=-1)
            same = np.maximum(dist[:,0,0],dist[:,1,1])
            swap = np.maximum(dist[:,0,1],dist[:,1,0])
            match = inside & (np.minimum(same,swap)<PITCH)
            err = reco-np.where((same<=swap)[:,None,None],truth,truth[:,::-1])
            dump[method+'_match']=match
            if components is None:
                energy,pos = evaluate(model,data,np.ones_like(fixed))['separate']
                masses = mass(energy*1000,direction(pos))
                dump[method+'_mass']=masses
            else:
                # Freeze source labeling by comparing seed distances, before assignment.
                dist = np.linalg.norm(xy[seeds][:,:,None]-truth[:,None],axis=-1)
                flip = np.maximum(dist[:,0,0],dist[:,1,1])>np.maximum(dist[:,0,1],dist[:,1,0])
                ref = np.where(flip[:,None],components[:,1],components[:,0])*union
                bias = (dep[:,0]-ref).sum(1)
                l1 = abs(dep[:,0]-ref).sum(1)
        for threshold in ('fixed',50,100,150):
            selected = fixed if threshold=='fixed' else minimum>=threshold
            for group,g in strata.items():
                m = selected&g
                row = dict(sample=name,method=method,threshold=threshold,group=group,
                           peaks=g.sum(),n=m.sum(),fit_fallback=(m&~good).sum() if method=='template' else 0,
                           inside_pairs='',matched='',axis_rmse_mm='',median_MeV='',w68_MeV='',
                           seed1_bias_MeV='',seed1_mae_MeV='',cell_L1_MeV='')
                if truth is not None:
                    row.update(inside_pairs=(inside&g).sum(),matched=(match&m).sum())
                    if (inside&m).any():
                        row.update(axis_rmse_mm=np.sqrt(np.mean(err[inside&m]**2)))
                    if m.any() and components is None:
                        row['median_MeV'],row['w68_MeV']=estimate(masses[m])
                    if m.any() and components is not None:
                        row.update(seed1_bias_MeV=bias[m].mean(),seed1_mae_MeV=abs(bias[m]).mean(),
                                   cell_L1_MeV=l1[m].mean())
                rows.append(row)
    np.savez_compressed(out/(name+'.npz'),**dump)

control = test & (s['beam']=='uniform_cone') & (s['total_GeV']==10)
assert control.sum()==1000
study('single',s['plane_mev'][control])
idx = np.flatnonzero(test & (abs(s['true_xy'])<HALF).all(1))
np.random.default_rng(42690).shuffle(idx)
idx = idx[:len(idx)//2*2].reshape(-1,2)
np.savetxt(out/'overlay_rows.csv',idx,delimiter=',',fmt='%d',header='single_index_A,single_index_B',comments='')
components = s['plane_mev'][idx]
study('overlay',components.sum(1),s['true_xy'][idx],components,np.ones(len(idx),bool))
study('pi0',p['plane_mev'],p['true_xy'],inside=p['inside'].all(1))
write('overlap.csv',audit)
write('comparison.csv',rows)
for sample,key,expected in [('single','n',[3,1,0]),('pi0','matched',[8337,8251,7968])]:
    assert [v[key] for v in rows if v['sample']==sample and v['method']=='base'
            and v['group']=='all' and v['threshold']!='fixed']==expected

# Event-paired bootstrap, fixed trained models and fixed baseline selection.
data = np.load(out/'pi0.npz')
rng = np.random.default_rng(42690)
stats = []
for label,mask in [('all',data['base_minimum']>=100),
                   ('positive',(data['base_minimum']>=100)&(data['shared3_MeV']>0))]:
    pair = np.stack([data[k+'_mass'][mask] for k in ['base','template']])
    draws = []
    for i in range(500):
        a,b = estimate(pair[:,rng.integers(0,pair.shape[1],pair.shape[1])])
        draws.append(b-a)
    assert np.isfinite(draws).all()
    print(label,'paired SE',np.std(draws,axis=0,ddof=1))
    stats.extend(dict(group=label,draw=i,delta_median_MeV=x,delta_width_MeV=y)
                 for i,(x,y) in enumerate(draws))
write('bootstrap.csv',stats)
