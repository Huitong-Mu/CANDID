#!/usr/bin/env python3
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(k,'2')
os.environ.setdefault('NUMBA_THREADING_LAYER','workqueue')
from pathlib import Path
import argparse, gc, json, pickle, resource, sys, time
import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import pairwise_distances
ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve()
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from candid import learn_background_space
from candid.sinkhorn_knopp import SinkhornKnopp
P=argparse.ArgumentParser();P.add_argument('--pilot',action='store_true');P.add_argument('--cpu',action='store_true');args=P.parse_args()
out=ROOT/('step5/pilot' if args.pilot else 'step5/full');out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
if args.cpu:
    assert not torch.cuda.is_available()
else:
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.65)
split=pickle.load(open(ROOT/'data/processed/replogle_k562_essential/splits/replogle_k562_essential_simulation_1_0.75.pkl','rb'))
trainset=set(split['train']); assert 'ctrl' in trainset
full=ad.read_h5ad(ROOT/'data/processed/replogle_k562_essential/perturb_processed.h5ad')
labels=full.obs['condition'].astype(str)
counts=labels[labels.isin(trainset) & (labels!='ctrl')].value_counts().sort_values()
selected=[counts.index[0],counts.index[len(counts)//2],counts.index[-1]] if args.pilot else counts.index.tolist()
selected_set=set(selected)|{'ctrl'}
data=full[labels.isin(selected_set)].copy();del full,labels;gc.collect()
data.uns.clear(); data.obsm.clear();data.varm.clear();data.layers.clear()
data.obs['condition']=data.obs['condition'].astype(str).astype('category')
data.obs['candid_label']=[v[:-5] if v.endswith('+ctrl') else v for v in data.obs['condition'].astype(str)]
assert data.obs_names.is_unique
print(json.dumps({'pilot':args.pilot,'shape':list(data.shape),'conditions':len(selected),'control':int((data.obs.condition=='ctrl').sum()),'condition_counts':{x:int(counts[x]) for x in selected} if args.pilot else None}),flush=True)
order_path=out/'training_cell_order.tsv'
if order_path.exists():
    previous=pd.read_csv(order_path,sep='\t',dtype=str)
    assert previous.cell_id.tolist()==data.obs_names.astype(str).tolist()
    assert previous.condition.tolist()==data.obs.condition.astype(str).tolist()
else:
    data.obs[['condition']].to_csv(order_path,sep='\t',index_label='cell_id')
latpath=out/'background.npy'
if not latpath.exists() or not (out/'background_done.json').exists():
    start=time.monotonic()
    latent,model=learn_background_space(adata=data,obs_label='candid_label',ref_label='ctrl',expr_label=selected[0][:-5],output_path=latpath,covariate_keys=[],batch_key=None,scale_input=True,latent_dim=20,max_epochs=2 if args.pilot else 200,batch_size=1024,seed=42,scale_max_value=10.0,trainer_params={'lr':1e-4,'adv_lr':2e-4,'reg_adv':30.0,'n_epochs_kl_warmup':100},model_save_path=out/'background_model')
    del model;gc.collect()
    (out/'background_done.json').write_text(json.dumps({'seconds':time.monotonic()-start,'shape':list(latent.shape),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_gpu_bytes':torch.cuda.max_memory_reserved() if not args.cpu else 0,'device':'cpu' if args.cpu else 'cuda'},indent=2))
else: latent=np.load(latpath)
assert latent.shape==(data.n_obs,20) and np.isfinite(latent).all()
labels=data.obs['condition'].astype(str).to_numpy();ids=data.obs_names.to_numpy(); ctrl=np.flatnonzero(labels=='ctrl'); cf_ref=latent[ctrl]
if args.pilot:
    from candid import estimate_treatment_effects
    probe_targets=np.flatnonzero(labels==selected[1])[:8];probe_ctrl=ctrl[:32]
    probe=np.concatenate([probe_ctrl,probe_targets]);task=data[probe].copy()
    _,official,_,_=estimate_treatment_effects(task,latent[probe],obs_label='condition',ref_label='ctrl',expr_label=selected[1],smoothness=.05,eps=.1,preweight_label=None,expression_transform='raw',distance_metric='sqeuclidean')
    d=pairwise_distances(latent[probe_targets],latent[probe_ctrl],metric='sqeuclidean');m=float(np.median(d));m=m if m>0 and np.isfinite(m) else 1e-5
    a=np.nan_to_num(np.exp(-(d/m)/.05),nan=0.,posinf=1.,neginf=0.)
    if np.all(a<1e-12):a=np.exp(-(d/m))
    a=np.maximum(a,1e-20)
    probe_solver=SinkhornKnopp(setr=np.ones((len(probe_targets),1))/len(probe_targets),setc=np.ones((len(probe_ctrl),1))/len(probe_ctrl),epsilon=.1)
    reproduced=probe_solver.fit(a)
    assert np.allclose(official,reproduced,rtol=1e-12,atol=1e-15)
    (out/'ot_equivalence.json').write_text(json.dumps({'official_transport_shape':list(official.shape),'max_abs_difference':float(np.max(np.abs(official-reproduced))),'argmax_equal':bool(np.array_equal(np.argmax(official,axis=1),np.argmax(reproduced,axis=1)))},indent=2))
    del task,official,reproduced,a,d;gc.collect()
parts=out/'pairs';parts.mkdir(exist_ok=True)
for n,label in enumerate(selected,1):
    import hashlib
    path=parts/(hashlib.sha256(label.encode()).hexdigest()[:20]+'.tsv')
    if path.exists(): continue
    t=time.monotonic();target=np.flatnonzero(labels==label)
    distance=pairwise_distances(latent[target],cf_ref,metric='sqeuclidean')
    median=float(np.median(distance));median=median if median>0 and np.isfinite(median) else 1e-5
    affinity=np.exp(-(distance/median)/.05);affinity=np.nan_to_num(affinity,nan=0.,posinf=1.,neginf=0.)
    if np.all(affinity<1e-12):affinity=np.exp(-(distance/median))
    affinity=np.maximum(affinity,1e-20)
    solver=SinkhornKnopp(setr=np.ones((len(target),1))/len(target),setc=np.ones((len(ctrl),1))/len(ctrl),epsilon=.1)
    transport=np.asarray(solver.fit(affinity),dtype=np.float64)
    weights=transport/(transport.sum(axis=1,keepdims=True)+1e-12)
    chosen=np.argmax(weights,axis=1);maxw=weights[np.arange(len(target)),chosen]
    assert np.isfinite(maxw).all() and (maxw>0).all()
    rows=pd.DataFrame({'perturbed_cell_id':ids[target],'control_cell_id':ids[ctrl[chosen]],'condition':label,'max_coupling_weight':transport[np.arange(len(target)),chosen],'max_row_normalized_weight':maxw})
    tmp=path.with_suffix('.tmp');rows.to_csv(tmp,sep='\t',index=False);os.replace(tmp,path)
    print(json.dumps({'completed':n,'total':len(selected),'condition':label,'cells':len(target),'seconds':round(time.monotonic()-t,2),'sinkhorn_iterations':solver._iterations,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
    del distance,affinity,solver,transport,weights;gc.collect()
print('MATCHING_COMPLETE',flush=True)
