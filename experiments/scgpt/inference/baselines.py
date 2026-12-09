#!/usr/bin/env python3
import ast,copy,gc,hashlib,json,logging,os,resource,sys,time
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import torch
from copy import deepcopy
from torch import nn
from torch_geometric.loader import DataLoader
from scipy.stats import wilcoxon,rankdata
ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve(); OUT=ROOT/'step6';BASE=ROOT/'refs/PerturbSeqPredBenchmark'
OUT.mkdir(parents=True, exist_ok=True);sys.path.insert(0,str(BASE))
from gears import PertData
from scgpt.model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed,compute_perturbation_metrics
logging.basicConfig(level=logging.INFO);logger=logging.getLogger('step6')
def dump(n,x):
 p=OUT/n;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
assert torch.cuda.device_count()==1, "Expose one CUDA device with CUDA_VISIBLE_DEVICES"
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.45);device=torch.device('cuda:0')
notebook=BASE/'notebooks/Tutorial_PerturbationReplogle.ipynb'
assert sha(notebook)=='3ead8caf75950d43e757300644c4986590e884f7277fe1acdf575e93ac7ed7ef'
nb=json.loads(notebook.read_text());source=lambda i:''.join(nb['cells'][i]['source'])
exec(compile(source(3),str(notebook)+':settings','exec'))
load_model=str(ROOT/'models/scGPT_human');set_seed(42)
pert_data=PertData(str(ROOT/'data/processed'));pert_data.load(data_path=str(ROOT/'data/processed/replogle_k562_essential'));pert_data.prepare_split(split=split,seed=1)
graphs=pert_data.dataset_processed;labels=list(pert_data.set2conditions['test']);test_graphs=[g for name in labels for g in graphs[name]]
assert len(labels)==273 and len(set(labels))==273 and len(test_graphs)==38208 and 'ctrl' not in labels
del pert_data.dataset_processed,graphs;gc.collect()
loader=DataLoader(test_graphs,batch_size=64,shuffle=False)
exec(compile(source(6),str(notebook)+':vocabulary','exec'))
exec(compile(source(9).split('if load_param_prefixs is not None')[0],str(notebook)+':model','exec'))
checkpoints={'random':ROOT/'step4/best_model.pt','candid':ROOT/'step5/training/best_model.pt'}
models={}
for name,path in checkpoints.items():
 m=model if name=='random' else copy.deepcopy(model)
 state=torch.load(path,map_location='cpu');m.load_state_dict(state,strict=True);del state
 m.eval().to(device);models[name]=m
del model;gc.collect()
set_seed(42);torch.cuda.reset_peak_memory_stats()
cfg={'commit':'f8e00aa0b4f7d9e724bb6c12958b717f480cd935','seed':42,'split':'simulation','split_seed':1,'conditions':len(labels),'samples':len(test_graphs),'batch_size':64,'include_zero_gene':include_zero_gene,'n_genes':5000,'attention':'flash-attn 1.0.4','amp':True,'gpu':torch.cuda.get_device_name(),'visible_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'allocator_fraction':.45,'test_input':'published PyG random-control cache, same batches for both models','model_files':{k:{'path':str(v),'sha256':sha(v)} for k,v in checkpoints.items()},'predictions':'full 5000 genes, Notebook pred_perturb, same per-batch CPU/CUDA RNG state'}
dump('config.json',cfg)
n=len(test_graphs);shape=(n,n_genes)
arr={name:np.lib.format.open_memmap(OUT/(name+'.npy'),mode='w+',dtype=np.float32,shape=shape) for name in ('random_prediction','candid_prediction','truth')}
all_labels=[];hash_inputs=hashlib.sha256();start=time.monotonic();offset=0
with torch.no_grad():
 for bi,batch in enumerate(loader):
  size=len(batch.pert);end=offset+size
  x=batch.x.numpy();hash_inputs.update(x.tobytes());hash_inputs.update('\0'.join(batch.pert).encode())
  all_labels.extend(batch.pert);arr['truth'][offset:end]=batch.y.numpy()
  batch=batch.to(device);cpu_before=torch.get_rng_state();gpu_before=torch.cuda.get_rng_state()
  first=models['random'].pred_perturb(batch,include_zero_gene=include_zero_gene,gene_ids=gene_ids)
  cpu_after=torch.get_rng_state();gpu_after=torch.cuda.get_rng_state()
  torch.set_rng_state(cpu_before);torch.cuda.set_rng_state(gpu_before)
  second=models['candid'].pred_perturb(batch,include_zero_gene=include_zero_gene,gene_ids=gene_ids)
  assert torch.equal(cpu_after,torch.get_rng_state()) and torch.equal(gpu_after,torch.cuda.get_rng_state())
  assert tuple(first.shape)==tuple(second.shape)==(size,5000)
  assert torch.isfinite(first).all() and torch.isfinite(second).all()
  arr['random_prediction'][offset:end]=first.cpu().numpy();arr['candid_prediction'][offset:end]=second.cpu().numpy();offset=end
  if (bi+1)%50==0:print(json.dumps({'batch':bi+1,'of':len(loader),'cells':offset,'seconds':round(time.monotonic()-start,1),'gpu_peak_bytes':torch.cuda.max_memory_allocated()}),flush=True)
assert offset==n
for a in arr.values():a.flush()
del models,first,second,batch,test_graphs,loader;gc.collect();torch.cuda.empty_cache()
labels_arr=np.asarray(all_labels,dtype=str);conditions,counts=np.unique(labels_arr,return_counts=True)
assert len(conditions)==273 and set(conditions)==set(labels)
np.savez_compressed(OUT/'row_metadata.npz',perturbation=labels_arr,gene_id=np.asarray(pert_data.adata.var_names,dtype=str),gene_name=np.asarray(genes,dtype=str))
ctrl=pert_data.adata[pert_data.adata.obs['condition']=='ctrl'].copy()
assert ctrl.n_obs==10691
control_mean=np.asarray(ctrl.X.mean(0)).reshape(-1);np.save(OUT/'control_mean.npy',control_mean)
summaries={};per={};true_means=np.empty((273,5000),np.float64);pred_means={k:np.empty_like(true_means) for k in ('random','candid')}
for i,c in enumerate(conditions):
 idx=np.flatnonzero(labels_arr==c)
 true_means[i]=np.asarray(arr['truth'][idx],dtype=np.float64).mean(axis=0)
 for k in pred_means:pred_means[k][i]=np.asarray(arr[k+'_prediction'][idx],dtype=np.float64).mean(axis=0)
np.savez_compressed(OUT/'pseudobulk.npz',perturbation=conditions,truth=true_means,random=pred_means['random'],candid=pred_means['candid'],control_mean=control_mean)
dump('prediction_verification.json',{'same_input_sha256':hash_inputs.hexdigest(),'same_batch_rng_states_checked':True,'test_labels':len(conditions),'test_cells':n,'prediction_shapes':list(shape),'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'elapsed_seconds':time.monotonic()-start})
print('PREDICTIONS_COMPLETE; proceeding to CPU scoring',flush=True)
