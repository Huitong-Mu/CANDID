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
ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve(); OUT=ROOT/'step8'/'evaluation';BASE=ROOT/'refs/PerturbSeqPredBenchmark'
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
step6 = ROOT / "step6"
baseline_config = json.loads((step6 / "config.json").read_text())
checkpoints = {
    "random": ROOT / "step4/best_model.pt",
    "hard": ROOT / "step5/training/best_model.pt",
    "soft": ROOT / "step8/training/best_model.pt",
}
for name, reference in [("random", "random"), ("hard", "candid")]:
    assert sha(checkpoints[name]) == baseline_config["model_files"][reference]["sha256"]
state = torch.load(checkpoints["soft"], map_location="cpu")
model.load_state_dict(state, strict=True)
del state
model.eval().to(device)
# Reuse the corresponding Step 6 predictions after checking row order and truth.
meta = np.load(step6 / "row_metadata.npz")
truth = np.load(step6 / "truth.npy", mmap_mode="r")
destination = OUT / "soft_prediction.npy"
temporary = OUT / "soft_prediction.pending"
prediction_array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=truth.shape)
assert np.array_equal(meta["gene_id"], pert_data.adata.var_names.astype(str))
assert np.array_equal(meta["gene_name"], np.asarray(genes, dtype=str))
set_seed(42)
torch.cuda.reset_peak_memory_stats()
hash_inputs = hashlib.sha256()
offset = 0
started = time.monotonic()
with torch.no_grad():
    for batch in loader:
        end = offset + len(batch.pert)
        assert np.array_equal(meta["perturbation"][offset:end], batch.pert)
        assert np.array_equal(truth[offset:end], batch.y.numpy())
        hash_inputs.update(batch.x.numpy().tobytes())
        hash_inputs.update("\0".join(batch.pert).encode())
        prediction = model.pred_perturb(batch, include_zero_gene=include_zero_gene, gene_ids=gene_ids)
        assert tuple(prediction.shape) == (end - offset, 5000) and torch.isfinite(prediction).all()
        prediction_array[offset:end] = prediction.cpu().numpy()
        offset = end
assert offset == len(truth) == 38208
# The published cache and loader settings are identical to Step 6.
reference = step6 / "prediction_verification.json"
if reference.exists():
    assert hash_inputs.hexdigest() == json.loads(reference.read_text())["same_input_sha256"]
prediction_array.flush()
del prediction_array
temporary.replace(destination)
dump("prediction_verification.json", {
    "same_input_sha256": hash_inputs.hexdigest(),
    "input_hash_checked_against_step6": reference.exists(),
    "step6_truth_and_row_order_exact": True,
    "same_test_seed": 42,
    "batch_size": 64,
    "cells": offset,
    "checkpoint_sha256": {key: sha(value) for key, value in checkpoints.items()},
    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
    "seconds": time.monotonic() - started,
})
print(json.dumps({"stage": "soft_prediction_complete", "cells": offset}), flush=True)
