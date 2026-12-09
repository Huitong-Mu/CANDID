#!/usr/bin/env python3
import ast,copy,gc,hashlib,json,logging,os,random,resource,sys,time,traceback,warnings
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve()
OUT=ROOT/"step8"/"training"; OUT.mkdir(parents=True, exist_ok=True); BASE=ROOT/"refs/PerturbSeqPredBenchmark"
sys.path.insert(0,str(BASE))
from gears import PertData
from scgpt.model import TransformerGenerator
from scgpt.loss import masked_mse_loss
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed,map_raw_id_to_vocab_id,compute_perturbation_metrics
logging.basicConfig(level=logging.INFO)
logger=logging.getLogger("step8")
from adapter import SoftSampling
audit_only = sys.argv[1:] == ["--audit-loader"]
def save_json(name,value):
 p=OUT/name;tmp=p.with_suffix(p.suffix+".pending")
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n");tmp.replace(p)
def emit(value):
 print(json.dumps(value,ensure_ascii=False),flush=True)
def sync():torch.cuda.synchronize()
def rng():
 return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all()}
def restore(state):
 random.setstate(state["python"]);np.random.set_state(state["numpy"]);torch.set_rng_state(state["torch"]);torch.cuda.set_rng_state_all(state["cuda"])
def atomic_torch(name,state):
 p=OUT/name;t=p.with_suffix(".pending");torch.save(state,t);t.replace(p)
torch.set_num_threads(2)
if not audit_only:
 assert torch.cuda.device_count()==1, "Expose one CUDA device with CUDA_VISIBLE_DEVICES"
 torch.cuda.set_per_process_memory_fraction(.65)
device=torch.device("cpu" if audit_only else "cuda:0")
set_seed(42)
notebook=BASE/"notebooks/Tutorial_PerturbationReplogle.ipynb"
assert hashlib.sha256(notebook.read_bytes()).hexdigest()=="3ead8caf75950d43e757300644c4986590e884f7277fe1acdf575e93ac7ed7ef"
nb=json.loads(notebook.read_text()); source=lambda i:"".join(nb["cells"][i]["source"])
exec(compile(source(3),str(notebook)+":settings","exec"))
load_model=str(ROOT/"models/scGPT_human")
epochs, early_stop = 10, None
pert_data=PertData(str(ROOT/"data/processed"))
pert_data.load(data_path=str(ROOT/"data/processed/replogle_k562_essential"))
pert_data.prepare_split(split=split,seed=1)
# Build only train and validation loaders from the unchanged published cache.
graphs=pert_data.dataset_processed
train_graphs=[g for label in pert_data.set2conditions["train"] for g in graphs[label]]
val_graphs=[g for label in pert_data.set2conditions["val"] for g in graphs[label]]
sampler = SoftSampling(pert_data, graphs)
if audit_only:
 sampler.audit(pert_data, graphs)
 emit({"stage":"loader_preflight_complete","training_targets":112441})
 sys.exit(0)
assert (OUT.parent/"loader_alignment.json").is_file()
del pert_data.dataset_processed,graphs
train_loader=DataLoader(train_graphs,batch_size=batch_size,shuffle=True,drop_last=True)
assert len(train_loader)==1756 and len(train_graphs)==112441 and len(val_graphs)==12102
exec(compile(source(6),str(notebook)+":mapping","exec"))
exec(compile(source(9).split("if load_param_prefixs is not None")[0],str(notebook)+":model","exec"))
weights=torch.load(model_file,map_location="cpu")
state=model.state_dict()
loaded={k:v for k,v in weights.items() if any(k.startswith(p) for p in load_param_prefixs)}
expected={k for k in state if any(k.startswith(p) for p in load_param_prefixs)}
assert set(loaded)==expected and all(k in state and v.shape==state[k].shape for k,v in loaded.items())
save_json("whole_human_loading.json",{"prefixes":load_param_prefixs,"keys":{k:list(v.shape) for k,v in loaded.items()},
 "new_initialized":{k:list(v.shape) for k,v in state.items() if k not in loaded}})
state.update(loaded);model.load_state_dict(state,strict=True)
del weights,loaded,state
gc.collect()
model.to(device)
assert model.use_fast_transformer
# Extract the fixed Notebook implementation and add observation-only instrumentation.
tree=ast.parse(source(11))
eval_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="eval_perturb")
exec(compile(ast.Module(body=[eval_node],type_ignores=[]),str(notebook)+":validation","exec"))
train_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="train")
train_source=ast.get_source_segment(source(11),train_node)
assert train_source.count("if batch % log_interval == 0 and batch > 0:") == 1
train_source=train_source.replace("if batch % log_interval == 0 and batch > 0:", "if False:")
train_source=train_source.replace("    model.train()","    global epoch_losses, epoch_skips, epoch_updates\n    model.train()",1)
train_source=train_source.replace("        scaler.step(optimizer)","        old_scale = scaler.get_scale()\n        scaler.step(optimizer)",1)
train_source=train_source.replace("        scaler.update()","        scaler.update()\n        epoch_skips += int(scaler.get_scale() < old_scale)\n        epoch_updates += int(scaler.get_scale() >= old_scale)\n        assert torch.isfinite(loss).item(), 'Nonfinite train loss'\n        epoch_losses.append(float(loss.detach()))",1)
exec(compile(train_source,str(notebook)+":train","exec"))
criterion=masked_mse_loss
optimizer=torch.optim.Adam(model.parameters(),lr=lr)
scheduler=torch.optim.lr_scheduler.StepLR(optimizer,schedule_interval,gamma=.9)
scaler=torch.cuda.amp.GradScaler(enabled=amp)
# Validation preflight retains no RNG effects on the formal training sequence.
pre_rng=rng()
preflight=[]
valid_batch=64
for candidate in (64,):
 model.eval();model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 begin=time.monotonic();phase="validation-forward"
 try:
  validation_batch=next(iter(DataLoader(val_graphs,batch_size=candidate,shuffle=True)))
  with torch.no_grad():
   prediction=model.pred_perturb(validation_batch,include_zero_gene=include_zero_gene,gene_ids=gene_ids)
  sync();assert tuple(prediction.shape)==(candidate,5000) and torch.isfinite(prediction).all()
  preflight.append({"batch_size":candidate,"ok":True,"seconds":time.monotonic()-begin,
     "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()})
  valid_batch=candidate
  del prediction,validation_batch
  break
 except RuntimeError as error:
  if "out of memory" not in str(error).lower():raise
  preflight.append({"batch_size":candidate,"ok":False,"phase":phase,"error":str(error),
       "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()})
  raise
 finally:save_json("validation_preflight.json",preflight)
restore(pre_rng);del pre_rng
model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
valid_loader=DataLoader(val_graphs,batch_size=valid_batch,shuffle=True)
config={"commit":"f8e00aa0b4f7d9e724bb6c12958b717f480cd935","train_seed":42,"split":"simulation","split_seed":1,
 "epochs":epochs,"early_stop":early_stop,"train_batch_size":batch_size,"validation_batch_size":valid_batch,
 "notebook_validation_batch_size":64,"train_drop_last":True,"train_samples":len(train_graphs),
 "train_batches":len(train_loader),"train_samples_per_epoch":112384,"validation_samples":len(val_graphs),
 "max_seq_len":max_seq_len,"include_zero_gene":include_zero_gene,"gene_vocab_hits":int((gene_ids_in_vocab>=0).sum()),
 "optimizer":"Adam","lr":lr,"adam_betas":[.9,.999],"adam_eps":1e-8,"weight_decay":0,
 "scheduler":"StepLR","schedule_interval":schedule_interval,"gamma":.9,"amp":amp,"initial_amp_scale":65536,
 "gradient_clip_norm":1.0,"attention":"flash-attn 1.0.4","selection":"strictly greater validation pearson",
 "gpu_visible":os.environ.get("CUDA_VISIBLE_DEVICES"),"gpu_name":torch.cuda.get_device_name(),
 "gpu_allocator_cap_fraction":.65,"initialization":"Whole-human encoder, value_encoder, transformer_encoder; other heads newly initialized"}
baseline = json.loads((ROOT/"step4/config.json").read_text())
differences = {key for key in baseline if baseline[key] != config[key]}
assert differences <= {"epochs", "early_stop", "gpu_visible"}, differences
config["pairing"] = "balanced Sinkhorn, per-epoch categorical sampling"
config["sampling_seed"] = 42
config["couplings_manifest_sha256"] = hashlib.sha256((OUT.parent/"ot_full.json").read_bytes()).hexdigest()
config["base_pretrained_sha256"] = hashlib.file_digest(open(model_file,"rb"),"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(Path(model_file).read_bytes()).hexdigest()
save_json("config.json",config)
history=[];best_score=float("-inf");best_epoch=None;patience=0;start_epoch=1;wall_prior=0.
if (OUT/"resume.pt").exists():
 checkpoint=torch.load(OUT/"resume.pt",map_location="cpu")
 assert checkpoint["config"]==config
 model.load_state_dict(checkpoint["model"],strict=True);optimizer.load_state_dict(checkpoint["optimizer"])
 scheduler.load_state_dict(checkpoint["scheduler"]);scaler.load_state_dict(checkpoint["scaler"])
 history=checkpoint["history"];best_score=checkpoint["best_score"];best_epoch=checkpoint["best_epoch"]
 patience=checkpoint["patience"];start_epoch=checkpoint["completed_epoch"]+1;wall_prior=checkpoint["wall_seconds"]
 restore(checkpoint["rng"]);del checkpoint
emit({"config":config,"start_epoch":start_epoch,"preflight":preflight})
started=time.monotonic()
for epoch in range(start_epoch,epochs+1):
 epoch_start=time.monotonic()
 sample_hash=sampler.assign_epoch(epoch)
 epoch_losses=[];epoch_skips=0;epoch_updates=0
 model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 sync();train_start=time.monotonic()
 train(model,train_loader)
 sync();train_seconds=time.monotonic()-train_start
 train_peak=torch.cuda.max_memory_allocated();train_reserved=torch.cuda.max_memory_reserved()
 assert len(epoch_losses)==1756
 model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 sync();validation_start=time.monotonic()
 result=eval_perturb(valid_loader,model,device)
 assert len(result["pert_cat"])==12102 and len(np.unique(result["pert_cat"]))==82
 metrics=compute_perturbation_metrics(result,pert_data.adata[pert_data.adata.obs["condition"]=="ctrl"])
 sync()
 score=float(metrics["pearson"])
 assert np.isfinite(score) and np.isfinite(metrics["pearson_delta"])
 row={"epoch":epoch,"train_loss":float(np.mean(epoch_losses)),"val_pearson":score,
 "val_pearson_delta":float(metrics["pearson_delta"]),"sample_sha256":sample_hash,
 "val_metrics":{k:float(v) for k,v in metrics.items()},"lr":scheduler.get_last_lr()[0],
 "train_seconds":train_seconds,"validation_seconds":time.monotonic()-validation_start,
 "epoch_seconds":time.monotonic()-epoch_start,"train_peak_allocated_bytes":train_peak,
 "train_peak_reserved_bytes":train_reserved,"val_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
 "val_peak_reserved_bytes":torch.cuda.max_memory_reserved(),"amp_skips":epoch_skips,"optimizer_updates":epoch_updates,
 "train_batches":len(epoch_losses),"validation_samples":12102}
 del result
 if score>best_score:
  best_score=score;best_epoch=epoch;patience=0
  atomic_torch(f"best_epoch_{epoch:02d}.pt",{k:v.detach().cpu() for k,v in model.state_dict().items()})
 else:patience+=1
 history.append(row);save_json("epochs.json",history)
 with (OUT/"metrics.tsv").open("w") as file:
  keys=[k for k in row if k!="val_metrics"]
  file.write("\t".join(keys)+"\n")
  for item in history:file.write("\t".join(str(item[k]) for k in keys)+"\n")
 scheduler.step()
 atomic_torch("resume.pt",{"model":model.state_dict(),"optimizer":optimizer.state_dict(),
  "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"completed_epoch":epoch,
  "best_score":best_score,"best_epoch":best_epoch,"patience":patience,"rng":rng(),
  "history":history,"config":config,"wall_seconds":wall_prior+time.monotonic()-started})
 emit({"epoch":epoch,"train_loss":row["train_loss"],"val_pearson":score,
       "val_pearson_delta":row["val_pearson_delta"],"seconds":row["epoch_seconds"],
       "peak_gpu_reserved_bytes":max(row["train_peak_reserved_bytes"],row["val_peak_reserved_bytes"])})
assert len(history) == epochs and best_epoch in range(1, epochs + 1)
best_file = OUT/f"best_epoch_{best_epoch:02d}.pt"
pending = OUT/"best_model.pending"
pending.unlink(missing_ok=True)
os.link(best_file,pending)
pending.replace(OUT/"best_model.pt")
save_json("best.json",{"epoch":best_epoch,"pearson":best_score})
state=torch.load(OUT/"best_model.pt",map_location="cpu")
model.load_state_dict(state,strict=True)
assert all(torch.equal(model.state_dict()[key].detach().cpu(),value) for key,value in state.items())
save_json("completed.json",{"completed_epochs":len(history),"best_epoch":best_epoch,"best_val_pearson":best_score,
 "total_wall_seconds":wall_prior+time.monotonic()-started,"best_checkpoint_reload":True,
 "train_peak_allocated_bytes":max(r["train_peak_allocated_bytes"] for r in history),
 "val_peak_allocated_bytes":max(r["val_peak_allocated_bytes"] for r in history),
 "amp_skips":sum(r["amp_skips"] for r in history),"early_stopped":len(history)<epochs,
 "peak_cpu_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
emit({"stage":"training_complete","epochs":len(history),"best_epoch":best_epoch,"best_val_pearson":best_score})
