#!/usr/bin/env python3
import ast,copy,gc,hashlib,json,logging,os,random,resource,sys,time,traceback,warnings
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve()
OUT=ROOT/"step5/training"; BASE=ROOT/"refs/PerturbSeqPredBenchmark"
sys.path.insert(0,str(BASE))
from gears import PertData
from scgpt.model import TransformerGenerator
from scgpt.loss import masked_mse_loss
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed,map_raw_id_to_vocab_id,compute_perturbation_metrics
logging.basicConfig(level=logging.INFO)
logger=logging.getLogger("step4")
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
assert torch.cuda.device_count()==1, "Expose one CUDA device with CUDA_VISIBLE_DEVICES"
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.65)
device=torch.device("cuda:0")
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
from adapter import apply_candid
apply_candid(pert_data, graphs, ROOT / "step5")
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
train_source=train_source.replace("    model.train()","    global epoch_losses, epoch_skips, epoch_updates\n    model.train()",1)
train_source=train_source.replace("        scaler.step(optimizer)","        old_scale = scaler.get_scale()\n        scaler.step(optimizer)",1)
train_source=train_source.replace("        scaler.update()","        scaler.update()\n        epoch_skips += int(scaler.get_scale() < old_scale)\n        epoch_updates += int(scaler.get_scale() >= old_scale)\n        assert torch.isfinite(loss).item(), 'Nonfinite train loss'\n        epoch_losses.append(float(loss.detach()))\n        if batch % 100 == 0:\n            emit({'epoch': epoch, 'batch': batch, 'loss': epoch_losses[-1], 'amp_skips': epoch_skips})",1)
exec(compile(train_source,str(notebook)+":train","exec"))
criterion=masked_mse_loss
optimizer=torch.optim.Adam(model.parameters(),lr=lr)
scheduler=torch.optim.lr_scheduler.StepLR(optimizer,schedule_interval,gamma=.9)
scaler=torch.cuda.amp.GradScaler(enabled=amp)
# Validation preflight retains no RNG effects on the formal training sequence.
pre_rng=rng()
preflight=[]
valid_batch=64
for candidate in (64,32,16,8,4,2,1):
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
  if candidate==1:raise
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
save_json("config.json",config)
history=[];best_score=0.;best_epoch=None;patience=0;start_epoch=1;wall_prior=0.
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
 if early_stop is not None and patience>=early_stop:break
 epoch_start=time.monotonic()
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
 assert np.isfinite(score)
 row={"epoch":epoch,"train_loss":float(np.mean(epoch_losses)),"val_pearson":score,
 "val_metrics":{k:float(v) for k,v in metrics.items()},"lr":scheduler.get_last_lr()[0],
 "train_seconds":train_seconds,"validation_seconds":time.monotonic()-validation_start,
 "epoch_seconds":time.monotonic()-epoch_start,"train_peak_allocated_bytes":train_peak,
 "train_peak_reserved_bytes":train_reserved,"val_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
 "val_peak_reserved_bytes":torch.cuda.max_memory_reserved(),"amp_skips":epoch_skips,"optimizer_updates":epoch_updates,
 "train_batches":len(epoch_losses),"validation_samples":12102}
 del result
 if score>best_score:
  best_score=score;best_epoch=epoch;patience=0
  atomic_torch("best_model.pt",{k:v.detach().cpu() for k,v in model.state_dict().items()})
  save_json("best.json",{"epoch":best_epoch,"pearson":best_score})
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
 emit(row)
 if early_stop is not None and patience>=early_stop:break
state=torch.load(OUT/"best_model.pt",map_location="cpu")
model.load_state_dict(state,strict=True)
assert all(torch.equal(model.state_dict()[key].detach().cpu(),value) for key,value in state.items())
save_json("completed.json",{"completed_epochs":len(history),"best_epoch":best_epoch,"best_val_pearson":best_score,
 "total_wall_seconds":wall_prior+time.monotonic()-started,"best_checkpoint_reload":True,
 "train_peak_allocated_bytes":max(r["train_peak_allocated_bytes"] for r in history),
 "val_peak_allocated_bytes":max(r["val_peak_allocated_bytes"] for r in history),
 "amp_skips":sum(r["amp_skips"] for r in history),"early_stopped":len(history)<epochs,
 "peak_cpu_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
report=["# 正式 Random-scGPT 基线训练","",json.dumps(config,indent=2,ensure_ascii=False),"",
 (OUT/"completed.json").read_text(),"",
 "训练使用完整发布版训练和验证集。test split 的图未进入 loader，未执行测试预测或评分。",
 "正式起点为重新初始化的 Whole-human 模型。step3 checkpoint 未用于初始化。",
 "验证批次预检详见 step4/validation_preflight.json。若显存调整，该值固定在 config.json，CANDID 组沿用。",
 "最佳权重 step4/best_model.pt。续跑状态 step4/resume.pt 包含模型、Adam、StepLR、AMP、RNG、完成 epoch 和指标历史。",
 "逐 epoch 记录 step4/metrics.tsv 与 step4/epochs.json。复跑与续跑入口 bash step4/run.sh。"]
(ROOT/"step5_hard_scgpt.md").write_text("\n".join(report)+"\n")
emit({"finished":True,"best_epoch":best_epoch,"best_val_pearson":best_score})
