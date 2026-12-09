"""Substitute only training control expression using validated CANDID matches."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

def apply_candid(pert_data, graphs, out):
    out=Path(out); files=sorted((out/'full/pairs').glob('*.tsv'))
    pairs=pd.concat([pd.read_csv(p,sep='\t',dtype={'perturbed_cell_id':str,'control_cell_id':str,'condition':str}) for p in files],ignore_index=True)
    assert len(pairs)==101750 and pairs.perturbed_cell_id.is_unique
    obs=pert_data.adata.obs; ids=obs.index.astype(str); assert ids.is_unique
    pair_by_id=pairs.set_index('perturbed_cell_id',verify_integrity=True)
    conditions=obs['condition'].astype(str).to_numpy()
    ctrl_rows=np.flatnonzero(conditions=='ctrl')
    assert len(ctrl_rows)==10691
    ctrl_ids=ids[ctrl_rows]; ctrl_lookup={s:i for i,s in enumerate(ctrl_ids)}
    assert set(pairs.control_cell_id)<=set(ctrl_lookup)
    ctrl_x=pert_data.adata.X[ctrl_rows].toarray().astype(np.float32,copy=False)
    replacements=0; changed=0; seen=set(); checks=[]
    for label in pert_data.set2conditions['train']:
        if label=='ctrl': continue
        indexes=np.flatnonzero(conditions==label)
        items=graphs[label];assert len(indexes)==len(items)
        for idx,g in zip(indexes,items):
            cell_id=ids[idx]; pair=pair_by_id.loc[cell_id]
            assert pair['condition']==label and str(g.pert)==label
            real=pert_data.adata.X[idx].toarray().reshape(-1).astype(np.float32,copy=False)
            assert np.array_equal(g.y.numpy().reshape(-1),real), ('target_order_mismatch',label,cell_id)
            assert set(g.keys())=={'x','y','pert','de_idx'}
            old=g.x[:,0].clone(); flags=g.x[:,1].clone(); target=g.y.clone()
            old_de=np.array(g.de_idx,copy=True); old_pert=g.pert; old_shape=tuple(g.x.shape)
            replacement=ctrl_x[ctrl_lookup[pair.control_cell_id]]
            g.x[:,0].copy_(torch.from_numpy(replacement))
            assert np.array_equal(g.x[:,0].numpy(),replacement)
            assert torch.equal(g.x[:,1],flags) and torch.equal(g.y,target)
            assert np.array_equal(g.de_idx,old_de) and g.pert==old_pert and tuple(g.x.shape)==old_shape
            changed+=int(not torch.equal(old,g.x[:,0])); replacements+=1;seen.add(cell_id)
            if len(checks)<20: checks.append({'target':cell_id,'control':pair.control_cell_id,'condition':label,'changed':not torch.equal(old,g.x[:,0])})
    assert seen==set(pair_by_id.index) and replacements==101750
    result={'training_targets':112441,'perturbed_targets':replacements,'ctrl_targets_unchanged':10691,'unchanged_fields':['y','pert','de_idx','x[:,1]','x.shape'],'changed_control_vectors':changed,'unaligned':0,'unique_controls_used':int(pairs.control_cell_id.nunique()),'control_reuse_max':int(pairs.control_cell_id.value_counts().max()),'checks':checks}
    (out/'loader_alignment.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
