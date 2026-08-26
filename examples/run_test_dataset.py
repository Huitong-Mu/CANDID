"""Run the CANDID test dataset workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candid import estimate_treatment_effects, learn_background_space
from candid.model import prepare_expression_matrix


def _coerce_label(value: str):
    return int(value) if str(value).isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", default="data/test/adata14.h5ad")
    parser.add_argument("--out-dir", default="results/test_dataset")
    parser.add_argument("--obs-label", default="Groups")
    parser.add_argument("--ref-label", default="1")
    parser.add_argument("--expr-label", default="2")
    parser.add_argument("--preweight-label", default="group")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    adata_path = Path(args.adata)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    ref_label = _coerce_label(args.ref_label)
    expr_label = _coerce_label(args.expr_label)
    preweight_label = (
        args.preweight_label
        if args.preweight_label and args.preweight_label in adata.obs
        else None
    )

    cf, _ = learn_background_space(
        adata=adata,
        obs_label=args.obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        output_path=out_dir / "background_space.npy",
        covariate_keys=[],
        batch_key=None,
        scale_input=True,
        latent_dim=args.latent_dim,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        seed=42,
    )

    cf, transport, effect_adata, effect_matrix = estimate_treatment_effects(
        adata=adata,
        cf_matrix=cf,
        obs_label=args.obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        smoothness=1e-4,
        eps=1e-1,
        preweight_label=preweight_label,
        expression_transform="log1p_scale",
        ari_rep_n_pcs=15,
    )

    labels = adata.obs[args.obs_label].astype(str).to_numpy()
    ref_mask = labels == str(ref_label)
    weights = transport / (transport.sum(axis=1, keepdims=True) + 1e-12)
    expression = prepare_expression_matrix(adata, transform="log1p_scale")
    counterfactual = weights @ expression[ref_mask]

    np.save(out_dir / "background_space.npy", np.asarray(cf, dtype=np.float32))
    np.save(out_dir / "counterfactual_expression.npy", np.asarray(counterfactual, dtype=np.float32))
    np.save(out_dir / "transport_matrix.npy", np.asarray(transport, dtype=np.float32))
    np.save(out_dir / "cell_specific_effect.npy", np.asarray(effect_matrix, dtype=np.float32))
    effect_adata.uns["method"] = "CANDID"
    effect_adata.uns["source_adata"] = str(adata_path)
    effect_adata.uns["candid_epochs"] = int(args.epochs)
    effect_adata.uns["legacy_name"] = (
        "Earlier code may refer to this matrix as ITE; it corresponds to "
        "model-based cell-specific perturbation-effect estimates."
    )
    effect_adata.write_h5ad(out_dir / "cell_specific_effect.h5ad", compression="gzip")

    print(f"Input AnnData shape: {adata.shape}")
    print(f"Background-space matrix shape: {cf.shape}")
    print(f"Counterfactual-expression matrix shape: {counterfactual.shape}")
    print(f"Transport matrix shape: {transport.shape}")
    print(f"Cell-specific perturbation-effect matrix shape: {effect_matrix.shape}")
    print(f"Outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
