"""contrastiveVI baseline for salient-latent and decoded ITE analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

try:
    from scvi.external import ContrastiveVI
except ImportError as exc:  # pragma: no cover
    ContrastiveVI = None
    _CONTRASTIVE_IMPORT_ERROR = exc
else:
    _CONTRASTIVE_IMPORT_ERROR = None


def _require_contrastivevi() -> None:
    if ContrastiveVI is None:
        raise ImportError("Install scvi-tools with contrastiveVI support.") from _CONTRASTIVE_IMPORT_ERROR


def to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def train_or_load_contrastivevi(
    adata: ad.AnnData,
    *,
    model_dir: Path,
    condition_key: str,
    control_label: str,
    max_epochs: int = 400,
):
    _require_contrastivevi()
    if model_dir.exists():
        return ContrastiveVI.load(str(model_dir), adata=adata)

    background = adata.obs[condition_key].astype(str).eq(str(control_label)).to_numpy()
    ContrastiveVI.setup_anndata(adata)
    model = ContrastiveVI(adata)
    model.train(max_epochs=max_epochs, background_indices=np.flatnonzero(background))
    model.save(str(model_dir), overwrite=True)
    return model


def decoded_salient_ite(
    model,
    adata: ad.AnnData,
    *,
    condition_key: str,
    perturbed_label: str,
) -> ad.AnnData:
    """Decode perturbed cells with and without salient latent variation."""

    perturbed_mask = adata.obs[condition_key].astype(str).eq(str(perturbed_label)).to_numpy()
    perturbed = adata[perturbed_mask].copy()
    full = model.get_normalized_expression(perturbed, return_numpy=True)
    background = model.get_normalized_expression(
        perturbed,
        transform_batch=None,
        return_numpy=True,
        use_z_mean=True,
        use_s_mean=False,
    )
    ite = ad.AnnData(
        X=(to_dense(full) - to_dense(background)).astype(np.float32),
        obs=perturbed.obs.copy(),
        var=perturbed.var.copy(),
    )
    ite.uns["method"] = "contrastiveVI"
    ite.uns["ITE_definition"] = "decoded full latent expression minus decoded background-only expression"
    return ite


def run_contrastivevi_baseline(
    adata_path: str | Path,
    out_dir: str | Path,
    *,
    condition_key: str = "condition",
    control_label: str = "Control",
    perturbed_label: str = "Disease",
    tag: str = "contrastiveVI",
) -> Path:
    adata = sc.read_h5ad(str(adata_path))
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    out_dir = Path(out_dir)
    model = train_or_load_contrastivevi(
        adata,
        model_dir=out_dir / f"{tag}_model",
        condition_key=condition_key,
        control_label=control_label,
    )
    ite = decoded_salient_ite(
        model,
        adata,
        condition_key=condition_key,
        perturbed_label=perturbed_label,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{tag}_ite.h5ad"
    ite.write_h5ad(output_path, compression="gzip")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the contrastiveVI baseline.")
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--condition-key", default="condition")
    parser.add_argument("--control-label", default="Control")
    parser.add_argument("--perturbed-label", default="Disease")
    parser.add_argument("--tag", default="contrastiveVI")
    args = parser.parse_args()

    run_contrastivevi_baseline(
        args.adata,
        args.out_dir,
        condition_key=args.condition_key,
        control_label=args.control_label,
        perturbed_label=args.perturbed_label,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
