"""Minimal CellOT baseline runner."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from cellot_minimal.models.cellot import compute_loss_f, compute_loss_g
    from cellot_minimal.networks.icnns import ICNN
except ImportError as exc:  # pragma: no cover
    ICNN = None
    compute_loss_f = None
    compute_loss_g = None
    _CELLOT_IMPORT_ERROR = exc
else:
    _CELLOT_IMPORT_ERROR = None


LOGGER = logging.getLogger(__name__)


class Autoencoder(torch.nn.Module):
    """Fully connected autoencoder used to obtain the CellOT latent space."""

    def __init__(self, input_dim: int, latent_dim: int = 50) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, latent_dim),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z


def _require_cellot() -> None:
    if ICNN is None:
        raise ImportError(
            "CellOT dependencies are not available. Install the CellOT minimal "
            "modules before running this baseline."
        ) from _CELLOT_IMPORT_ERROR


def dense_matrix(adata: ad.AnnData) -> np.ndarray:
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    return np.asarray(x, dtype=np.float32)


def preprocess(adata: ad.AnnData) -> tuple[ad.AnnData, np.ndarray]:
    data = adata.copy()
    sc.pp.normalize_total(data, target_sum=1e4)
    sc.pp.log1p(data)
    return data, dense_matrix(data)


def train_autoencoder(
    x: np.ndarray,
    *,
    output_path: Path,
    latent_dim: int = 50,
    epochs: int = 50,
    batch_size: int = 256,
    device: torch.device,
) -> Autoencoder:
    model = Autoencoder(x.shape[1], latent_dim=latent_dim).to(device)
    if output_path.exists():
        model.load_state_dict(torch.load(output_path, map_location=device))
        return model

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstruction, _ = model(batch)
            loss = loss_fn(reconstruction, batch)
            loss.backward()
            optimizer.step()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    return model


def encode(model: Autoencoder, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model.encoder(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float32)


def train_icnn_transport(
    control: np.ndarray,
    treated: np.ndarray,
    *,
    model_path: Path,
    checkpoint_path: Path,
    n_iters: int = 20_000,
    batch_size: int = 256,
    device: torch.device,
    quiet: bool = False,
) -> ICNN:
    _require_cellot()
    latent_dim = control.shape[1]
    hidden_units = [64, 64, 64, 64]
    f_net = ICNN(
        input_dim=latent_dim,
        hidden_units=hidden_units,
        activation="LeakyReLU",
        softplus_W_kernels=False,
        softplus_beta=1,
        std=0.1,
        fnorm_penalty=0,
    ).to(device)
    g_net = ICNN(
        input_dim=latent_dim,
        hidden_units=hidden_units,
        activation="LeakyReLU",
        softplus_W_kernels=False,
        softplus_beta=1,
        std=0.1,
        fnorm_penalty=1,
    ).to(device)
    optim_f = torch.optim.Adam(f_net.parameters(), lr=1e-4, betas=(0.5, 0.9))
    optim_g = torch.optim.Adam(g_net.parameters(), lr=1e-4, betas=(0.5, 0.9))

    start_iter = 0
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        f_net.load_state_dict(ckpt["f_state"])
        g_net.load_state_dict(ckpt["g_state"])
        optim_f.load_state_dict(ckpt["optim_f"])
        optim_g.load_state_dict(ckpt["optim_g"])
        start_iter = int(ckpt["iter"]) + 1
    elif model_path.exists():
        g_net.load_state_dict(torch.load(model_path, map_location=device))
        return g_net

    control_loader = DataLoader(
        TensorDataset(torch.from_numpy(control)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    treated_loader = DataLoader(
        TensorDataset(torch.from_numpy(treated)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    control_iter = iter(control_loader)
    treated_iter = iter(treated_loader)
    iterator = range(start_iter, n_iters)
    if not quiet:
        iterator = tqdm(iterator, desc="CellOT")

    for step in iterator:
        try:
            (x_control,) = next(control_iter)
        except StopIteration:
            control_iter = iter(control_loader)
            (x_control,) = next(control_iter)
        try:
            (x_treated,) = next(treated_iter)
        except StopIteration:
            treated_iter = iter(treated_loader)
            (x_treated,) = next(treated_iter)

        x_control = x_control.to(device)
        x_treated = x_treated.to(device)
        for _ in range(10):
            optim_g.zero_grad()
            g_loss = compute_loss_g(f_net, g_net, x_control).mean()
            g_loss.backward()
            optim_g.step()

        optim_f.zero_grad()
        f_loss = compute_loss_f(f_net, g_net, x_control, x_treated).mean()
        f_loss.backward()
        optim_f.step()
        f_net.clamp_w()

        if step % 1000 == 0:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "iter": step,
                    "f_state": f_net.state_dict(),
                    "g_state": g_net.state_dict(),
                    "optim_f": optim_f.state_dict(),
                    "optim_g": optim_g.state_dict(),
                },
                checkpoint_path,
            )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(g_net.state_dict(), model_path)
    return g_net


def predict_transport_map(g_net: ICNN, control: np.ndarray, device: torch.device) -> np.ndarray:
    g_net.eval()
    x = torch.tensor(control, dtype=torch.float32, device=device, requires_grad=True)
    potential = g_net(x).sum()
    gradient = torch.autograd.grad(potential, x)[0]
    return gradient.detach().cpu().numpy().astype(np.float32)


def run_cellot(
    adata_path: str | Path,
    out_dir: str | Path,
    *,
    condition_key: str = "Groups",
    control_label: str = "1",
    perturbed_label: str = "2",
    out_prefix: str = "cellot",
    n_iters: int = 20_000,
    quiet: bool = False,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    adata_raw = ad.read_h5ad(adata_path)
    adata, x_expr = preprocess(adata_raw)
    condition = adata.obs[condition_key].astype(str)
    control_mask = condition.eq(str(control_label)).to_numpy()
    treated_mask = condition.eq(str(perturbed_label)).to_numpy()

    ae = train_autoencoder(
        x_expr,
        output_path=out_dir / f"{out_prefix}_ae.pt",
        device=device,
    )
    latent = encode(ae, x_expr, device)
    latent_adata = ad.AnnData(X=latent, obs=adata.obs.copy())
    latent_adata.obsm["X_latent"] = latent
    latent_adata.uns["method"] = "CellOT-AE"
    latent_adata.write_h5ad(out_dir / f"{out_prefix}_ae_latent.h5ad", compression="gzip")

    control = latent[control_mask]
    treated = latent[treated_mask]
    g_net = train_icnn_transport(
        control,
        treated,
        model_path=out_dir / f"{out_prefix}_model.pt",
        checkpoint_path=out_dir / f"{out_prefix}_checkpoint.pt",
        n_iters=n_iters,
        device=device,
        quiet=quiet,
    )
    predicted_latent = predict_transport_map(g_net, control, device)
    ae.eval()
    with torch.no_grad():
        predicted_gene = ae.decoder(torch.from_numpy(predicted_latent).to(device)).cpu().numpy()
    np.save(out_dir / f"{out_prefix}_predicted.npy", predicted_gene.astype(np.float32))

    ite = ad.AnnData(
        X=(predicted_gene - x_expr[control_mask]).astype(np.float32),
        obs=adata.obs.loc[control_mask].copy(),
        var=adata.var.copy(),
    )
    ite.uns["method"] = "CellOT"
    ite.uns["ITE_definition"] = "predicted perturbed expression minus observed control expression"
    ite.write_h5ad(out_dir / f"{out_prefix}_ite.h5ad", compression="gzip")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CellOT baseline.")
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-prefix", default="cellot")
    parser.add_argument("--condition-key", default="Groups")
    parser.add_argument("--control-label", default="1")
    parser.add_argument("--perturbed-label", default="2")
    parser.add_argument("--n-iters", type=int, default=20_000)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    run_cellot(
        args.adata,
        args.out_dir,
        condition_key=args.condition_key,
        control_label=args.control_label,
        perturbed_label=args.perturbed_label,
        out_prefix=args.out_prefix,
        n_iters=args.n_iters,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
