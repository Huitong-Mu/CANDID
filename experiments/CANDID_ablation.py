import argparse
import json
import random
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candid import estimate_treatment_effects, make_ari_representation
from candid.model import prepare_expression_matrix, scale_matrix, to_dense_float32
from experiments.evaluation import evaluate_ite_file


class SmallVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, linear=False):
        super().__init__()
        if linear:
            self.encoder = nn.Identity()
            hidden_dim = input_dim
            self.decoder = nn.Linear(latent_dim, input_dim)
        else:
            hidden_dim = 256
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
            )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar


def parse_arguments():
    parser = argparse.ArgumentParser(description="CANDID ablation experiments.")
    parser.add_argument("--adata", required=True)
    parser.add_argument("--full_cf", default=None)
    parser.add_argument("--out_dir", default="outputs/ablation")
    parser.add_argument("--methods", nargs="+", default=["wo_adv", "linear", "nn"])
    parser.add_argument("--obs_label", default="Groups")
    parser.add_argument("--ref_label", default="1")
    parser.add_argument("--expr_label", default="2")
    parser.add_argument("--preweight_label", default="group")
    parser.add_argument("--response_label", default="Response_state")
    parser.add_argument("--latent_dim", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoothness", type=float, default=1e-4)
    parser.add_argument("--sinkhorn_epsilon", type=float, default=1e-1)
    parser.add_argument("--expression_transform", default="log1p_scale")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_adata(path):
    adata = ad.read_h5ad(path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def condition_vector(adata, args):
    labels = adata.obs[args.obs_label].astype(str).to_numpy()
    values = np.zeros(adata.n_obs, dtype=np.float32)
    values[labels == str(args.expr_label)] = 1.0
    return values[:, None]


def train_vae_cf(adata, args, linear=False):
    set_seed(args.seed)
    x = scale_matrix(to_dense_float32(adata.X), max_value=10.0)
    tensor = torch.tensor(x, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallVAE(x.shape[1], args.latent_dim, linear=linear).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    history = []

    for epoch in range(args.epochs):
        total = 0.0
        n_obs = 0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon, mu, logvar = model(batch_x)
            recon_loss = nn.functional.mse_loss(recon, batch_x)
            kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
            loss = recon_loss + 0.02 * kl_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * batch_x.shape[0]
            n_obs += batch_x.shape[0]
        history.append({"epoch": epoch + 1, "loss": total / n_obs})

    model.eval()
    with torch.no_grad():
        cf, _ = model.encode(tensor.to(device))
    cf = cf.cpu().numpy().astype(np.float32)
    if linear:
        cf = np.concatenate([cf, 0.5 * condition_vector(adata, args)], axis=1)
    return cf, history


def write_cf(cf, adata, path, method, args):
    out = ad.AnnData(
        X=np.asarray(cf, dtype=np.float32),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=[f"CF_{i}" for i in range(cf.shape[1])]),
    )
    out.obs_names = adata.obs_names.astype(str)
    out.uns["method"] = method
    out.uns["source_adata"] = str(args.adata)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(path, compression="gzip")


def write_ite(ite, path, method, args):
    ite.uns["method"] = method
    ite.uns["source_adata"] = str(args.adata)
    path.parent.mkdir(parents=True, exist_ok=True)
    ite.write_h5ad(path, compression="gzip")


def run_ot_ablation(adata, args, method, cf, history=None):
    method_dir = Path(args.out_dir) / method
    preweight = args.preweight_label if args.preweight_label in adata.obs else None
    cf, transport, ite, _ = estimate_treatment_effects(
        adata=adata,
        cf_matrix=cf,
        obs_label=args.obs_label,
        ref_label=args.ref_label,
        expr_label=args.expr_label,
        preweight_label=preweight,
        smoothness=args.smoothness,
        eps=args.sinkhorn_epsilon,
        expression_transform=args.expression_transform,
    )
    write_cf(cf, adata, method_dir / f"{method}_CF.h5ad", method, args)
    write_ite(ite, method_dir / f"{method}_ITE.h5ad", method, args)
    np.save(method_dir / f"{method}_transport.npy", transport.astype(np.float32))
    if history is not None:
        pd.DataFrame(history).to_csv(method_dir / f"{method}_loss.csv", index=False)
    return method_dir / f"{method}_ITE.h5ad"


def load_cf(path, adata):
    path = Path(path)
    if path.suffix == ".npy":
        cf = np.load(path)
    elif path.suffix == ".h5ad":
        cf = ad.read_h5ad(path).X
    else:
        raise ValueError("--full_cf must be a .npy or .h5ad file.")
    cf = np.asarray(cf, dtype=np.float32)
    if cf.shape[0] != adata.n_obs:
        raise ValueError("The full CF matrix does not match the AnnData object.")
    return cf


def run_nn_ablation(adata, args):
    if args.full_cf is None:
        raise ValueError("CANDID_NN requires --full_cf from a full CANDID run.")

    method = "CANDID_NN"
    method_dir = Path(args.out_dir) / method
    cf = load_cf(args.full_cf, adata)
    labels = adata.obs[args.obs_label].astype(str).to_numpy()
    expr_mask = labels == str(args.expr_label)
    ref_mask = labels == str(args.ref_label)

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(cf[ref_mask])
    match = nn.kneighbors(cf[expr_mask], return_distance=False).reshape(-1)

    expression = prepare_expression_matrix(adata, transform=args.expression_transform)
    ite_matrix = expression[expr_mask] - expression[ref_mask][match]
    ite = ad.AnnData(
        X=np.asarray(ite_matrix, dtype=np.float32),
        obs=adata.obs.loc[expr_mask].copy(),
        var=adata.var.copy(),
    )
    ite.obs_names = adata.obs_names[expr_mask]
    ite.obsm["X_embedding"] = cf[expr_mask] - cf[ref_mask][match]
    ite.obsm["X_ari"] = make_ari_representation(ite_matrix, random_state=args.seed)
    ite.obsm["latent"] = cf[expr_mask]

    write_cf(cf, adata, method_dir / f"{method}_CF.h5ad", method, args)
    write_ite(ite, method_dir / f"{method}_ITE.h5ad", method, args)
    np.save(method_dir / f"{method}_match.npy", match.astype(np.int64))
    return method_dir / f"{method}_ITE.h5ad"


def evaluate(args, ite_files):
    adata = read_adata(args.adata)
    if args.response_label not in adata.obs:
        return
    rows = []
    for method, ite_file in ite_files.items():
        scores = evaluate_ite_file(
            ite_file,
            args.adata,
            condition_key=args.obs_label,
            perturbed_label=args.expr_label,
            response_key=args.response_label,
        )
        for metric, value in scores.items():
            rows.append([method, metric, value])
    if rows:
        pd.DataFrame(rows, columns=["method", "metric", "value"]).to_csv(
            Path(args.out_dir) / "ablation_metrics.csv", index=False
        )


if __name__ == "__main__":
    args = parse_arguments()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    adata = read_adata(args.adata)
    ite_files = {}

    if "wo_adv" in args.methods:
        cf, history = train_vae_cf(adata, args, linear=False)
        ite_files["CANDID_wo_adv"] = run_ot_ablation(adata, args, "CANDID_wo_adv", cf, history)

    if "linear" in args.methods:
        cf, history = train_vae_cf(adata, args, linear=True)
        ite_files["Linear_CANDID"] = run_ot_ablation(adata, args, "Linear_CANDID", cf, history)

    if "nn" in args.methods:
        ite_files["CANDID_NN"] = run_nn_ablation(adata, args)

    evaluate(args, ite_files)
    print(json.dumps({key: str(value) for key, value in ite_files.items()}, indent=2))
