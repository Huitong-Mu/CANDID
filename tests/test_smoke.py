from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candid import estimate_treatment_effects, make_ari_representation, weighted_quantile


def _toy_adata() -> ad.AnnData:
    x = np.array(
        [
            [12.0, 3.0, 1.0, 0.0],
            [11.0, 4.0, 1.0, 0.0],
            [3.0, 12.0, 0.0, 2.0],
            [4.0, 11.0, 0.0, 2.0],
            [14.0, 4.0, 2.0, 0.0],
            [13.0, 5.0, 2.0, 0.0],
            [4.0, 14.0, 0.0, 3.0],
            [5.0, 13.0, 0.0, 3.0],
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "condition": ["ctrl", "ctrl", "ctrl", "ctrl", "stim", "stim", "stim", "stim"],
            "cell_type": ["A", "A", "B", "B", "A", "A", "B", "B"],
        },
        index=[f"cell{i}" for i in range(x.shape[0])],
    )
    var = pd.DataFrame(index=[f"gene{i}" for i in range(x.shape[1])])
    return ad.AnnData(X=x, obs=obs, var=var)


def test_weighted_quantile() -> None:
    values = np.array([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]], dtype=np.float32)
    weights = np.array([0.1, 0.8, 0.1])
    np.testing.assert_allclose(weighted_quantile(values, 0.5, weights), [1.0, 11.0])


def test_make_ari_representation_shape() -> None:
    rep = make_ari_representation(np.arange(24, dtype=np.float32).reshape(6, 4), n_pcs=3)
    assert rep.shape == (6, 3)
    assert np.isfinite(rep).all()


def test_estimate_treatment_effects_toy_data() -> None:
    adata = _toy_adata()
    cf = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [1.0, 0.0],
            [1.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [1.0, 0.1],
            [1.1, 0.1],
        ],
        dtype=np.float32,
    )
    _, transport, ite, ite_matrix = estimate_treatment_effects(
        adata,
        cf,
        obs_label="condition",
        ref_label="ctrl",
        expr_label="stim",
        preweight_label="cell_type",
        smoothness=1.0,
        eps=1e-2,
    )
    assert transport.shape == (4, 4)
    assert ite.shape == (4, 4)
    assert ite_matrix.shape == (4, 4)
    assert "X_ari" in ite.obsm
    assert np.isfinite(ite_matrix).all()


def test_simulation_test_dataset_metadata() -> None:
    dataset = ROOT / "data" / "test" / "adata14.h5ad"
    assert dataset.exists()

    adata = ad.read_h5ad(dataset)
    assert adata.shape == (5000, 1500)
    for column in ["Groups", "group", "Response_state"]:
        assert column in adata.obs
    assert set(adata.obs["Groups"].astype(str)) == {"1", "2"}


if __name__ == "__main__":
    test_weighted_quantile()
    test_make_ari_representation_shape()
    test_estimate_treatment_effects_toy_data()
    test_simulation_test_dataset_metadata()
    print("Smoke test passed.")
