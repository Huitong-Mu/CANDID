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




def test_replogle_recovery_cohort_and_readouts() -> None:
    from experiments.CANDID_runner import REPLOGLE_RECIPES, TRAINING, score_replogle

    assert set(REPLOGLE_RECIPES) == {
        "RPL3", "RPS3", "UBL5", "SF3B1", "TIMM9", "TIMM8A",
        "BUB1", "CDK1", "FBL", "GAR1", "POLR2A", "SUPT5H",
    }
    data = ad.AnnData(np.array([[1.0], [1.0], [5.0], [5.0]], dtype=np.float32))
    data.obs["split"] = "A"
    cf = np.array([[0.0], [1.0], [0.0], [1.0]])
    for target, (profile, _, _) in REPLOGLE_RECIPES.items():
        assert profile in TRAINING
        data.obs["perturbation"] = ["control", "control", target, target]
        score = score_replogle(data, cf, target)
        if target == "RPS3":
            assert 0 < score[0] < 0.5  # Shrinkage of the percentile difference.
        else:
            expected = 4.0 if target in {"BUB1", "TIMM8A"} else 0.5
            np.testing.assert_allclose(score, [expected])


def test_soft_sampling_has_balanced_marginals() -> None:
    from candid import soft_sampling_probabilities
    cost = np.array([[0.0, 0.08, 0.15], [0.1, 0.04, 0.0]])
    probabilities = soft_sampling_probabilities(cost)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(probabilities.mean(axis=0), 1 / 3, rtol=1e-6)


def test_dataset_b_truth_alignment_and_perfect_prediction() -> None:
    import pytest
    from experiments.evaluate_dataset_b import score_ite
    source = ad.AnnData(np.zeros((2, 3)),
        obs=pd.DataFrame(index=['a', 'b']), var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    x0 = np.array([[2, 4, 3], [5, 2, 3]], dtype=np.float32)
    x1 = np.array([[4, 1, 3], [1, 6, 3]], dtype=np.float32)
    source.layers['X0_true'] = x0
    source.layers['X1_true'] = x1
    truth = np.log1p(x1 / x1.sum(axis=1, keepdims=True) * 1e4) - np.log1p(x0 / x0.sum(axis=1, keepdims=True) * 1e4)
    prediction = ad.AnnData(truth, obs=source.obs.copy(), var=source.var.copy())
    prediction = prediction[['b', 'a'], ['g3', 'g1', 'g2']].copy()
    scores = score_ite(source, prediction)
    assert scores['RMSE'] == pytest.approx(0.0, abs=1e-12)
    assert scores['Cosine'] == pytest.approx(1.0, abs=2e-6)
    prediction.obs_names = ['b', 'unknown']
    with pytest.raises(ValueError, match='Unknown prediction cell IDs'):
        score_ite(source, prediction)


def test_dataset_a_fixed_clustering_protocol() -> None:
    import pytest
    from experiments.evaluation import fixed_kmeans_ari_nmi
    # Four separated response groups: labels are used for scoring only.
    centers = np.eye(4, dtype=np.float32) * 20
    x = np.repeat(centers, 8, axis=0)
    labels = np.repeat(np.arange(4), 8)
    scores = fixed_kmeans_ari_nmi(x, labels)
    assert scores['fixed_k'] == 4
    assert scores['ARI'] == pytest.approx(1.0)
    assert scores['NMI'] == pytest.approx(1.0)
    assert fixed_kmeans_ari_nmi(x, np.zeros(len(x)))['ARI'] == 0


def test_dataset_b_reference_paired_statistics() -> None:
    from experiments.evaluate_dataset_b import paired_wilcoxon
    detailed = pd.read_csv(ROOT / 'data/simulation/dataset_b_reference/counterfactual_truth_metrics_by_seed.csv')
    actual, differences = paired_wilcoxon(detailed)
    reference = pd.read_csv(ROOT / 'experiments/reference/wilcoxon_dataset_b.csv')
    keys = ['metric', 'comparator']
    actual = actual.set_index(keys).sort_index()
    reference = reference.set_index(keys).sort_index()
    assert actual.index.equals(reference.index)
    assert len(actual) == 18 and len(differences) == 180
    for column in ['mean_delta', 'p_two_sided', 'p_holm_within_metric']:
        np.testing.assert_allclose(actual[column], reference[column], rtol=1e-10, atol=1e-12)


def test_release_metadata_and_dependencies_are_consistent() -> None:
    import re
    from candid import __version__
    text = (ROOT / 'pyproject.toml').read_text()
    assert f'version = "{__version__}"' in text
    assert f'version: "{__version__}"' in (ROOT / 'CITATION.cff').read_text()
    deps = re.search(r'^dependencies = \[(.*?)\n\]', text, re.M | re.S).group(1)
    core = set(re.findall(r'"([^"\n]+==[^"\n]+)"', deps))
    reqs = {line.strip() for line in (ROOT / 'requirements.txt').read_text().splitlines() if line.strip() and not line.startswith('#')}
    env = {line.strip()[2:] for line in (ROOT / 'environment.yml').read_text().splitlines() if line.startswith('      - ')}
    assert core <= reqs == env
    assert 'POT==0.9.4' in core


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
