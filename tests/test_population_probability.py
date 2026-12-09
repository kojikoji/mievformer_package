import numpy as np
import pandas as pd
import anndata
import pytest
from scipy.special import logsumexp

from mievformer import api
from mievformer import workflow as wl


@pytest.fixture
def scored_adata():
    rng = np.random.default_rng(7)
    sizes = {"A": 150, "B": 100, "C": 45, "D": 5}
    labels = np.concatenate([[k] * v for k, v in sizes.items()])
    rng.shuffle(labels)
    n, d = len(labels), 8
    adata = anndata.AnnData(X=np.zeros((n, 1), dtype=np.float32),
                            obs=pd.DataFrame({"cell_type": pd.Categorical(labels)}, index=[f"c{i}" for i in range(n)]))
    adata.obsm["w_e"] = rng.normal(size=(n, d)).astype(np.float32)
    adata.obsm["w_z"] = rng.normal(size=(n, d)).astype(np.float32)
    adata.obsm["b_z"] = rng.normal(scale=0.5, size=(n, 1)).astype(np.float32)
    return adata


def dense_exact(adata, key="cell_type"):
    s = adata.obsm["w_e"].astype(np.float64) @ adata.obsm["w_z"].astype(np.float64).T + adata.obsm["b_z"].reshape(-1)[None]
    pops = list(adata.obs[key].cat.categories)
    lab = adata.obs[key].astype(str).to_numpy()
    lm = np.stack([logsumexp(s[:, lab == p], axis=1) for p in pops], 1)
    return pd.DataFrame(np.exp(lm - logsumexp(lm, axis=1, keepdims=True)), columns=pops, index=adata.obs_names)


def legacy_estimate_population_density(adata, group, cluster_key, max_cell_num=1000):
    """Verbatim copy of mievformer 0.3.0 workflow.estimate_population_density (reference for tests)."""
    group_idxs = np.where(adata.obs[cluster_key] == group)[0]
    total_group_num = len(group_idxs)
    total_num = adata.shape[0]
    if len(group_idxs) > max_cell_num:
        group_idxs = np.random.choice(group_idxs, max_cell_num, replace=False)
    ref_idxs = np.random.choice(np.arange(adata.shape[0]), max_cell_num, replace=False)
    group_ws = wl.gpu_prod(adata.obsm['w_e'], adata[group_idxs].obsm['w_z'].T) + adata[group_idxs].obsm['b_z'].flatten()
    ref_ws = wl.gpu_prod(adata.obsm['w_e'], adata[ref_idxs].obsm['w_z'].T) + adata[ref_idxs].obsm['b_z'].flatten()
    raw_density = np.exp(group_ws + np.log(len(ref_idxs)) - logsumexp(ref_ws, axis=1, keepdims=True)).mean(axis=1)
    return np.clip(raw_density * total_group_num / total_num, None, 1)


def test_exact_rows_sum_to_one_and_match_dense(scored_adata):
    api.estimate_population_probability(scored_adata, "cell_type", method="exact", chunk_size=64)
    p = scored_adata.obsm["population_probability"]
    np.testing.assert_allclose(p.sum(1).to_numpy(), 1.0, atol=1e-12)
    assert (p.to_numpy() >= 0).all() and (p.to_numpy() <= 1).all()
    np.testing.assert_allclose(p.to_numpy(), dense_exact(scored_adata).to_numpy(), atol=1e-5)
    assert "D_density" in scored_adata.obs and scored_adata.uns["population_probability"]["method"] == "exact"


def test_stratified_rows_sum_to_one_and_converge_to_exact(scored_adata):
    exact = dense_exact(scored_adata).to_numpy()
    errs = {}
    for m in (5, 40):
        e = []
        for seed in range(5):
            api.estimate_population_probability(scored_adata, "cell_type", method="stratified", max_cell_num=m, random_state=seed)
            p = scored_adata.obsm["population_probability"].to_numpy()
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12)
            assert (p >= 0).all() and (p <= 1).all()
            e.append(np.abs(p - exact).mean())
        errs[m] = np.mean(e)
    assert errs[40] < errs[5]
    # with max_cell_num >= every population size the stratified estimator is exact
    api.estimate_population_probability(scored_adata, "cell_type", method="stratified", max_cell_num=150, random_state=0)
    np.testing.assert_allclose(scored_adata.obsm["population_probability"].to_numpy(), exact, atol=1e-5)


def test_stratified_is_reproducible_with_random_state(scored_adata):
    api.estimate_population_probability(scored_adata, "cell_type", method="stratified", max_cell_num=10, random_state=3)
    a = scored_adata.obsm["population_probability"].to_numpy().copy()
    api.estimate_population_probability(scored_adata, "cell_type", method="stratified", max_cell_num=10, random_state=3)
    np.testing.assert_array_equal(a, scored_adata.obsm["population_probability"].to_numpy())


def test_independent_default_reproduces_legacy_function(scored_adata):
    np.random.seed(11)
    old = legacy_estimate_population_density(scored_adata, "A", "cell_type", max_cell_num=60)
    np.random.seed(11)
    api.estimate_population_density(scored_adata, group="A", cluster_key="cell_type", max_cell_num=60)
    np.testing.assert_array_equal(scored_adata.obs["A_density"].to_numpy(), old)
    # an integer random_state is equivalent to seeding the global state
    api.estimate_population_density(scored_adata, group="A", cluster_key="cell_type", max_cell_num=60, random_state=11)
    np.testing.assert_array_equal(scored_adata.obs["A_density"].to_numpy(), old)


def test_independent_clip_is_optional(scored_adata):
    api.estimate_population_density(scored_adata, "A", "cell_type", max_cell_num=20, random_state=1, clip=False)
    raw = scored_adata.obs["A_density"].to_numpy().copy()
    api.estimate_population_density(scored_adata, "A", "cell_type", max_cell_num=20, random_state=1, clip=True)
    np.testing.assert_allclose(scored_adata.obs["A_density"].to_numpy(), np.minimum(raw, 1))


def test_density_exact_equals_probability_column(scored_adata):
    api.estimate_population_density(scored_adata, "C", "cell_type", method="exact")
    np.testing.assert_allclose(scored_adata.obs["C_density"].to_numpy(), dense_exact(scored_adata)["C"].to_numpy(), atol=1e-5)


def test_independent_probability_rows_are_not_normalised(scored_adata):
    api.estimate_population_probability(scored_adata, "cell_type", method="independent", max_cell_num=20, random_state=0)
    s = scored_adata.obsm["population_probability"].sum(1).to_numpy()
    assert np.abs(s - 1).max() > 1e-3  # documented property: no normalisation over populations


def test_invalid_method_raises(scored_adata):
    with pytest.raises(ValueError):
        api.estimate_population_probability(scored_adata, "cell_type", method="subset")
    with pytest.raises(ValueError):
        api.estimate_population_density(scored_adata, "A", "cell_type", method="bogus")
