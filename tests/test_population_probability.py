import numpy as np
import pandas as pd
import anndata
import pytest
import torch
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


def test_stratified_group_defaults_share_reference_draw(scored_adata):
    api.estimate_population_probability(scored_adata, "cell_type", method="stratified",
                                        max_cell_num=3, random_state=0, write_obs=False)
    frame = scored_adata.obsm["population_probability"]
    for group in frame.columns:
        api.estimate_population_density(scored_adata, group, "cell_type", method="stratified", max_cell_num=3)
        np.testing.assert_array_equal(scored_adata.obs[f"{group}_density"], frame[group])
    columns = [f"{group}_density" for group in frame.columns]
    np.testing.assert_allclose(scored_adata.obs[columns].sum(axis=1), 1, atol=1e-12)


def test_independent_small_dataset_uses_available_cells(scored_adata):
    expected = dense_exact(scored_adata)
    api.estimate_population_probability(scored_adata, "cell_type", method="independent", random_state=7)
    np.testing.assert_allclose(scored_adata.obsm["population_probability"], expected, atol=1e-5)
    assert scored_adata.uns["population_probability"]["denominator_sample_size"] == scored_adata.n_obs
    api.estimate_population_density(scored_adata, "A", "cell_type", random_state=7)
    np.testing.assert_allclose(scored_adata.obs["A_density"], expected["A"], atol=1e-5)


def test_population_names_roundtrip_and_single_group_lookup(scored_adata, tmp_path):
    # A literal escape must not collide with the encoded name for B/T.
    labels = ["B", "B/T", "~422f54", "_index"]
    scored_adata.obs["cell_type"] = scored_adata.obs["cell_type"].cat.rename_categories(labels)
    expected = dense_exact(scored_adata)
    api.estimate_population_probability(scored_adata, "cell_type", key_added="probs")
    path = tmp_path / "probs.h5ad"
    scored_adata.write_h5ad(path)
    result = anndata.read_h5ad(path)
    meta = result.uns["probs"]
    assert meta["reference_scope"] == "all_input_cells"
    columns = dict(zip(meta["populations"], meta["population_columns"]))
    assert set(columns) == set(labels) and columns["B"] == "B"
    assert len(set(columns.values())) == len(labels)
    for label, column in columns.items():
        np.testing.assert_allclose(result.obsm["probs"][column], expected[label], atol=1e-5)
        np.testing.assert_allclose(result.obs[f"{column}_density"], expected[label], atol=1e-5)
    out = f"{columns['B/T']}_density"
    for method in ("independent", "stratified", "exact"):
        del result.obs[out]
        api.estimate_population_density(result, "B/T", "cell_type", method=method, random_state=1)
        np.testing.assert_allclose(result.obs[out], expected["B/T"], atol=1e-5)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_estimator_sizes_do_not_mutate_results(scored_adata, size):
    rng = np.random.RandomState(2)
    with pytest.raises(ValueError, match="chunk_size"):
        api.estimate_population_probability(scored_adata, "cell_type", chunk_size=size, method="stratified",
                                            max_cell_num=5, random_state=rng)
    assert rng.rand() == np.random.RandomState(2).rand()
    for method in ("independent", "stratified"):
        with pytest.raises(ValueError, match="max_cell_num"):
            api.estimate_population_probability(scored_adata, "cell_type", method=method, max_cell_num=size)
        with pytest.raises(ValueError, match="max_cell_num"):
            api.estimate_population_density(scored_adata, "A", "cell_type", method=method, max_cell_num=size)
    assert "population_probability" not in scored_adata.obsm
    assert "population_probability" not in scored_adata.uns
    assert list(scored_adata.obs) == ["cell_type"]


def test_reject_non_finite_scores_and_unsafe_output_keys(scored_adata):
    with pytest.raises(ValueError, match="key_added"):
        api.estimate_population_probability(scored_adata, "cell_type", key_added="bad/path")
    scored_adata.obsm["w_z"][0, 0] = np.nan
    with pytest.raises(ValueError, match="w_z"):
        api.estimate_population_probability(scored_adata, "cell_type")
    with pytest.raises(ValueError, match="w_z"):
        api.estimate_population_density(scored_adata, "A", "cell_type")
    assert "population_probability" not in scored_adata.obsm
    assert list(scored_adata.obs) == ["cell_type"]


@pytest.mark.parametrize("precision", ["highest", "medium"])
def test_estimator_preserves_matmul_precision(scored_adata, precision):
    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        wl.estimate_population_probability(scored_adata, "cell_type", device="cpu")
        assert torch.get_float32_matmul_precision() == precision
        np.testing.assert_allclose(scored_adata.obsm["population_probability"], dense_exact(scored_adata), atol=1e-5)
    finally:
        torch.set_float32_matmul_precision(original)


@pytest.mark.parametrize("precision, expected", [("highest", torch.float32), ("medium", torch.float64)])
def test_legacy_cuda_matmul_precision(monkeypatch, precision, expected):
    class LegacyMatmul:
        def __getattr__(self, name):
            raise AssertionError(f"Unknown attribute {name}")

    monkeypatch.setattr(torch.backends.cuda, "matmul", LegacyMatmul())
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: precision)
    assert wl._population_matmul_dtype("cuda") == expected


@pytest.mark.parametrize("precision, expected", [("ieee", torch.float32), ("tf32", torch.float64)])
def test_cuda_backend_precision_takes_precedence(monkeypatch, precision, expected):
    class Matmul:
        fp32_precision = precision

    monkeypatch.setattr(torch.backends.cuda, "matmul", Matmul())
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: pytest.fail("unexpected fallback"))
    assert wl._population_matmul_dtype("cuda") == expected
