"""Regression tests for model reuse, neighbourhoods and population probabilities."""
import anndata as ad
import numpy as np
import pytest
import torch

import mievformer as mf
from mievformer import nicheformer as nf
from mievformer import pipeline


def spatial_data(n, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(np.zeros((n, 1), dtype=np.float32))
    a.obsm["spatial"] = rng.uniform(0, 2000, (n, 2))
    a.obsm["X_pca"] = rng.normal(size=(n, 6))
    return a


def train(a, path, **options):
    return mf.optimize_nicheformer(
        a, str(path), ngpu=0, max_epochs=1, batch_size=32,
        ca_reference_num=30, ca_n_components=4, **options,
    )


def test_refit_on_returned_adata_uses_second_model(tmp_path):
    """Switch neighbourhoods on a fitted AnnData, one epoch per model."""
    torch.manual_seed(41)
    a = spatial_data(400)
    cutoff = mf.neighbour_distance_quantile(a, k=100, q=0.9)
    first = train(a, tmp_path / "one" / "m.pt", max_dist=cutoff)
    r = mf.neighbour_distance_quantile(first, k=100, q=0.5)
    model = tmp_path / "two" / "m.pt"
    second = train(first, model, radius=r, max_neighbors=200)
    # Recompute with exactly the inputs and units used for fitting the second model.
    clean = a.copy()
    clean.obsm["spatial"] = first.obsm["spatial"].copy()
    ref = mf.calculate_wb_ez(clean, str(model), radius=r, max_neighbors=200)
    key = "mievformer_raw_e"
    assert not np.array_equal(second.obsm[key], first.obsm[key])
    np.testing.assert_allclose(second.obsm[key], ref.obsm["e"], atol=1e-5)
    np.testing.assert_allclose(second.obsm["w_e"], ref.obsm["w_e"], atol=1e-5)


def test_radius_limit_is_local_to_each_sample(tmp_path):
    torch.manual_seed(33)
    a = spatial_data(520, 4)
    a.obs["sample"] = ["s1"] * 400 + ["s2"] * 120
    fit = train(a, tmp_path / "m.pt", batch_key="sample", neighbor_num=100,
                latent_dim=5, radius=5000, max_neighbors=200)
    # Each sample is inside a 2000 x 2000 square, so no cell is outside the radius.
    info = fit.uns["mievformer_neighbourhood"]
    assert info["realised_size_min"] == 120
    assert info["realised_size_max"] == 200
    assert info["realised_size_mean"] == pytest.approx((400 * 200 + 120 * 120) / 520)


def test_original_distance_limit_when_regenerating_raw_embedding(tmp_path):
    torch.manual_seed(41)
    a = spatial_data(400)
    path = tmp_path / "m.pt"
    opts = dict(neighbor_num=20, latent_dim=5, max_dist=100)
    fit = train(a, path, **opts)
    key = "mievformer_raw_e"
    ref = fit.obsm[key].copy()
    fresh = mf.calculate_wb_ez(a.copy(), str(path), **opts)
    np.testing.assert_allclose(fresh.obsm["e"], ref, atol=1e-5)
    # The result retains the scale and neighborhood settings from training.
    del fit.obsm[key]
    mf.calculate_wb_ez(fit, str(path), **opts)
    np.testing.assert_allclose(fit.obsm[key], ref, atol=1e-5)


def test_valid_cutoff_with_small_validation_split(tmp_path):
    a = spatial_data(100)
    a.obsm["spatial"] = np.random.default_rng(111).uniform(0, 1, (100, 2))
    fit = train(a, tmp_path / "m.pt", neighbor_num=100, max_dist=0.1)
    assert fit.uns["mievformer_neighbourhood"]["realised_size_min"] >= 6


def test_tied_positions_keep_central_cell_first():
    xy = np.c_[np.arange(300.), np.zeros(300)]
    xy[0] = xy[1]
    idx, _, _ = nf.distance_limited_neighbourhood(xy, max_dist=2, min_neighbors=5)
    np.testing.assert_array_equal(idx[:, 0], np.arange(300))


def test_inclusive_radius_on_regular_grid():
    xy = np.indices((20, 20)).reshape(2, -1).T
    a = spatial_data(400)
    a.obsm["spatial"] = xy.copy()
    expected = (((xy[:, None] - xy[None, :]) ** 2).sum(axis=2) <= 4).sum(axis=1)
    pipeline._scale_spatial_coordinates(a, None, (), 10)
    limits = pipeline._neighbourhood_limits(
        2, None, 200, 5, a.uns["mievformer_spatial_scale"]["scale"], ()
    )
    _, lengths, _ = nf.distance_limited_neighbourhood(a.obsm["spatial"], 10, **limits)
    np.testing.assert_array_equal(lengths, expected)


def scored():
    a = ad.AnnData(np.zeros((4, 1)))
    a.obs["label"] = ["A", "A", "B", "B"]
    a.obsm["w_e"] = np.ones((4, 1))
    a.obsm["w_z"] = np.array([0., 1., 2., 5.])[:, None]
    a.obsm["b_z"] = np.zeros((4, 1))
    return a


@pytest.mark.parametrize("kwargs", [{"chunk_size": -1}, {"method": "stratified", "max_cell_num": 0}])
def test_invalid_sizes_fail_before_writing(kwargs):
    a = scored()
    with pytest.raises(ValueError):
        mf.estimate_population_probability(a, "label", **kwargs)
    assert "population_probability" not in a.obsm


def test_probability_output_can_be_saved(tmp_path):
    a = scored()
    a.obs["label"] = ["B/T", "B", "A", "B"]
    a.write_h5ad(tmp_path / "before.h5ad")
    mf.estimate_population_probability(a, "label", write_obs=False)
    a.write_h5ad(tmp_path / "after.h5ad")
    b = ad.read_h5ad(tmp_path / "after.h5ad")
    np.testing.assert_allclose(b.obsm["population_probability"], a.obsm["population_probability"])


def test_joint_stratified_normalization():
    a = scored()
    state = np.random.get_state()
    try:
        np.random.seed(0)
        for group in ("A", "B"):
            mf.estimate_population_density(a, group, "label", method="stratified", max_cell_num=1)
        np.testing.assert_allclose(a.obs.A_density + a.obs.B_density, 1.0, atol=1e-12)
    finally:
        np.random.set_state(state)
    mf.estimate_population_probability(a, "label", method="stratified", max_cell_num=1, random_state=0)
    np.testing.assert_allclose(a.obsm["population_probability"].sum(axis=1), 1, atol=1e-12)


def test_rescaling_does_not_reorder_neighbours_tied_at_cap():
    a = spatial_data(400)
    a.obsm["spatial"] = np.indices((20, 20)).reshape(2, -1).T
    pipeline._scale_spatial_coordinates(a, None, (), 10, distance_limited=True)
    xy = a.obsm["spatial"].copy()
    cutoff = 10 / a.uns["mievformer_spatial_scale"]["scale"]
    expected = nf.distance_limited_neighbourhood(xy, 10, max_dist=cutoff)[0]
    pipeline._scale_spatial_coordinates(a, None, (), 10, distance_limited=True)
    actual = nf.distance_limited_neighbourhood(a.obsm["spatial"], 10, max_dist=cutoff)[0]
    np.testing.assert_array_equal(actual, expected)
