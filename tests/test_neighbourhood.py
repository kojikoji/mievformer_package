"""Distance-limited spatial neighbourhoods (radius / max_dist options)."""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from mievformer import api
from mievformer import nicheformer as nf


def _data(n=300, d=8, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    pos = np.vstack([rng.normal(scale=1.0, size=(n // 2, 2)), rng.uniform(-15, 15, size=(n - n // 2, 2))])
    return z, pos


def _batch(ds, idx):
    items = [ds[i] for i in idx]
    return [torch.stack([item[k] for item in items]) for k in range(len(items[0]))]


def test_default_dataset_has_fixed_size_items():
    z, pos = _data()
    ds = nf.NicheDataSet(z, pos, neighbor_num=20)
    assert not ds.variable_length
    item = ds[0]
    assert len(item) == 2 and item[0].shape == (20, 8)


def test_lengths_follow_threshold_and_min_neighbors():
    _, pos = _data()
    idx, lengths, dist = nf.distance_limited_neighbourhood(pos, neighbor_num=40, max_dist=1.5, min_neighbors=5)
    expected = np.maximum((dist <= 1.5).sum(axis=1), 6)
    np.testing.assert_array_equal(lengths, expected)
    assert idx.shape == (300, 40)


@pytest.mark.parametrize("training", [False, True])
def test_padded_tokens_do_not_change_the_context(training):
    z, pos = _data()
    ds = nf.NicheDataSet(z, pos, neighbor_num=40, max_dist=1.5, min_neighbors=5)
    torch.manual_seed(0)
    model = nf.NicheFormer(input_dim=8, latent_dim=4, train_ds=ds, val_ds=None, kld_ld=0.0)
    model.train(training)
    idx = np.where(ds.neighbor_lengths.numpy() < ds.padded_len)[0][:32]
    zs, rel, mask = _batch(ds, idx)
    zs2, rel2 = zs.clone(), rel.clone()
    zs2[mask] = 50.0
    rel2[mask] = -50.0
    torch.manual_seed(1)
    e1, _, _ = model(zs, rel, mask)
    torch.manual_seed(1)
    e2, _, _ = model(zs2, rel2, mask)
    assert torch.allclose(e1, e2, atol=1e-5)


def test_masked_context_equals_truncated_context():
    z, pos = _data()
    ds = nf.NicheDataSet(z, pos, radius=1.5, max_neighbors=60, min_neighbors=5)
    torch.manual_seed(0)
    model = nf.NicheFormer(input_dim=8, latent_dim=4, train_ds=ds, val_ds=None).eval()
    lengths = ds.neighbor_lengths.numpy()
    idx = np.where(lengths < ds.padded_len)[0][:10]
    zs, rel, mask = _batch(ds, idx)
    with torch.no_grad():
        e_mask, _ = model.niche_encoder(zs.clone(), rel.clone(), key_padding_mask=mask)
        for row, i in enumerate(idx):
            L = int(lengths[i])
            e_trunc, _ = model.niche_encoder(zs[row:row + 1, :L].clone(), rel[row:row + 1, :L].clone())
            assert torch.allclose(e_mask[row], e_trunc[0], atol=1e-5)


def test_neighbour_distance_quantile(dummy_adata):
    value = api.neighbour_distance_quantile(dummy_adata, k=10, q=0.5)
    per_sample = api.neighbour_distance_quantile(dummy_adata, k=10, q=0.5, batch_key="batch")
    assert value > 0 and set(per_sample) == {"b1", "b2"}


def test_optimize_with_max_dist(dummy_adata, tmp_path):
    model_path = str(tmp_path / "maxdist_model.pt")
    ngpu = 1 if torch.cuda.is_available() else 0
    cutoff = api.neighbour_distance_quantile(dummy_adata, k=5, q=0.5)
    adata = api.optimize_nicheformer(
        dummy_adata, model_path, ngpu=ngpu, batch_size=10, max_epochs=1, neighbor_num=5,
        latent_dim=5, cellrep_key="X_pca", max_dist=cutoff, min_neighbors=2,
    )
    assert os.path.exists(model_path)
    record = adata.uns["mievformer_neighbourhood"]
    assert record["distance_limited"] and record["realised_size_min"] >= 3
    assert np.isfinite(adata.obsm["e"]).all()


def test_optimize_radius_requires_cap(dummy_adata, tmp_path):
    with pytest.raises(ValueError):
        api.optimize_nicheformer(dummy_adata, str(tmp_path / "m.pt"), ngpu=0, batch_size=10, max_epochs=1,
                                 neighbor_num=5, latent_dim=5, radius=0.1)


@pytest.mark.parametrize("options", [{}, {"max_dist": 1.0}])
@pytest.mark.parametrize("k", [1, 3, 8])
def test_coincident_cells_always_mask_the_query(options, k):
    # More cells share the same coordinates than fit in a short neighbourhood.
    z = np.arange(8)[:, None]
    pos = np.zeros((8, 2))
    pos[-1, 0] = 2
    ds = nf.NicheDataSet(z, pos, neighbor_num=k, **options)
    for i, indices in enumerate(ds.neighbor_idx):
        assert indices[0] == i
        assert len(np.unique(indices)) == k
        assert ds[i][0][0].item() == i
        if ds.variable_length:
            np.testing.assert_allclose(ds.neighbor_distances[i], np.linalg.norm(pos[indices] - pos[i], axis=1))


@pytest.mark.parametrize("options", [
    {"radius": {"large": 30., "small": 0.01}, "max_neighbors": 8},
    {"max_dist": {"large": 30., "small": 0.01}},
])
def test_per_sample_candidate_counts_and_padding(options):
    z = np.arange(1, 13)[:, None]
    pos = np.column_stack([z, np.zeros(len(z))])
    batch = np.repeat(["large", "small"], [10, 2])
    ds = nf.MultiNicheDataSet(z, pos, batch, neighbor_num=8, min_neighbors=5, **options)
    values, relative, one_hot, mask = _batch(ds, [0, 11])
    assert values.shape == (2, 8, 1)
    assert torch.equal(one_hot, torch.eye(2))
    assert (~mask).sum(dim=1).tolist() == [8, 2]
    assert values[1, :2, 0].tolist() == [12., 11.]
    assert not values[mask].any() and not relative[mask].any()


def test_minimum_clamped_only_for_small_splits():
    _, pos = _data(n=2)
    idx, lengths, _ = nf.distance_limited_neighbourhood(pos, neighbor_num=6, max_dist=1e-6, min_neighbors=5)
    assert idx.shape == (2, 2)
    np.testing.assert_array_equal(lengths, [2, 2])
    with pytest.raises(ValueError, match="min_neighbors"):
        nf.distance_limited_neighbourhood(pos, neighbor_num=5, max_dist=1e-6, min_neighbors=5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_roundoff_at_normalized_radius(dtype):
    xy = np.indices((20, 20)).reshape(2, -1).T + 100
    scale = 2.2
    normalized = (xy / scale).astype(dtype)
    _, lengths, _ = nf.distance_limited_neighbourhood(normalized, radius=2 / scale, max_neighbors=200)
    expected = (((xy[:, None] - xy[None, :]) ** 2).sum(axis=2) <= 4).sum(axis=1)
    np.testing.assert_array_equal(lengths, expected)
    # A genuinely smaller radius must still exclude points on the former boundary.
    _, lengths, _ = nf.distance_limited_neighbourhood(normalized, radius=1.999 / scale, max_neighbors=200)
    expected = (((xy[:, None] - xy[None, :]) ** 2).sum(axis=2) < 4).sum(axis=1)
    np.testing.assert_array_equal(lengths, expected)
