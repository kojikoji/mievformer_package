"""calculate_wb_ez must reproduce the training-time embedding from unscaled coordinates."""
import numpy as np
import pytest
import torch

from mievformer import api


def _train(adata, model_path, batch_key=None):
    return api.optimize_nicheformer(
        adata,
        model_path,
        ngpu=1 if torch.cuda.is_available() else 0,
        batch_size=10,
        max_epochs=1,
        neighbor_num=5,
        latent_dim=5,
        cellrep_key='X_pca',
        batch_key=batch_key,
    )


@pytest.mark.parametrize('batch_key', [None, 'batch'])
def test_calculate_wb_ez_scales_coordinates_as_in_training(dummy_adata, tmp_path, batch_key):
    adata = dummy_adata
    adata.obsm['spatial'] = adata.obsm['spatial'] * 1000.0     # coordinates in arbitrary physical units
    coordinates = adata.obsm['spatial'].copy()
    fresh = adata.copy()
    model_path = str(tmp_path / 'model.pt')

    trained = _train(adata, model_path, batch_key=batch_key)
    scale = trained.uns['mievformer_spatial_scale']['scale']
    assert scale > 10                                           # the scaling is not a no-op in this test
    np.testing.assert_allclose(adata.obsm['spatial'], coordinates)   # training does not modify the input

    out = api.calculate_wb_ez(fresh, model_path, batch_key=batch_key, neighbor_num=5, latent_dim=5, cellrep_key='X_pca')
    np.testing.assert_allclose(out.obsm['e'], trained.obsm['mievformer_raw_e'], atol=1e-5)
    np.testing.assert_allclose(fresh.obsm['spatial'], coordinates)   # the caller's coordinates are not modified

    # coordinates that are already scaled give the same embedding
    scaled = dummy_adata.copy()
    scaled.obsm['spatial'] = coordinates / scale
    again = api.calculate_wb_ez(scaled, model_path, batch_key=batch_key, neighbor_num=5, latent_dim=5, cellrep_key='X_pca')
    np.testing.assert_allclose(again.obsm['e'], trained.obsm['mievformer_raw_e'], atol=1e-5)


@pytest.mark.parametrize('mode', ['auto', 'raw'])
def test_saved_per_sample_radius_and_normalised_coordinates_roundtrip(tmp_path, mode):
    """Saved cutoffs keep their original units after an h5ad round trip."""
    import anndata

    torch.manual_seed(21)
    rng = np.random.default_rng(21)
    a = anndata.AnnData(np.zeros((120, 1)))
    a.obs['slice'] = ['s2', 's1'] * 60
    a.obsm['spatial'] = rng.uniform(0, 2000, (120, 2))
    a.obsm['X_pca'] = rng.normal(size=(120, 6))
    opts = dict(batch_key='slice', neighbor_num=12, latent_dim=5, min_neighbors=2,
                radius={'s1': 310, 's2': 420, 'unused': 520}, max_neighbors=18)
    model = tmp_path / 'fit.pt'
    trained = api.optimize_nicheformer(
        a, model, ngpu=0, batch_size=32, max_epochs=1, ca_reference_num=24,
        ca_n_components=4, representation_mode=mode, **opts,
    )
    assert trained.uns['mievformer_neighbourhood']['radius'] == {'s1': 310, 's2': 420}
    output = tmp_path / 'fit.h5ad'
    trained.write_h5ad(output)
    key = trained.uns['mievformer_default_representation']['raw_embedding_key']
    for current_units in (False, True):
        restored = anndata.read_h5ad(output)
        coordinates = restored.obsm['spatial'].copy()
        del restored.obsm[key]
        kwargs = opts.copy()
        if current_units:
            scale = restored.uns['mievformer_spatial_scale']['scale']
            kwargs['radius'] = {s: r / scale for s, r in opts['radius'].items()}
        api.calculate_wb_ez(restored, model, **kwargs)
        np.testing.assert_array_equal(restored.obsm['spatial'], coordinates)
        for name in (key, 'e', 'w_e', 'w_z', 'b_z'):
            np.testing.assert_allclose(restored.obsm[name], trained.obsm[name], atol=1e-5)


def test_refit_can_switch_from_multisample_ca_to_unconditioned_raw(tmp_path):
    import anndata

    rng = np.random.default_rng(517)
    torch.manual_seed(517)
    a = anndata.AnnData(np.zeros((120, 1)))
    a.obs['slice'] = ['s1', 's2'] * 60
    a.obsm['spatial'] = rng.uniform(0, 2000, (120, 2))
    a.obsm['X_pca'] = rng.normal(size=(120, 5))
    options = dict(batch_key='slice', neighbor_num=10, latent_dim=5)
    train = dict(ngpu=0, batch_size=32, max_epochs=1, ca_reference_num=24, ca_n_components=4)
    old = api.optimize_nicheformer(a, tmp_path / 'first.pt', **options, **train)
    path = tmp_path / 'second.pt'
    new = api.optimize_nicheformer(old, path, representation_mode='raw', batch_correct=False,
                                   **options, **train)
    assert 'reference_probability_ca' in old.obsm and 'batch_one_hot' in old.obsm
    assert 'batch_one_hot' not in new.obsm and 'mievformer_raw_e' not in new.obsm
    assert 'reference_probability_ca' not in new.obsm and 'reference_probability_ca' not in new.uns
    fresh = api.calculate_wb_ez(a, path, batch_correct=False, **options)
    for name in ('e', 'w_e', 'w_z', 'b_z'):
        np.testing.assert_allclose(new.obsm[name], fresh.obsm[name], atol=1e-5)
