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
