# Release Notes

## Version 0.4.0 (2026)

### Spatial neighbourhoods

- `optimize_nicheformer` and `calculate_wb_ez` accept a fixed `radius`
  with a `max_neighbors` cap, or a `max_dist` cutoff on the nearest
  `neighbor_num` cells. Use a scalar or a dictionary of cutoffs by sample.
  `neighbour_distance_quantile` helps choose a cutoff in input coordinate units.
- The centre and its `min_neighbors` nearest other cells (default 5) are
  retained when available. Each sample and split uses its own available
  cells. Shorter contexts have masked padding. Points on the radius boundary
  are included within coordinate precision.
- Without distance limits the default remains a fixed number of nearest
  cells. The centre now always occupies the masked position, even when
  cells share coordinates. The fitted object records the neighbourhood
  settings and realised sizes in `uns['mievformer_neighbourhood']`.

### Conditional population probabilities

- Use `estimate_population_probability` once for all populations.
  `method="exact"` (default) uses all supplied cells as references.
  `"stratified"` samples up to `max_cell_num` per population. These methods
  normalise each row to one. `"independent"` gives unclipped legacy estimates
  that may exceed one and need not sum to one.
- Both population functions use the cells in the supplied AnnData as a
  pooled reference. To obtain a within-sample reference, run the estimator
  on each sample after fitting. See the [multi-sample tutorial](tutorials/multi_batch.md).
- The single-group `estimate_population_density` keeps the independent
  estimator, clipping at one and NumPy's global random state by default.
  Its new stratified mode uses seed 0 when no seed is provided so that
  repeated calls on the same input use consistent references. A shared
  integer seed gives reproducible draws across both APIs.
- Sample sizes are capped by the available cells. Invalid block sizes
  and sampling counts raise before results are written. The joint estimator
  records original labels and H5AD-safe column names in `uns[key_added]`
  and stores its DataFrame in `obsm[key_added]`. Both functions use the
  same safe names for the optional `obs` columns.
- Population estimation also works on PyTorch 2.0 CUDA backends that
  lack the newer `fp32_precision` setting. It preserves the caller's
  matrix multiplication precision.

### Model reuse

- Refitting a training result replaces the previous raw embedding, weights
  and standard representation with outputs from the new model.
- When the raw embedding is absent, `calculate_wb_ez` scales coordinates
  on a copy using the mean of the within-sample k-th neighbour distances.
  Reusing the original cutoffs on the normalised training result also
  reuses its recorded scale. The caller's coordinates are unchanged.
- Multi-sample refits preserve row order when previous score arrays are
  one-dimensional. If roundoff makes a requested CA eigenvalue non-positive,
  the single-sample fit retries with a double-precision singular value
  decomposition. A genuinely deficient rank still raises an error.

## Version 0.3.0 (2026)

### Changed

- `optimize_nicheformer` now uses reference-probability correspondence analysis
  (CA) as the standard representation for neighbors, UMAP, and Leiden niche
  clustering.
- `obsm['e']` now aliases the standard CA scores. The former neural-network
  embedding is retained in `obsm['mievformer_raw_e']`.
- `batch_correct` now defaults to `auto`: it is enabled when `batch_key`
  identifies multiple samples.

### Added

- Single-slice reference-probability CA with deterministic reference sampling,
  automatic dimension selection, and reusable AnnData artifacts.
- Sample-conditional CA for multiple spatial slices, including balanced
  reference blocks, equal per-sample probability mass, and strict validation
  of the persisted one-hot mapping.
- Self-contained single-slice and multi-batch tutorials.
- `representation_mode='raw'` as an explicit legacy comparison mode.
- Direct `igraph` and `leidenalg` dependencies for the standard Leiden
  clustering step.

### Removed

- The experimental `mievformer.cci.binary_cci` module and its colocated test
  module have been removed.

### Compatibility

- Existing single-slice state dictionaries remain loadable.
- Existing h5ad files are not rewritten automatically. Re-run
  `optimize_nicheformer` to create the 0.3 standard representation contract.
- Multi-slice CA never silently falls back to ordinary CA when its exact model
  or conditioning metadata is missing.

## Version 0.2.0 (2026)

### Changed (Breaking — API rename for semantic clarity)

The API now names functions after the quantities they actually compute:

- `calculate_spatial_distribution` → `calculate_niche_density_ratio`. The function computes, per cell and per reference niche, a softmax over `log p(e|z) − log p(e)` — i.e. a density ratio p(e|z)/p(e) of the environment given the cell state versus its marginal. Docstring now states this explicitly.
- `aggregate_dist_e` → `calculate_niche_cluster_membership`. The output is a per-cell soft membership over niche clusters (which niche cluster each cell most likely belongs to).
- `analyze_niche_composition` → `analyze_niche_membership`.
- Internal helpers `cluster_niche_composition` / `visualize_niche_composition` renamed to `cluster_cells_by_niche_membership` / `plot_niche_membership_clustermap`.
- Old names are **removed** (no deprecation aliases). Update call sites to the new names.

### Fixed

- `analyze_niche_membership` previously called the clustermap function twice when `file_path` was provided.

### Preserved

- `adata.obsm['dist_e']`, `adata.uns['dist_e']`, `adata.obsm['dist_e_agg']`, and `adata.obs['niche_composition_cluster']` keys are unchanged, so existing h5ad artifacts and downstream figure scripts continue to work.

### Added

- `mievformer.__version__` attribute.

## Version 0.1.0 (2025)

Initial release of Mievformer.

### Features

- **Core Model Functions**
  - `optimize_nicheformer`: Train the Mievformer model with masked self-supervised learning
  - `calculate_wb_ez`: Calculate weight and bias terms for downstream analysis

- **Distribution Analysis** *(renamed in 0.2.0; original names shown)*
  - `calculate_spatial_distribution`: Compute spatial distribution of cells across microenvironments
  - `aggregate_dist_e`: Aggregate distribution embeddings

- **Downstream Analysis** *(renamed in 0.2.0; original names shown)*
  - `estimate_population_density`: Estimate cell population density in microenvironments
  - `analyze_density_correlation`: Analyze correlation between density and gene expression
  - `analyze_niche_composition`: Cluster and visualize niche composition

### Documentation

- Comprehensive API reference
- Getting started tutorial
- Methodology overview
