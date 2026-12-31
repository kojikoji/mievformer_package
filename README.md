# mievformer

mievformer is a Python package that defines tissue microenvironments through
their probabilistic relationships with **continuous cell states**. From spatial
transcriptomics data, it learns which molecular states are enriched in each
local tissue context relative to their frequency across the tissue.

A masked self-supervised Transformer encodes neighboring cells' molecular
states and relative positions while hiding the central cell's state. The learned
conditional density ratio connects cellular heterogeneity to local tissue
organization, providing a common basis for niche identification and downstream
biological analysis.

## What you can analyze

- **Tissue niches**: Identify microenvironments from their relationships with
  continuous molecular states, without requiring cell-type labels for training.
- **Cell-state-dependent niche preferences**: Resolve variation within a cell
  population by comparing its cells' soft membership profiles across niches.
- **Conditional population probabilities**: Estimate how likely a target cell
  population is to occur in each local tissue context.
- **Gene expression associated with colocalization**: Relate those population
  probabilities to molecular variation within another cell population.
- **Multiple spatial slices**: Learn a shared niche representation with
  sample-conditioned modeling and spatial neighborhoods defined within each slice.

## Installation

```bash
pip install mievformer
```

## Documentation

See the [documentation](https://kojikoji.github.io/mievformer_package/index.html)
for the probabilistic framework, self-contained tutorials, and API reference.

## Quick start

Start with an AnnData object containing continuous cell-state representations
in `obsm['X_pca']` and coordinates in `obsm['spatial']`.

~~~python
import mievformer as mf

# Learn the context-state relationship, identify niches, and compute UMAP.
adata = mf.optimize_nicheformer(adata, model_path="model.pth")

# Describe each cell state's preferences across the inferred niches.
adata = mf.calculate_niche_density_ratio(adata)
adata = mf.calculate_niche_cluster_membership(adata)
~~~

For a population labeled `TypeA` in `obs['cell_type']`, estimate its conditional
probability alongside the other populations. Use the whole tissue before
selecting the cells for expression analysis.

~~~python
mf.estimate_population_probability(adata, cluster_key="cell_type", method="exact")
probabilities = adata.obsm["population_probability"]

# Relate TypeA-enriched contexts to expression variation within TypeB cells.
query = adata[adata.obs["cell_type"] == "TypeB"].copy()
corrs = mf.analyze_density_correlation(query, density_col="TypeA_density")
~~~

For large data, use `method="stratified", max_cell_num=1000, random_state=0`
to sample each population. Both methods give rows that sum to one. Call the
function once for all groups to use a shared reference draw. The older
`estimate_population_density` retains the independent estimator by default
for reproducing previous analyses. Its estimates need not sum to one.

For multiple slices, supply the sample column when training:

~~~python
adata = mf.optimize_nicheformer(
    adata,
    model_path="multibatch_model.pth",
    batch_key="sample",
)
~~~

Population estimates use all cells in the AnnData as their reference,
including across samples. To estimate probabilities within each sample,
apply the estimator separately to each sample after training. See the
[multi-sample example](https://github.com/kojikoji/mievformer_package/blob/v0.4.0/docs/tutorials/multi_batch.md).

### Spatial neighbourhood definition

The default context consists of the nearest `neighbor_num=100` cells,
including the centre. Distance limits use the input coordinates' units.
To compare alternatives, start both fits from the same original AnnData
and save each model separately.

~~~python
# Limit the nearest 100 cells by the 90th percentile of the 100th distance.
cutoff = mf.neighbour_distance_quantile(adata, k=100, q=0.9)
limited = mf.optimize_nicheformer(adata, model_path="limited.pth", max_dist=cutoff)

# Cap each radius-based neighbourhood at 200 cells.
r = mf.neighbour_distance_quantile(adata, k=100, q=0.5)
radial = mf.optimize_nicheformer(adata, model_path="radial.pth", radius=r, max_neighbors=200)
~~~

Each sample retains the centre and up to `min_neighbors=5` nearest other
cells even beyond the cutoff. Shorter contexts use masked padding. When
reconstructing a missing raw embedding with `calculate_wb_ez`, pass the
same options as for training. The returned training object retains the
original scale and distance settings in `uns`.

## License

MIT License
