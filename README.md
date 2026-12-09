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

For a target population labeled `TypeA` in `obs['cell_type']`, estimate its
conditional probability in every cell's local context:

~~~python
adata = mf.estimate_population_density(
    adata,
    group="TypeA",
    cluster_key="cell_type",
    max_cell_num=min(1000, adata.n_obs),
)
# Estimates are stored in adata.obs['TypeA_density'].
# The default (method="independent") reproduces earlier releases; its values are not
# normalised across populations. For exact probabilities of all populations (rows sum to one):
# mf.estimate_population_probability(adata, cluster_key="cell_type", method="exact")

# Relate TypeA-enriched contexts to expression variation within TypeB cells.
query = adata[adata.obs["cell_type"] == "TypeB"].copy()
corrs = mf.analyze_density_correlation(query, density_col="TypeA_density")
~~~

For multiple slices, supply the sample column when training:

~~~python
adata = mf.optimize_nicheformer(
    adata,
    model_path="multibatch_model.pth",
    batch_key="sample",
)
~~~

### Spatial neighbourhood definition

By default each cell's context is its `neighbor_num=100` nearest cells
(including itself). Where cell density varies strongly, the context can
instead be limited by distance (units of `obsm['spatial']`); padded
positions are masked out of attention:

~~~python
# keep the 100 nearest cells but drop those farther than the 90th percentile
# of the distance to the 100th nearest cell (affects only sparse regions)
cutoff = mf.neighbour_distance_quantile(adata, k=100, q=0.9)
adata = mf.optimize_nicheformer(adata, model_path="model.pth", max_dist=cutoff)

# fixed-radius neighbourhoods, capped at 200 cells
r = mf.neighbour_distance_quantile(adata, k=100, q=0.5)
adata = mf.optimize_nicheformer(adata, model_path="model.pth", radius=r, max_neighbors=200)
~~~

In both cases the centre and its `min_neighbors=5` nearest cells are always
kept. The default fixed-size neighbourhood remains the recommended setting.

## License

MIT License
