API Reference
=============

Mievformer learns the probabilistic relationship between continuous cell states
and local tissue contexts. The functions below identify niches and use the same
learned relationship to characterize niche preferences, estimate conditional
population probabilities, and analyze associated gene expression.

Core Model Functions
--------------------

``optimize_nicheformer`` trains the model, evaluates reference cell-state
profiles, and computes the niche representation, neighbors, UMAP, and niche
clusters. Multiple values in ``batch_key`` automatically enable
sample-conditioned training. Score-function weights for downstream analysis
are calculated during optimization; ``calculate_wb_ez`` can reload them from
an existing model.

.. autofunction:: mievformer.optimize_nicheformer

.. autofunction:: mievformer.calculate_wb_ez

.. autofunction:: mievformer.neighbour_distance_quantile


.. _niche-membership:

Niche Density Ratio and Membership
----------------------------------

These functions use density-ratio-based Bayesian inversion to characterize
which niches are preferred by a cell's molecular state. The probabilistic
formulation is described in :doc:`overview`.

``calculate_niche_density_ratio`` stores scores normalized over sampled
reference contexts in ``obsm['dist_e']``. By default, reference contexts are
sampled equally from niche clusters exceeding ``min_ratio``, rather than in
proportion to their tissue abundance. ``calculate_niche_cluster_membership``
then averages those scores within each reference cluster and stores the relative
membership profile in ``obsm['dist_e_agg']``. Its rows generally do not sum to
one. These profiles support comparison and clustering of niche preferences;
they are not directly the tissue-prior-weighted posterior cluster probabilities
defined in the overview. That interpretation requires accounting for reference
sampling, niche prior weights, and normalization.

.. autofunction:: mievformer.calculate_niche_density_ratio

.. autofunction:: mievformer.calculate_niche_cluster_membership


Downstream Analysis
-------------------

Use ``estimate_population_probability`` once to compare all populations
under the same reference distribution. The exact and stratified methods
give rows that sum to one. Both population functions pool all cells supplied,
even when the model was trained with a sample column. For a separate
reference per sample, see :doc:`tutorials/multi_batch`.

The single-group function ``estimate_population_density`` retains its
historical name and defaults to independent sampling for reproducibility.
Its estimates need not sum to one. The suffix ``_density`` refers to a
conditional population estimate, not a count per unit area.

``analyze_density_correlation`` relates those estimates to expression in the
cells supplied to it. Restricting the input to a query population identifies
expression variation associated with target-enriched contexts within that
population. ``analyze_niche_membership`` groups cells by their relative niche
membership profiles and visualizes them.

.. autofunction:: mievformer.estimate_population_density

.. autofunction:: mievformer.estimate_population_probability

To look up a label containing a slash after saving and reloading an H5AD file,
use the column mapping stored alongside the estimates.

.. code-block:: python

   info = adata.uns["population_probability"]
   columns = dict(zip(info["populations"], info["population_columns"]))
   values = adata.obsm["population_probability"][columns["B/T"]]

.. autofunction:: mievformer.analyze_density_correlation

.. autofunction:: mievformer.analyze_niche_membership


Representation and Stored Outputs
---------------------------------

As one step in constructing the niche representation, the workflow applies
correspondence analysis (CA) to reference cell-state probability profiles before
computing neighbors, UMAP, and Leiden clusters. With multiple samples, profiles
are normalized separately within sample-conditioned reference blocks, with
balanced sampling and equal probability mass per sample.

.. list-table:: Outputs of ``optimize_nicheformer``
   :header-rows: 1
   :widths: 45 55

   * - AnnData key
     - Meaning
   * - ``obsm['e']``
     - Standard niche representation, also stored in ``obsm['reference_probability_ca']``
   * - ``obsm['mievformer_raw_e']``
     - Context embedding produced by the neural network
   * - ``obsm['X_umap']``
     - UMAP of the standard niche representation
   * - ``obs['leiden_e']``
     - Inferred niche labels
   * - ``obsm['w_e']``, ``obsm['w_z']``, ``obsm['b_z']``
     - Score-function terms used for density-ratio-based analysis
   * - ``uns['mievformer_default_representation']``
     - Processing strategy and provenance
   * - ``uns['reference_probability_ca']``
     - Reference selection, transformation basis, and probability audits

``ca_reference_num`` controls the reference set size (adaptive up to 1,000 by
default), and ``ca_n_components`` controls the representation dimension
(automatic by default). ``representation_mode='raw'`` selects the legacy raw
embedding for method comparisons. Standard multi-slice analysis requires
``batch_correct='auto'`` or ``True`` and retains the sample mapping in
``obsm['batch_one_hot']`` and ``uns['mievformer_batch_contract']``.
