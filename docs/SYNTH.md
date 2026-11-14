# Member 2 - Synthetic data README

Everything in `bfp/synth/` plus `scripts/run_synth.py`. Needs Member 1's
`artifacts/graph` + `artifacts/splits`.

```bash
pip install -e .[synth]                      # SDV (CTGAN/TVAE, pulls PyTorch) + matplotlib
python scripts/run_synth.py                  # all methods from configs/default.yaml
python scripts/run_synth.py --methods smote graphsmote digress   # skip the slow GANs
```

## Methods

| Method | Class | Output | Use it for |
|---|---|---|---|
| SMOTE [Chawla 2002] | `SmoteGenerator` | feature rows, no edges | Random Forest / Isolation Forest |
| GraphSMOTE [Zhao 2021] | `GraphSmoteGenerator` | nodes **+ edges** into the real graph | GraphSAGE / any node-level GNN |
| CTGAN [Xu 2019] | `CtganGenerator` (SDV) | feature rows + time step, no edges | RF; tabular comparison |
| TVAE [Xu 2019] | `TvaeGenerator` (SDV) | feature rows + time step, no edges | RF; tabular comparison |
| DiGress [Vignac 2023] | `DiGressGenerator` | whole labelled laundering **subgraphs** (+ typology, subgraph ids) | subgraph-contrastive / temporal GNN; the bonus deliverable |
| AMLSim / IBM AMLworld | `load_amlsim`, `load_amlworld` | account graphs from the simulators' CSVs | external simulated benchmark (`--amlsim`, `--amlworld`) |
| Typology simulator | `TypologySimulator` | fan-in / fan-out / cycle / scatter-gather / peel-chain digraphs | controlled sanity check of DiGress conditioning |

All generators: `fit(train_view(graph, split))` then `generate(n)`; every row is
stamped `SYNTHETIC`; `generate` before `fit` raises `GeneratorNotFittedError`; no
output row is byte-identical to any real row; a synthetic node's time step is the
latest of its source rows (never earlier); seeds make runs reproducible.

### Implementation notes (state these in the report)

* **GraphSMOTE** - the original trains a GraphSAGE encoder jointly with the classifier.
  Ours uses a parameter-free SGC propagation encoder `[X, AX, A^2X]` + PCA so one
  augmented graph serves every detector; the SMOTE-in-embedding-space step and a
  learned edge generator (logistic link predictor on embedding pairs, thresholded)
  follow the paper. New nodes connect only inside their own time step (Elliptic invariant).
* **DiGress** - the discrete diffusion is the paper's: categorical node types
  (illicit / licit / unknown) and pair types (none / i->j / j->i), marginal transition
  matrices with a cosine schedule, x0-prediction and the closed-form posterior for
  reverse sampling, typology conditioning. The denoiser is two MLPs over
  permutation-equivariant structural features (degrees, neighbour types, common
  neighbours, directed 2-paths, triangles, shortest-path distance, components)
  instead of a graph transformer - CPU-only and fast at <= 12 nodes. Training
  subgraphs = 2-hop neighbourhoods (illicit-first) around train-labelled illicit nodes,
  each labelled with a typology heuristic (`classify_typology`). Node features are
  interpolated between real training-window rows of the same type and nearest degree.
* **CTGAN/TVAE** - fitted on the real train-illicit rows (+ time step as a categorical
  column). With 165 features CTGAN's mode-specific normalisation creates ~1.8k columns;
  SDV's PerformanceAlert is captured into `synthetic_meta.json:fit_notes`.

## Validation (not "by eye")

`DistributionValidatorImpl.mmd` - Gaussian-RBF MMD (median-heuristic bandwidth);
`.wasserstein1` - exact 1-D earth mover's distance, in units of the real std
(per-column mean for matrices). `run_synth.py` holds out 20% of the real
train-illicit nodes (and 20% of DiGress's real subgraphs) from fitting and compares:

* feature space: MMD, W1 and a classifier two-sample test (C2ST AUC, 0.5 = indistinguishable);
* structure: MMD / W1 of degree and clustering-coefficient distributions -
  GraphSMOTE nodes vs held-out real illicit nodes; DiGress subgraphs vs held-out real
  subgraphs; tabular methods are reported as n/a (they create isolated nodes);
* DiGress sample quality: validity (weakly connected, >=1 illicit node), uniqueness,
  novelty (WL-hash not in training set), typology match;
* every metric next to the **real-vs-real noise floor**; read the "MMD / floor" column -
  an absolute threshold below the floor cannot be met even by real data;
* ablation probe: RandomForest on `[x, mean-neighbour x]`, val illicit AUPRC with vs
  without each augmentation (first signal; Members 3/4 confirm with their models).

## Outputs for Members 3 & 4

```
artifacts/synth/<method>/graph/   same format as artifacts/graph (real + synthetic rows; provenance 1 = synthetic)
artifacts/synth/<method>/splits/  same val/test as Member 1; synthetic ids added to train only
artifacts/synth/<method>/synthetic_meta.json   parents (SMOTE-family), subgraph_ids + typologies (DiGress)
artifacts/synth/validation_report.md / .json   tables + the recommendation of which method to use where
artifacts/synth/plots/*.png                    degree / clustering histograms, feature-MMD bar chart
```

Point your loader at `artifacts/synth/<method>` instead of `artifacts` - nothing else
changes. Evaluate on val/test exactly as before (they contain no synthetic rows).
The default target ratio is 1:3 in train (`synth.target_ratio`); the real train ratio
is ~1:9 (see Member 1's `data_report.md`).

## Measured on this machine (mock data - plumbing check only, NOT results)

Mock `elliptic`, 6.3k nodes: SMOTE <0.1 s, GraphSMOTE ~1 s, CTGAN ~30 s and TVAE ~25 s
(100 epochs), DiGress ~70 s fit + ~1 s sampling. On 400 clean simulator typologies
(T=40) the DiGress conditioning reproduces the requested typology for 73% (peel
chain), 92% (fan-out), 97% (fan-in), 43% (scatter-gather) and 95% (cycle) of samples
- mean 80% vs ~17% chance - so the model learns typology-specific structure;
scatter-gather is the weakest (often generated as a fan-out).
