# Data hand-off: Members 1 and 2

The real data and the synthetic data are ready to use. This page explains how to
set them up, what each file is for, and which synthetic data to use.

## Setup

1. Pull the latest code from the `member-1-2` branch.
2. Download the zip: [add drive link]
3. Unzip it into `ICT3214-SA-2\artifacts\`, so you end up with `artifacts\graph\`,
   `artifacts\splits\`, `artifacts\synth\` and so on.
4. Check that the top of `artifacts\data_report.md` shows a fingerprint starting with
   `d07a1eec7eb8ae93`. If it doesn't, download the zip again before training or
   reporting anything. All detectors must be compared on the same data.

`artifacts\` is not on GitHub, so the zip is the only way to get these files without
rebuilding them.

## What's in `artifacts\`

| Folder or file | What it is | Who needs it |
|---|---|---|
| `graph\` | Real Bitcoin transaction graph: features, edges, labels, time steps | Members 3, 4, 5, 6 |
| `splits\` | Real train, validation and test sets | Members 3, 4, 6 |
| `synth\<method>\` | Real data plus synthetic training rows | Members 3, 4 |
| `synth\validation_report.md` | Quality results for the synthetic data | Members 3, 4, 6 |
| `synth\plots\` | Quality charts | Member 6 |
| `wallets\` | Wallet graph with real addresses | Member 5 |
| `wallet_tx_index.parquet` | Links transactions to wallets | Member 5 |
| `feed_addresses.parquet` | Threat-feed addresses with their details | Member 5 |
| `address_index.parquet` | Address lookup for the transaction graph; feed matches are empty because its ids are anonymised | Member 5: use `wallets\address_index.parquet` for direct matches |
| `data_report.md` | Dataset stats and fingerprint | Everyone |

Anything in `synth\` came from Member 2. Everything else came from Member 1.

## How to load it

```python
from bfp.data import io as dio

# real data
g = dio.load_graph("artifacts/graph")
s = dio.load_split("artifacts/splits")

# real + synthetic: change the path
g = dio.load_graph("artifacts/synth/smote/graph")
s = dio.load_split("artifacts/synth/smote/splits")

# PyTorch Geometric: pip install torch torch-geometric
data = dio.to_pyg(g, s)
```

This is for scripts. Inside the `bfp` packages, load the files with numpy or pandas
instead, because the README only allows imports from `bfp.contracts`.

## Which synthetic data to use

| Your model | Use | Why |
|---|---|---|
| Random Forest, Isolation Forest (Member 3) | `smote` | Closest to the real data |
| GraphSAGE (Member 3) | `graphsmote` | Its synthetic rows are connected to the graph |
| Subgraph-contrastive, temporal models (Member 4) | Real data or `graphsmote` | `digress` is experimental only, because its quality was weak |

- Don't use `smote`, `ctgan` or `tvae` for GNNs, because their synthetic rows have no
  edges.
- Ignore the TVAE recommendation in `validation_report.md`. It was chosen on a tiny
  score change and ignores quality, and TVAE is the easiest method to spot as fake.

## How to test it

Train once on the real data and once on the synthetic version, then compare illicit
AUPRC. The validation and test sets are identical in both and contain only real data.
Please tell Members 1 and 2 whether it helps, hurts or makes no difference.

## Important

- **Labels:** `1` illicit, `0` licit, `-1` unknown. Keep `-1` out of training loss and
  scoring.
- **`pos_weight`:** use 8.19 on real data. With synthetic data, recalculate it from that
  training split. It's about 3.0 for `smote` and `graphsmote`.
- **`provenance`:** `0` is real and `1` is synthetic.
- **Splits:** train on time steps 1-29, validate on 30-34, test on 35-49.
- **Wallet graph:** use it for attribution only, because it isn't leak-free like the
  transaction graph. Its fingerprint starts with `76675f92a04035c4`.

## Notes for specific members

**Member 5:** only 11 of the 12,807 feed addresses appear in Elliptic++, and none of
those wallets are labelled illicit. The README's real-address fallback will probably be
needed for the attribution demo.

**Member 4:** Elliptic2 isn't built yet, as it's waiting on data access. When it is, it
will contain the labelled subgraphs only, not the full background graph. `torch-sparse`
failed to install on Python 3.14, so use an older Python such as 3.11 if you need
PyG-Temporal.

## More detail

- [DATA.md](DATA.md): file formats, data dictionary and how the data was built
- [SYNTH.md](SYNTH.md): how the synthetic data was generated and validated
