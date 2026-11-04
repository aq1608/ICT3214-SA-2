# Member 1 - Data pipeline README + data dictionary

Everything in `bfp/data/` plus `scripts/fetch_data.py` and `scripts/build_data.py`.
One command rebuilds the exact graph, splits and address index from raw files.

## 1. Get the raw data

```bash
python scripts/fetch_data.py            # CTI feeds + tries Kaggle / gdown for the datasets
python scripts/fetch_data.py --verify   # re-hash every file against data/raw/MANIFEST.json
```

| Source | Where it goes | How |
|---|---|---|
| Elliptic (Kaggle `ellipticco/elliptic-data-set`) | `data/raw/elliptic/` | `kaggle` CLI (needs `~/.kaggle/kaggle.json`) or manual download |
| Elliptic++ (Google Drive, link in github.com/git-disl/EllipticPlusPlus) | `data/raw/ellipticpp/` | `gdown --folder` or manual; keep the `Transactions Dataset/` and `Actors Dataset/` folders |
| Elliptic2 | `data/raw/elliptic2/` | request form at elliptic.co/elliptic2 (manual) |
| OFAC SDN + XBT list, Ransomwhere, CryptoScamDB | `data/raw/feeds/` | automatic |

Folders are searched recursively, so Kaggle/Drive zips can be unzipped as-is.
`MANIFEST.json` records URL + SHA-256 + time for every file: feeds change daily,
so commit the manifest (never the data) and re-verify before reporting numbers.

**Tip:** to attribute *transactions*, copy (or symlink) Elliptic++'s
`Actors Dataset/AddrTx_edgelist.csv` and `TxAddr_edgelist.csv` next to the Elliptic
files - the builder then adds the wallet->transaction map (txIds are identical
across Elliptic and Elliptic++).

## 2. Build

```bash
python scripts/build_data.py                         # dataset/paths from configs/default.yaml
python scripts/build_data.py --dataset elliptic++wallets --out artifacts/wallets
python scripts/build_data.py --dataset elliptic2 --raw data/raw/elliptic2 --out artifacts/elliptic2
python scripts/build_data.py --verify                # builds twice, fails unless byte-identical
```

No real data yet? `python -m bfp.data.mock --out data/mock` writes schema-faithful
**mock** files for every dataset and feed; `python scripts/build_data.py --raw
data/mock/elliptic --feeds data/mock/feeds` then runs end-to-end. Mock numbers are
never results.

## 3. What gets written (`artifacts/`)

```
graph/edge_index.npy        int64 (2,E)   directed src->dst payment flow, deduplicated, no self loops
graph/node_features.npy     float32 (N,F)
graph/time_step.npy         int32 (N,)    1..49 (Elliptic); 0 for Elliptic2
graph/labels.npy            int8 (N,)     1 illicit, 0 licit, -1 unknown
graph/node_ids.npy          int64 (N,)    0..N-1, assigned in sorted raw-id order
graph/provenance.npy        int8 (N,)     0 REAL, 1 SYNTHETIC
graph/node_map.parquet      node_id, raw_id (txId / address / clId), time_step, label
graph/edge_list.csv         src, dst (human-readable copy)
graph/feature_names.json    F names
graph/meta.json             build config, cleaning counts, class imbalance, per-time-step counts,
                            source-file SHA-256, per-array SHA-256 and a graph fingerprint
graph/wallet_tx_map.parquet (tx graphs + Elliptic++ actor files) address, node_id, direction in/out
graph/subgraph_membership.parquet (Elliptic2) node_id, ccId, ccLabel
splits/{train,val,test}_nodes.npy + split.json (rule, seed, counts, time ranges, SHA-256)
address_index.parquet       canonical_address, node_id, feed_key
wallet_tx_index.parquet     wallet_tx_map + canonical_address (feed matching for tx graphs)
feed_addresses.parquet      every parsed feed row with its context (family / category / currency)
data_report.md / .json      dataset statistics, imbalance, split table, feed coverage
```

Load from any package with plain numpy/pandas (packages must only import
`bfp.contracts`); integration scripts can use `bfp.data.io.load_graph`,
`load_split`, `to_pyg`, `to_networkx`.

```python
from bfp.data import io as dio
g = dio.load_graph("artifacts/graph"); s = dio.load_split("artifacts/splits")
data = dio.to_pyg(g, s)        # x, edge_index, y (-1 unknown), time_step, train/val/test masks
```

## 4. Rules (what makes it leak-free and reproducible)

* **Node ids** are contiguous 0..N-1 in sorted raw-id order (numeric txId / clId,
  lexicographic address). Rebuilding from the same files gives byte-identical arrays.
* **Temporal split** (`configs/default.yaml`): train t <= 29, val 30-34, test 35-49.
  Test = Weber et al.'s test set (35-49), so illicit F1 is comparable with the
  published 0.796. Tune on val, then refit on 1-34 for the final number.
  Only labelled nodes are in a split; unknown nodes remain in the graph for message
  passing. `LeakageError` if cut points leave a split empty, are out of order, or a
  synthetic node lies beyond the training window. Elliptic edges never cross time
  steps, so the split cuts no edges (verified in `split.json`).
* **Feature statistics** (imputation medians, z-scores) are fitted on t <= t_train_end only.
  Elliptic ships pre-standardised features, so `normalize: auto` leaves them unchanged;
  wallet / Elliptic2 features get signed-log1p + z-score.
* **Elliptic2** has no timestamps -> random 80/10/10 split *by subgraph*, stratified by
  label; nodes shared by subgraphs in different splits are excluded.
* **Class imbalance** - use the counts in `data_report.md`, not the brief's 1:50-1:200.
  Published: Elliptic illicit:licit = 4,545:42,019 = **1:9.2** among labelled nodes
  (1:44.8 against all nodes); Elliptic++ wallets 1:17.6 (1:57.7); Elliptic2 subgraphs
  2,763:119,047 = 1:43.1. Use `pos_weight = licit/illicit` of the *train* split.

## 5. Dataset address check (done)

| Dataset | Node key | Real Bitcoin addresses? |
|---|---|---|
| Elliptic | anonymised integer `txId` | **No** |
| Elliptic++ transactions | same `txId` | No |
| Elliptic++ actors (`wallets_*.csv`, `AddrAddr/AddrTx/TxAddr_edgelist.csv`) | wallet `address` | **Yes** - real Base58 addresses, e.g. `39sfuA8pY4UfybgEZi7uvA13jkGzZpsg5K` |
| Elliptic2 | anonymised cluster id `clId` | No |

**Attribution path chosen:** detection is benchmarked on the Elliptic transaction
graph; attribution matches feed addresses against Elliptic++ wallet addresses, either
directly on the wallet graph (`--dataset elliptic++wallets`) or, for a flagged
transaction, through `wallet_tx_index.parquet` (its input/output wallets). The
block-explorer real-address subgraph in the root README is only needed if overlap
turns out too small - check the "Address alignment" table of `data_report.md`.
Elliptic does not publish the calendar period its 49 time steps cover, so the
overlap with present-day feeds (most OFAC crypto listings are recent) must be
measured, not assumed - and reported honestly whatever it is.

## 6. Address canonicalisation

`AddressCanonicalizerImpl.canonicalize` (idempotent): strip whitespace / `bitcoin:`
URI / `?query`; Base58 kept case-sensitive; bech32/bech32m lower-cased; `0x` ETH
lower-cased (non-strict only); numeric ids -> plain integer string; other opaque ids
verbatim (non-strict) or rejected (strict). Feed entries are always validated
strictly (Base58Check double-SHA256 / BIP-173/350 checksum): on the live feeds this
rejects 1 of 532 OFAC "XBT" entries (a TRON `T...` address filed under XBT) and 4 of
1,094 CryptoScamDB BTC entries (typos, a Dogecoin address, an annotated value).
`build_index` raises `AddressCollisionError` if two nodes share a canonical key.
`feed_key` = `|`-joined feed names (`"ofac|ransomwhere"`) or null.

## 7. Data dictionary

### `artifacts/graph` arrays

| Field | Type | Meaning |
|---|---|---|
| `node_ids` | int64 | Canonical node id, 0..N-1 |
| `edge_index[0]`, `[1]` | int64 | Source / destination node id: BTC flows src -> dst |
| `node_features` | float32 (N,F) | See feature groups below |
| `time_step` | int32 | Elliptic time step 1..49 (each ~2 weeks, all txs of one step form connected components appearing within ~3 hours); wallets: first step the address appears; Elliptic2: 0 |
| `labels` | int8 | 1 illicit (Elliptic class "1"), 0 licit (class "2"), -1 unknown ("unknown"/"3"). Elliptic2: 1 if the node is in any "suspicious" subgraph |
| `provenance` | int8 | 0 REAL, 1 SYNTHETIC (Member 2) |

### Feature groups

| Dataset | Columns | Count | Description |
|---|---|---|---|
| Elliptic | `local_1..local_93` | 93 | Local transaction information (inputs/outputs, fee, volume, averaged neighbour counts...). `local_1`... are anonymised by Elliptic; the time step is stored separately, not as a feature |
| Elliptic | `agg_1..agg_72` | 72 | One-hop neighbourhood aggregates (max/min/std/correlations of neighbour features) |
| Elliptic++ txs | `Local_feature_1..93`, `Aggregate_feature_1..72` | 165 | Same as above |
| Elliptic++ txs | `in_txs_degree, out_txs_degree, total_BTC, fees, size, num_input_addresses, num_output_addresses, in_BTC_{min,max,mean,median,total}, out_BTC_{min,max,mean,median,total}` | 17 | Augmented, de-anonymised transaction features |
| Elliptic++ wallets | `num_txs_as_sender`, `num_txs_as receiver`, `first/last_block_appeared_in`, `lifetime_in_blocks`, `total_txs`, `btc_transacted_*`, `btc_sent_*`, `btc_received_*`, `fees_*`, `fees_as_share_*`, `blocks_btwn_*`, `transacted_w_address_*`, ... | ~54 | Wallet behaviour. One node per address = its **first appearance** row. Several are lifetime aggregates computed by the dataset authors over the full history - a known look-ahead caveat for temporal wallet experiments |
| Elliptic2 | `feat#1..feat#43` | 43 | Anonymised cluster features from `background_nodes.csv` |

`feature_set: local` keeps the 93 local features (Weber "LF"); `elliptic` keeps
165 (Weber "AF", drops Elliptic++ extras); `all` keeps everything.

### `address_index.parquet`

| Column | Type | Meaning |
|---|---|---|
| `canonical_address` | string | Canonical key of the node (address / txId / clId) - unique |
| `node_id` | int64 | Graph node id - unique (bijection with `canonical_address`) |
| `feed_key` | string, nullable | Feeds whose validated entries contain this address, e.g. `ofac`, `ofac|ransomwhere` |

### `wallet_tx_map.parquet` / `wallet_tx_index.parquet`

| Column | Meaning |
|---|---|
| `address` | Raw Elliptic++ wallet address |
| `node_id` | Transaction node id in `artifacts/graph` |
| `direction` | `in` = address is an input (sender) of the tx (`AddrTx_edgelist`), `out` = output (receiver) (`TxAddr_edgelist`) |
| `canonical_address` | (index only) canonicalised address for feed matching |

### `splits/split.json`

`split_rule`, `seed`, per split: `num_nodes`, `time_steps` [min,max], `illicit`,
`licit`, `illicit_to_licit`, `illicit_share`, `synthetic`; `cross_split_labelled_edges`,
`edges_crossing_time_steps`; SHA-256 of each node-id array.

## 8. Schema for Member 6 (streaming)

The streaming scorer consumes the same arrays in time order: replay
`time_step = 1..49`, each window = the nodes with that time step, the edges whose
endpoints are both in it (Elliptic edges never cross steps), the feature rows, and
`node_map.raw_id` as the external key. Window unit `time_steps` (config `stream.*`).
