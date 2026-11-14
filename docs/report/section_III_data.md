# Section III - Data (draft for the IEEE report)

> Members 1 and 2. Reference numbers follow the proposal. **⟨…⟩ = fill in from
> `artifacts/data_report.md` / `artifacts/synth/validation_report.md` after running on
> the real data.** Published dataset figures below are from the dataset papers and
> can be cited as-is. Suggested new reference: [24] A. Gretton et al., "A Kernel
> Two-Sample Test," JMLR 13, 2012 (for MMD).

## III-A. Public datasets

Detection is trained and benchmarked on the Elliptic Data Set [15], a graph of
203,769 Bitcoin transactions (nodes) and 234,355 directed payment flows (edges)
spread over 49 time steps of roughly two weeks each [1]. Every transaction carries
165 anonymised features (93 local, 72 one-hop aggregates) and a label: 4,545 illicit
(2.2%), 42,019 licit (20.6%) and 157,205 unknown (77.1%). Elliptic++ [14] keeps the
same transactions, adds 17 de-anonymised transaction features, and contributes an
actor graph of 822,942 wallet addresses (14,266 illicit, 251,088 licit, 557,588 unknown),
2,868,964 address-to-address edges and the address-to-transaction links. Elliptic2 [4]
provides 121,810 labelled subgraphs (2,763 suspicious) of Bitcoin clusters inside a
background graph of 49.3M nodes and 196.2M edges, and is our subgraph-level testbed.
We build it from the labelled subgraphs only, using the background graph solely as the
source of their node features, because its clusters are unlabelled and it does not fit
in memory on our hardware.

| Dataset | Nodes | Edges | Labelled illicit : licit | Illicit : all nodes | Role |
|---|---|---|---|---|---|
| Elliptic [15] | 203,769 txs | 234,355 | 4,545 : 42,019 (1 : 9.2) | 1 : 44.8 | Detection, benchmark vs [1] |
| Elliptic++ wallets [14] | 822,942 addresses | 2,868,964 | 14,266 : 251,088 (1 : 17.6) | 1 : 57.7 | Attribution (real addresses) |
| Elliptic2 [4] | 49.3M clusters | 196.2M | 2,763 : 119,047 subgraphs (1 : 43.1) | - | Subgraph-level detection |

The class imbalance is therefore about 1:9 among labelled transactions and 1:45
against all nodes, which is what Members 3–4 use to weight their losses (train split:
2,871:23,510, `pos_weight` = 8.19).

**Address check.** Elliptic and Elliptic2 identify nodes by anonymised integer ids,
so they cannot be matched to threat intelligence directly. The Elliptic++ actor
files, however, contain real Base58 Bitcoin addresses. We therefore benchmark
detection on the transaction graph and perform attribution through the Elliptic++
wallets: a flagged transaction is linked to its input and output addresses through
the address-transaction edge lists, and those addresses are matched against the feeds.

## III-B. Pre-processing

A single script (`scripts/build_data.py`) rebuilds every artifact from the raw files.
Nodes receive contiguous ids in sorted raw-id order; edges are directed (payment
flow), deduplicated and stripped of self-loops; labels are mapped to illicit = 1,
licit = 0, unknown = −1. The Elliptic transaction graph needed no cleaning (no
duplicates, self-loops, missing values or dangling edges). The wallet graph lost 45,981
self-loops and 47,346 duplicate edges, leaving 2,775,637 of its 2,868,964 edges.
Missing values (present only in the Elliptic++ augmented
features) are imputed with medians, and any normalisation (signed log1p + z-score for
the heavy-tailed wallet features; Elliptic's features are pre-standardised) is fitted
on the training window only, except for Elliptic2, which has no time steps and is
fitted on all its subgraph nodes. Each build records SHA-256 hashes of the raw inputs and
outputs, and a `--verify` mode rebuilds twice and fails unless the results are
byte-identical.

**Temporal split.** To prevent look-ahead leakage the split is by time step:
train 1–29, validation 30–34, test 35–49. The test window equals that of Weber
et al. [1], so our illicit F1 is directly comparable to their best published 0.796.
Only labelled nodes enter a split; unknown nodes stay in the graph for message
passing. Elliptic edges never cross time steps, so the split cuts no edge
(0 cross-split edges). Synthetic nodes may only appear in the training split. The
resulting partitions contain 26,381 / 3,513 / 16,670 labelled transactions, with
illicit-to-licit ratios of 1:8.2 / 1:4.9 / 1:14.4. Elliptic2 has no timestamps, so it uses a random 80/10/10
subgraph-level split stratified by label, excluding nodes shared across splits.

## III-C. Threat-intelligence feeds and address alignment (with Member 5)

We ingest three public feeds: OFAC SDN digital-currency addresses [16]
(532 XBT entries), Ransomwhere ransomware payment addresses [17] (11,186) and
CryptoScamDB scam addresses [18] (1,364 BTC entries, 1,090 unique and valid), as
downloaded on 5 November 2026, keeping only Bitcoin entries because our
graphs are Bitcoin-only. Addresses from datasets and feeds are
mapped to one canonical key: Base58 is kept case-sensitive, bech32 is lower-cased,
`bitcoin:` URIs and query strings are stripped, and feed entries are accepted only
if their checksum validates (Base58Check double SHA-256 or BIP-173/350). This
rejected malformed feed entries, for example a TRON address filed under XBT in the
OFAC list and typos in CryptoScamDB. The resulting `address_index` is a bijection
between canonical address and node id, annotated with the feeds that list each
address. Overlap with the wallet graph is very small: of 12,807 valid addresses (counted per
feed), 11 resolve to Elliptic++ wallet nodes (2 OFAC, 7 Ransomwhere, 2 CryptoScamDB), touching
35 transactions. None of those wallets or transactions carries an illicit label (the
wallets are 7 unknown and 4 licit; the transactions 18 unknown and 17 licit), so the
feeds and the dataset labels do not corroborate each other here.

## III-D. Synthetic data generation (Member 2)

To make the minority class learnable and to supply a generated-data testbed, we
implement five generators behind one interface. Each is fitted only on training-split
labels, stamps every row as synthetic, never reproduces a real row, and is
reproducible from a seed. **SMOTE** [9] interpolates between an illicit transaction
and one of its k = 5 nearest illicit neighbours. **CTGAN** and **TVAE** [11] (SDV)
learn the joint distribution of the 165 features plus the time step. These three
produce feature rows only. **GraphSMOTE** [10] performs the interpolation in a
graph-propagated embedding space ([X, ÂX, Â²X] → PCA) and wires each new node into
its time step with a learned link predictor, so it also augments structure. Finally,
**DiGress** [21], a discrete denoising diffusion model, generates whole laundering
subgraphs. Node types (illicit / licit / unknown) and directed edge types are
corrupted by marginal transition matrices under a cosine schedule. A denoiser
predicts the clean graph, and sampling follows the closed-form posterior, conditioned
on a laundering typology (peel chain, fan-out, fan-in, scatter-gather, cycle).
Training subgraphs are the 2-hop neighbourhoods of training-set illicit transactions.
Our denoiser is an MLP over structural features rather than DiGress's graph
transformer, which keeps it CPU-only. On controlled simulator typologies, conditioned
samples reproduce the requested typology 80% of the time on average (chance 17%).
We also provide loaders for the AMLSim [13] and IBM AMLworld [12] simulators.

**Validation.** Quality is measured statistically, not visually. We hold out 20% of
the real training-illicit nodes (and of the real laundering subgraphs) from fitting.
We then compare synthetic and held-out real data with the RBF-kernel maximum mean
discrepancy (MMD) [24] and the first Wasserstein distance (W1). These are computed on
standardised features and on node-degree and clustering-coefficient distributions,
and each value is reported beside the real-vs-real noise floor. A classifier
two-sample test complements them. Table ⟨n⟩ reports ⟨MMD / W1 / C2ST per method from
`validation_report.md`⟩. DiGress samples achieve ⟨validity / uniqueness / novelty⟩.
In a fixed Random-Forest probe, augmentation to 1:3 changed validation illicit AUPRC by
⟨Δ per method⟩. Following these results we use ⟨method⟩ for the classical baseline,
⟨method⟩ for GraphSAGE and DiGress subgraphs for the subgraph-contrastive model.

## Bonus row - "Generated or simulated dataset"

> We generate labelled synthetic laundering data at three levels: feature rows
> (SMOTE, CTGAN, TVAE), graph nodes with edges (GraphSMOTE) and whole typology-conditioned
> laundering subgraphs from a discrete graph-diffusion model (DiGress). AMLSim and IBM
> AMLworld loaders are also included. Synthetic data is validated statistically with
> MMD and Wasserstein-1 on degree and clustering distributions against a held-out real
> set and its noise floor (⟨headline numbers⟩), and is shown to ⟨improve / not hurt⟩
> illicit-class AUPRC. Every synthetic row is provenance-flagged and confined to the
> training split.
