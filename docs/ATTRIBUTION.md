# Attribution & explainability (`bfp.attribute`, `bfp.explain`)

Turns a detector flag into evidence. **Attribute:** which known actor (if any)
is behind a flagged wallet. **Explain:** why the model flagged it and where the
money went. Output: STIX 2.1 bundles + forensic reports in `artifacts/reports/`.

## 1. Run

```bash
pip install -e .[attribution]                 # stix2 (optional - bundles are validated without it too)
python scripts/run_attribution.py             # flags = Elliptic++ illicit labels (STAND-IN)
python scripts/run_attribution.py --scores artifacts/scores_wallets.npy --reports 20
pytest tests/properties/test_attribute_properties.py tests/properties/test_explain_properties.py
```

Needs the data build's `artifacts/wallets/graph`, `artifacts/wallets/address_index.parquet`
and `artifacts/feed_addresses.parquet`. Writes `artifacts/reports/attribution/`
(`coverage.json|md`, `clusters.json`, `stix/<actor_id>.json`) and, with
`--reports`, `artifacts/reports/forensic/node_<id>.{md,json,stix.json}`.
`--scores` is a `.npy` of P(illicit) per wallet node from the winning detector;
reports need it because a verdict must come from a real risk score. "Flagged"
means a score at or above the wallet detector's **validation-tuned threshold**,
read from `artifacts/results_wallets/wallet_graphsage.json` (override with
`--threshold`); 0.5 is used only if that file is missing.

`clusters.json` also carries what the feeds say about each named actor: feeds,
category, OFAC entity type and sanction programmes, Ransomwhere payment count /
BTC / USD / first and last date, CryptoScamDB subcategory and URL, how many of
its wallets were flagged, and their Elliptic++ labels. The dashboard's *Wallets
& actors* and *Threat feeds* pages read it.

The batch demo (`scripts/demo.py`) reports the detector's top alerts and, in
addition, up to 12 transactions that send from or pay to a CTI-listed wallet
(`--max-cti-reports`), whatever their score, so attribution is shown on real
data. Their verdict still comes from their own score.

## 2. Attribution

| Stage | Class | Rule |
|---|---|---|
| Feed match | `FeedMatcherImpl` | A hit iff the wallet's canonical key **byte-equals** an `address_index` row whose `feed_key` the data build made from checksum-validated feed entries. Unknown feed names, malformed rows and duplicate keys in the index are rejected (`SchemaError` / counted). Optional `feed_entries` cross-check. |
| Clustering | `ActorClustererImpl` | (1) wallets the feeds tie to the same named actor (ransomware family / scam domain / OFAC SDN entity, e.g. `HYDRA MARKET`) merge; a listing with no name (`ofac-listed`) never merges on list membership alone. (2) Directly linked wallets merge **only if they carry the same label** - a feed label is never spread to a wallet the feed does not list. Unattributed clusters: `label=None`, `actor_id="unattributed-..."`. |
| ATT&CK | `AttackMapperImpl` | Criteria on the feed category only: ransomware -> T1486 + T1657; phishing -> T1566 + T1657; scam -> T1657. OFAC listing alone -> none (legal status, not behaviour). No on-chain-only mappings: ATT&CK has no laundering technique. |
| STIX 2.1 | `StixExporterImpl` | identity (producer) + threat-actor (`criminal`, or `unknown` when unattributed) + per wallet: `cryptocurrency-wallet` SCO, indicator, `indicates` relationship + per technique: attack-pattern, `uses` relationship. UUIDv5 ids (deterministic); `validate_bundle` checks structure and refs, then `stix2.parse`. Invalid -> `StixValidationError`, never written. |

`cryptocurrency-wallet` is OpenCTI's type for crypto addresses - STIX 2.1 has no
built-in one - so bundles import into OpenCTI as-is.

## 3. Explainability

| Piece | Class | Notes |
|---|---|---|
| SubgraphX (primary) | `SubgraphXExplainer` | MCTS over connected subgraphs of the target's 2-hop computation graph (<= 40 nodes), pruning highest-degree first, reward = Monte-Carlo Shapley value. Falls back to the baseline on error or after 60 s (`used_primary_explainer=False`). |
| GNNExplainer (baseline) | `GnnExplainerBaseline` | GNNExplainer's objective (keep prediction, small near-binary mask) over a node mask, optimised with SPSA. |
| Fund flow | `FundFlowTracerImpl` | Shortest real-edge paths <= 5 hops forward (outflows) and backward (inflows) to illicit-labelled or listed nodes; `last_status = "no-path"` when none. |
| Offline queue | `ExplanationQueue` | Bounded (10,000), non-blocking `enqueue` (< 5 ms, tested), worker thread or `executor="process"` to keep CPU-heavy explanations off the detector's GIL. |
| Report | `ForensicReporterImpl` | Verdict, attribution, ATT&CK, STIX id, paths, fidelity/sparsity; any missing section says so explicitly. `save_report` writes md/json/stix. |

Both explainers are **model-agnostic**: they only call
`DetectorInference.score_graph` on masked copies of the computation graph
(removed node = zeroed features + dropped edges). Fidelity = prediction drop
when the explanation is removed (Fidelity+), sparsity = 1 - |S| / |computation graph|.
Masked copies are scored in batches as one disjoint-union graph (~45x fewer
calls, identical results - tested). This requires the detector's `score_graph`
to score each connected component independently, which any message-passing
GNN does; if the winning detector uses whole-graph statistics, pass
`batch_size=1`.

## 4. Results on the real data (stand-in flags, 2026-11-05)

From `run_attribution.py` with Elliptic++ illicit labels standing in for the
detector:

| Metric | Value |
|---|---|
| Flagged wallets (illicit labels) | 14,266 |
| Flagged wallets with a feed hit | **0 (0.00% coverage)** |
| Feed-listed wallets in the graph | 11 (OFAC 2, Ransomwhere 7, CryptoScamDB 2) |
| ...of which labelled illicit / licit / unknown | 0 / 4 / 7 |
| Clusters | 736 (9 attributed, 727 unattributed) |
| Attributed actors | Locky (3 wallets), SynAck, JigSaw, DMALockerv3, Globe, 2 scam domains, 2 unnamed OFAC listings |

The feeds are mostly newer than the Elliptic++ period, so CTI coverage of the
flagged set is zero. The report should state this rather than hide it: the
detector's flags are grouped into 727 on-chain clusters, all honestly
unattributed, and the 11 feed wallets show attribution working end to end.
Re-run with `--scores` once the winning detector lands.
