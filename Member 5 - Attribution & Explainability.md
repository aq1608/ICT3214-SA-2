# Member 5 — Attribution & Explainability

**Owner:** [Name 5]
**Project:** Blockchain Forensics with Threat Intelligence (ICT3214 Security Analytics — Coursework 2)
**Pipeline stage:** Attribute + Explain · core of the project's **innovation**

> You turn a model score into evidence. Attribution links a flag to a real actor; explainability shows *why*. This on-chain-detection + off-chain-CTI combination is the project's main novelty.

---

## Objective
Match flagged entities to threat-intelligence actors, map behaviour to MITRE ATT&CK, emit STIX 2.1, and generate explainable forensic reports.

## Scope / responsibilities
- **Attribution:** match flagged wallets against crypto-IOC feeds (OFAC SDN, Ransomwhere, CryptoScamDB); cluster into actors / campaigns.
- **ATT&CK mapping:** map each actor's behaviour to MITRE ATT&CK techniques.
- **STIX 2.1 output:** normalise results into STIX bundles (cryptocurrency-address + indicator objects linked to identity/malware) — interoperable with OpenCTI / MISP.
- **Explainability:** wrap the winning detector with **SubgraphX** (MCTS over Shapley values) as the primary explainer, **GNNExplainer** as a lightweight baseline; add **fund-flow path tracing**.
- Produce the **forensic report** generator (the Explain-stage deliverable).
- Report SubgraphX **fidelity & sparsity** (computed offline).

## Inputs
- `address_index` from **Member 1** (wallet ↔ feed keys).
- The winning detector + inference interface from **Member 4** (or Member 3).

## Outputs / deliverables
- Attribution module (feed matching + actor clustering + ATT&CK mapping).
- STIX 2.1 bundle exporter.
- SubgraphX / GNNExplainer explanations + fund-flow path tracer.
- Forensic-report generator (template → investigator-ready report).
- Attribution accuracy / coverage numbers for the evaluation.

## Key methods & tools
- A STIX 2.1 library (python-stix2), feed parsers, clustering.
- SubgraphX + GNNExplainer (+ SHAP where useful); run explanation **offline/asynchronously** so it adds no detection latency.

## Datasets / sources
- OFAC SDN digital-currency addresses — https://ofac.treasury.gov
- Ransomwhere — doi:10.5281/zenodo.6512122
- CryptoScamDB — https://cryptoscamdb.org
- MITRE ATT&CK — https://attack.mitre.org · STIX 2.1 — https://docs.oasis-open.org
- SubgraphX — arXiv:2102.05152 · GNNExplainer — arXiv:1903.03894

## Dependencies & interfaces
- **Upstream:** Member 1 (address index), Member 4 (winning detector).
- **Downstream:** Member 6 (dashboard surfaces your attributions, STIX and reports).

## Milestones
- **Week 3:** attribution + ATT&CK/STIX layer and SubgraphX explanations working; forensic report generator v1. (Aligns with “Attribution (STIX / ATT&CK) + explainability (SubgraphX) layer”.)

## Definition of done
- A flagged wallet produces: actor match (or honest “unattributed”), ATT&CK tags, a STIX bundle, and a readable forensic report with a traced fund-flow path.
- Attribution coverage reported honestly (feeds are sparse — cluster unlabelled actors).

## Report section to write
Section IV (Explainability and attribution) + the “Innovation” bonus row.

## Relevant references
[8] GNNExplainer, [16] OFAC, [17] Ransomwhere, [18] CryptoScamDB, [19] MITRE ATT&CK, [20] SubgraphX, [23] STIX 2.1.
