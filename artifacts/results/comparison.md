# Detector comparison (illicit class)

Winner chosen on **validation** AUPRC (steps 30-34); test (steps 35-49) is reported only.

| Model | Val AUPRC | Test AUPRC | Test best-F1 | Threshold |
|---|---|---|---|---|
| random_forest **(winner)** | 0.9752 | 0.7187 | 0.7192 | 0.5000 |
| subgraph_contrastive | 0.8973 | 0.5611 | 0.5446 | 0.7050 |
| graphsage | 0.7474 | 0.4952 | 0.5029 | 0.5000 |
| temporal_gnn | 0.7312 | 0.2888 | 0.3495 | 0.9139 |
| isolation_forest | 0.0996 | 0.0368 | 0.0010 | 0.5000 |

Published (Weber et al. 2019) illicit F1: RF 0.796, GCN 0.418.
