# Detector comparison (illicit class)

Winner chosen on **validation** AUPRC (steps 30-34, models fitted on steps 1-29); test (steps 35-49) is reported only. Before the test, every model was **refit on train+val (steps 1-34)** with the settings validation chose. Thresholds tuned on validation (the inductive GNNs) are carried over as the share of validation nodes they flagged, not as a raw score.

Training data: smote-augmented (real graph + synthetic illicit rows in train only; val/test 100% real)

| Model | Val AUPRC | Test AUPRC | Test best-F1 | Threshold |
|---|---|---|---|---|
| random_forest **(winner)** | 0.9857 | 0.8029 | 0.8077 | 0.5000 |
| random_forest_tuned | 0.9857 | 0.8029 | 0.8077 | 0.5000 |
| subgraph_contrastive | 0.9019 | 0.5709 | 0.5321 | 0.5948 |
| gat_rolling | 0.9019 | 0.4387 | 0.4340 | 0.7533 |
| gat | 0.8922 | 0.4990 | 0.4455 | 0.7997 |
| gcn_rolling | 0.8733 | 0.4873 | 0.4705 | 0.7477 |
| graphsage | 0.8462 | 0.5613 | 0.5467 | 0.5000 |
| temporal_gnn | 0.7849 | 0.4260 | 0.4465 | 0.5363 |
| gcn | 0.7842 | 0.4772 | 0.5143 | 0.5155 |
| isolation_forest | 0.0964 | 0.0359 | 0.0010 | 0.5000 |

Illicit F1 at each model's own threshold, by test period (35-42 before the dark-market shutdown, 43-49 after it; step 49 alone is the test set of Chia et al. 2026):

| Model | All test | Steps 35-42 | Steps 43-49 | Steps 49 |
|---|---|---|---|---|
| random_forest | 0.751 | 0.834 (654/914) | 0.033 (3/169) | 0.034 (1/56) |
| random_forest_tuned | 0.751 | 0.834 (654/914) | 0.033 (3/169) | 0.034 (1/56) |
| subgraph_contrastive | 0.541 | 0.611 (527/914) | 0.017 (2/169) | 0.000 (0/56) |
| gat_rolling | 0.433 | 0.494 (409/914) | 0.008 (1/169) | 0.000 (0/56) |
| gat | 0.505 | 0.569 (549/914) | 0.038 (5/169) | 0.000 (0/56) |
| gcn_rolling | 0.433 | 0.508 (345/914) | 0.058 (8/169) | 0.026 (1/56) |
| graphsage | 0.543 | 0.624 (671/914) | 0.012 (2/169) | 0.000 (0/56) |
| temporal_gnn | 0.473 | 0.541 (484/914) | 0.022 (3/169) | 0.000 (0/56) |
| gcn | 0.512 | 0.588 (501/914) | 0.008 (1/169) | 0.000 (0/56) |
| isolation_forest | 0.122 | 0.168 (914/914) | 0.049 (169/169) | 0.211 (56/56) |

(caught / illicit in brackets)

Published (Weber et al. 2019) illicit F1: RF 0.796, GCN 0.418.
