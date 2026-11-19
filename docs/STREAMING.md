# Streaming detection: design note (Member 6)

## What it does

`bfp.stream.StreamingScorerImpl` scores a live transaction stream with a
**sliding window**. Events (`TxEvent(node_id, time)`) are ingested in time
order. `score_window(t)` rescores only the nodes touched since the last call
that still fall inside `[t - window_size, t]`, and it forwards scores at or
above the operating threshold to the attribution stage (`on_alert`, which
feeds into Feed_Matcher).

| Requirement | How it is met |
|---|---|
| Window in the right unit (11.1, 11.2) | `window_unit: time_steps` (Elliptic replay, `window_steps`) or `seconds` (real timestamps, `window_size_seconds`). `StreamingScorerImpl.from_config(detector, cfg)` picks the size from `configs/default.yaml` |
| Window soundness, Property 11 | `active_nodes(t)` only returns nodes whose time is inside the window. Older events are evicted on ingest |
| Out-of-order rejection (11.4) | The whole batch is validated before anything is applied. A rejected batch raises `OutOfOrderError` and leaves the window and clock unchanged |
| Incremental scoring (11.5) | Only nodes touched since the previous call are rescored |
| 2000 ms budget and degraded mode (11.6, 11.7) | Batch latency is measured. Going over `latency_budget_ms` sets `degraded = True` and doubles `batch_interval`. The next batch that fits the budget clears it |
| Forwarding to attribution (11.8) | `on_alert(node_id, score)` for every score ≥ `operating_threshold` |

The scorer wraps any `DetectorInference` (`.score(node_ids)`). It drives two
consumers:

- **Batch replay** (`scripts/demo.py` → `artifacts/stream/replay.json` →
  dashboard *Live stream*). The test period, steps 35 to 49, is replayed one
  step at a time through the winning detector. Window size and budget come from
  the `stream:` config block. The threshold is the detector's tuned operating
  point.
- **Live chain** (`bfp/chain/monitor.py`). Each new regtest block is one window
  step, scored by `ChainRiskDetector`.

## Why not PyTorch Geometric Temporal

The brief suggests PyG-Temporal for sliding windows. We evaluated it and didn't
use it as a runtime dependency:

1. **It won't install on the project stack.** `torch-geometric-temporal`
   requires `torch-sparse` / `torch-scatter`. These have no wheels for torch
   2.13 and don't build on Python 3.13 and newer. Pinning an old torch
   (around 2.1 to 2.3) just for the stream would split the environment from the
   detectors and the Docker image.
2. **Its windowing is a data-loading abstraction, not a streaming one.**
   `DynamicGraphTemporalSignal` iterates over fixed, precomputed snapshots. It
   has no notion of out-of-order arrival, a latency budget, degraded mode or
   incremental rescoring, so those would have been needed on top of it anyway.
3. **The winning detector is not temporal.** Random Forest won on validation
   AUPRC (see `artifacts/results/comparison.md`). The temporal GNN (TGAT-style,
   implemented in core PyG by Member 4) came fourth. A snapshot iterator built
   around a temporal GNN would have served the losing model.

`StreamingScorerImpl` follows the same snapshot-per-time-step model as
PyG-Temporal's discrete-time signals: one Elliptic time step is one snapshot.
It adds the operational guarantees the requirements ask for. If the stack moves
back to a torch version PyG-Temporal supports, a temporal detector can be
plugged in unchanged, because the scorer only depends on `DetectorInference`.

## Configuration

```yaml
stream:
  window_unit: time_steps     # or: seconds
  window_steps: 3
  window_size_seconds: 3600
  latency_budget_ms: 2000
  operating_threshold: 0.5
```

## Tests

- `tests/test_stream.py`: out-of-order rejection (single event and atomic
  batch), eviction, threshold forwarding, degraded-mode transitions, config
  loading for both units, and overrides.
- `tests/properties/test_stream_properties.py`: Property 11 (window soundness)
  with Hypothesis.
