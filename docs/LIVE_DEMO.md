# Live demo: real-time blockchain forensics on a local Bitcoin chain

This extension runs the pipeline **live**. A local Bitcoin Core node mines a
block every 5 seconds. A simulator sends ordinary payments plus a ransomware
laundering campaign. A monitor scores every new block through
**Detect → Attribute → Explain** and the dashboard shows each alert as it
happens.

Everything runs on **regtest**, a private Bitcoin network that exists only on
this machine. The coins have no value and nothing touches mainnet. The CTI feed
entry (`DemoLocker (simulated)`) is also simulated and is labelled that way
everywhere.

![Live chain page during a campaign](live_demo/01_campaign_in_progress.jpg)

---

## 1. Why regtest (research summary)

Options compared for a live classroom demo (checked 11 Nov 2026):

| Option | Verdict | Reason |
|---|---|---|
| **Local regtest node in Docker** (`bitcoin/bitcoin:29.5`) | **Chosen** | Offline, free, instant blocks, unlimited test coins, reproducible from one compose command. Uses the same UTXO transaction model as Elliptic. |
| Public **signet / testnet4** + faucet | Optional extra | Gives public explorer links, but faucets are rate-limited and unreliable: `signetfaucet.com` returned a Cloudflare 522 when checked. Too risky to depend on during a live presentation. |
| **Ethereum Sepolia** + MetaMask + Google faucet | Not used | Account-based model, so Elliptic/Bitcoin features and typologies don't transfer. Also depends on a faucet. |
| **Nigiri** (regtest + Esplora box) | Not used | Good tool, but needs WSL on Windows. Our compose file does the same job natively. |
| **btc-rpc-explorer** (block explorer over RPC) | Optional (`--profile explorer`), verified | Lets you click from a dashboard alert to the raw on-chain transaction. It builds from GitHub source, so it is opt-in rather than part of the default stack. |

Presentation practice this design follows: run the live part on a **local,
deterministic** setup; keep a **pre-recorded fallback** (section 6); and show
the *pipeline*, not the typing.

---

## 2. What runs

```
bitcoind (regtest) ──RPC──► simulator   licit traffic + laundering campaign, mines 1 block / 5 s
        │                       └─► artifacts/live/demo_feed.json   (simulated CTI listing)
        │                       └─► artifacts/live/ground_truth.json (who the attacker is)
        └──RPC──► monitor      new block → address graph → StreamingScorerImpl(ChainRiskDetector)
                                → FeedMatcher / ActorClusterer / ATT&CK / STIX (Member 5)
                                → FundFlowTracer → ForensicReporter
                                └─► artifacts/live/{state,alerts,graph,timeline,stix}.json
dashboard ── reads artifacts/live/ ──► "Live chain" page (auto-refresh 3 s)
```

| File | Role |
|---|---|
| `bfp/chain/rpc.py` | Stdlib-only JSON-RPC client for bitcoind |
| `bfp/chain/graph.py` | Incremental **address graph** (Elliptic++-wallet style) with 12 behavioural features per address |
| `bfp/chain/detector.py` | `ChainRiskDetector`: AML typology rules + Isolation Forest. Implements the shared `DetectorInference` contract |
| `bfp/chain/simulate.py` | Background traffic and the campaign state machine |
| `bfp/chain/monitor.py` | Live composition root: reuses the existing stream, attribution, explain and report stages unchanged |
| `bfp/dashboard/pages.py` → `live_chain` | Dashboard page |
| `scripts/chain_simulate.py`, `chain_monitor.py`, `chain_ctl.py` | Entry points and the live control script |
| `tests/test_chain.py` | Offline tests on hand-built blocks (no node needed) |

### The simulated campaign (one stage per block)
1. The victim pays a ransom to address **R**, and R is published in the simulated Ransomwhere feed.
2. **Peel chain**: R → hop1 → … → hop5. Each hop peels 5–10% off to a cash-out address.
3. **Fan-out (smurfing)**: hop5 splits the funds across 8 mule addresses.
4. **Sweep**: every mule sends everything to one consolidation address.
5. **Cash-out**: the consolidation address sends everything to an exchange deposit address.

The licit traffic includes deliberate **false-positive traps**: exchange batch
withdrawals (a licit fan-out) and merchant sweeps to cold storage (a licit fan-in).

### Why not the Elliptic-trained winner?
Elliptic's 166 features are anonymised and can't be recomputed from raw
transactions, so the benchmark winner (Random Forest) can't score a new chain.
The live detector uses features that *can* be computed from any block, and
every score breaks down into named contributions:

| Rule | Weight | Fires when |
|---|---|---|
| `listed` | 3.0 | the address is in a CTI feed |
| `exposure` | 2.8 | ≥ 90% of its funds trace back (haircut taint) to a listed address within 6 hops |
| `taint` | 1.6 × 0.8^hops | the address is downstream of a listed address |
| `fan_out` | 1.0 | it paid ≥ 6 addresses in one transaction |
| `consolidation` | 1.0 | it collected from ≥ 4 senders and swept onward within 2 blocks |
| `rapid_pass_through` | 0.8 | it re-spent within 1 block of receiving |
| `sweep` | 0.8 | it moved everything to one address, rapidly |
| `peel_chain` | 0.6–1.2 | it extends a peel chain of length ≥ 2 |
| `anomaly` | 0–0.8 | Isolation Forest, fitted on warm-up traffic, finds it unusual |

`risk = sigmoid(-2.6 + Σ contributions)`, alert at ≥ 0.5.

---

## 3. Run it

Prerequisite: Docker Desktop. From the repo root (`ICT3214-SA-2/`).

### Start and stop (the script does only this)

```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start
```
```bash
powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 stop
```

| Command | What it does |
|---|---|
| `start` | Build and start everything: the **batch demo** (runs once in the background, ~5 min), the **dashboard**, the live chain (**bitcoind, simulator, monitor**, + **explorer**) and the **ops agent**. Waits for the dashboard, then opens the Demo control page |
| `stop` | Stop **and remove** every container. The regtest chain is kept for the next start |

Options for `start`: `-NoExplorer` skips the GitHub-built explorer; `-NoBrowser` doesn't open the browser.
On WSL or macOS: `scripts/docker.sh start|stop` (`--no-explorer`, `--no-browser`).

### Everything else: the dashboard's Demo control page

**http://localhost:8501/demo-control** (sidebar: Live demo → Demo control):

| Control | What it does |
|---|---|
| **Start attack** | The simulator starts a laundering campaign on the next block (also on the Live chain page). Disabled while a campaign is running or the simulator is down |
| **Components** | State of every container, plus the last block the simulator and monitor handled |
| **Batch demo** | Running / finished / failed, with its log |
| **Logs** | The last lines of each component's log, refreshed every 3 s; downloadable |
| **Reset live chain** | Removes the live-chain containers, **deletes the regtest chain volume** and clears `artifacts/live/`. The dashboard and batch results stay. The next `start` begins a fresh chain. Asks for confirmation |

How it works, safely: the dashboard has **no Docker access**. Its buttons only
drop a request file (`artifacts/live/control/attack`, `artifacts/ops/request/reset`).
A small `ops` sidecar (`scripts/ops_agent.sh`, the only container with the
Docker socket) reports container status and logs to `artifacts/ops/` and runs
the one fixed reset action. The dashboard is bound to `127.0.0.1`, so nobody
else on the network can press Reset.

### By hand

```bash
docker compose --profile live up -d --build --no-deps bitcoind simulator monitor dashboard
```

`--no-deps` starts the dashboard without re-running the slow batch `demo`
service. Then:

1. Open **http://localhost:8501/live-chain** (or click **Live demo → Live chain** in the sidebar).
2. The first campaign starts automatically at round 8 (about 40 s). Start one at any time with:

```bash
docker compose exec simulator python scripts/chain_ctl.py attack
```

Other controls:

```bash
docker compose exec simulator python scripts/chain_ctl.py status
```
```bash
docker compose --profile live logs -f simulator monitor
```

Optional block explorer. It builds btc-rpc-explorer v3.5.1 from GitHub; the
first build takes about 1–2 minutes. It's verified working here: it connects
to the regtest node with `txindex`, and the dashboard's transaction IDs become
clickable links to it. The monitor must be recreated with `BFP_EXPLORER_URL`
set, which is why `monitor` is in the command. In PowerShell:

```bash
$env:BFP_EXPLORER_URL = "http://localhost:3002"
```
```bash
docker compose --profile live --profile explorer up -d --build --no-deps explorer monitor
```

(In bash or WSL, the equivalent is
`BFP_EXPLORER_URL=http://localhost:3002 docker compose --profile live --profile explorer up -d --build --no-deps explorer monitor`.)
Then open http://localhost:3002.

![Explorer showing a flagged peel-chain step: 1 input, 2.2048 BTC to the next hop, 0.1999 BTC peeled off](live_demo/04_explorer_peel_tx.jpg)

Tuning (environment variables on `simulator`, set in `docker-compose.yml`):
- `BFP_BLOCK_INTERVAL`: seconds per block (default 5)
- `BFP_ATTACK_AT`: round of the first campaign (0 = only on demand)
- `BFP_ATTACK_EVERY`: repeat every N rounds (0 = never)

Stop, keeping the chain:

```bash
docker compose --profile live stop
```

Reset to a brand-new chain (deletes the regtest volume):

```bash
docker compose --profile live down -v
```

Tests (no node needed):

```bash
docker run --rm -v "${PWD}/tests:/app/tests" ict3214-sa-2:latest sh -c "pip install -q pytest hypothesis && python -m pytest -q tests/test_chain.py"
```

---

## 4. Measured results (this machine, 11 Nov 2026)

| Metric | Value |
|---|---|
| Campaigns observed | 3 (one triggered by hand with `chain_ctl.py attack`, two automatic) |
| Attacker addresses per campaign | 20 (ransom, 5 hops, 5 peel cash-outs, 8 mules, consolidation) |
| Precision / recall vs ground truth | **1.00 / 1.00** (60/60 attacker addresses, 0 false positives, 217 blocks) after adding `exposure` (it was 1.00 / 0.35 without it: the mules and peel cash-outs were missed) |
| False positives on licit traffic | 0, including the exchange fan-out and merchant sweep traps |
| Mean blocks from first appearance to alert | ~0.05 |
| Per-block ingest + score latency | ~11 ms mean. One ~850 ms spike when the Isolation Forest is fitted; budget 2000 ms |
| Test suite | 210 passed, 1 skipped (`-m "not slow"`), including 6 new live-chain tests |

**Read this honestly in the report.** These numbers come from a simulation
whose laundering typologies are the same ones the rules were written for, so
1.00/1.00 shows the *pipeline* works end to end. It is **not** a real-world
accuracy claim. Real chains have CoinJoins, exchange hot wallets, address reuse
and much more noise. Real taint analysis also needs service clustering, so
taint stops at exchanges. Our 6-hop cap is a crude stand-in for that. The
benchmarked detection results are still the Elliptic ones (Members 3/4).

---

## 5. Suggested 3-minute live script

1. **(Before you start)** Run the stack and wait until the dashboard shows a few dozen blocks with **0 alerts**. That point alone shows licit traffic, including the exchange fan-out, isn't flagged.
2. *"This is a real Bitcoin node mining a block every 5 seconds."* Point at the block height and the chain activity feed.
3. Press **Start attack** (top right of the Live chain page). A **"Campaign in progress"** banner appears, then the ransom payment. *"The victim pays; Ransomwhere lists the address."*
4. Each block, a new peel hop turns orange. Open one hop: **unattributed** (no feed lists it), but the fund flow is **N hops downstream of DemoLocker**, and the bar chart explains *why* (`exposure`, `peel_chain`, `rapid_pass_through`).
5. Select the ransom address: **attributed** to DemoLocker, ATT&CK **T1486/T1657**, **STIX 2.1** bundle. Expand the forensic report and download the STIX.
6. Scroll to the **fund-flow graph**: ransom → peel chain → fan-out → mules → consolidation → exchange. *"This is where an exchange compliance team would freeze the deposit."*
7. Close with the precision/recall card and the latency chart (budget 2000 ms, actual ~11 ms).

Turn **Auto-refresh** off before scrolling, so the page doesn't jump while you talk.

---

## 6. Fallback plan (things go wrong on stage)

- **Rehearse on the presentation laptop** with Docker already pulled and built. The first build needs internet (PyTorch wheels and the bitcoind image). After that everything runs offline.
- **Keep a screen recording** of one full campaign (about 1 minute) and the screenshots below in the slides.
- If Docker fails, the batch demo (`scripts/demo.py`) and the other dashboard pages still work from precomputed artifacts.
- To get a clean slate during rehearsal, press **Reset live chain** on the Demo control page, then run the start script again. The new chain bootstraps in about 30 s.

| | |
|---|---|
| ![Attributed alert](live_demo/02_attributed_alert.jpg) | ![Fund-flow graph and per-block monitoring](live_demo/03_fund_flow_and_timeline.jpg) |

---

## 7. Security notes
- The RPC credentials (`bfp` / `bfp-regtest-only`) are demo values for a throw-away regtest node. Ports are bound to `127.0.0.1` only.
- Never point `BFP_RPC_URL` at a mainnet node with real funds; the simulator spends from its wallets.
- Generated wallets live in the `bitcoind-data` Docker volume, which `down -v` deletes.
