# Dashboard walkthrough - what every figure and chart shows

A script for explaining the dashboard to someone with an IT background who is
new to the project. Pages are in sidebar order. For each figure or chart:
**what it shows**, **how to read it**, and where useful **what to say**.

Numbers are from the build of 16 Nov 2026 (`scripts/reproduce.sh`). Re-running
the pipeline can shift them slightly; the Live chain numbers change every block.

Every page has two things at the top that are not repeated below:

- **Blue box**: the page's result in one or two plain sentences, written from
  the current data.
- **How to read this page**: a fold-out that explains each element.

The sidebar's **Glossary** defines every term.

---

## Terms to explain first

| Term | Plain explanation |
|---|---|
| Transaction graph | Each transaction is a dot; a line joins two dots when money flows from one to the next. A map of transfers |
| Illicit / licit / unknown | The dataset's labels: tied to crime, legitimate, or never labelled |
| Time step | The data is cut into 49 two-week snapshots, numbered 1 to 49 |
| Train / validation / test | Models learn from steps 1-29, are tuned on 30-34 and graded on 35-49. Like studying past papers, doing a mock exam, then sitting the real one |
| Risk score | A number from 0 to 1 a detector gives each item. Higher = more suspicious |
| Threshold | The pass mark on the risk score. At or above it, the item becomes an alert |
| Precision | Of everything flagged, the share that really was illicit. A smoke alarm with high precision rarely goes off for toast |
| Recall | Of everything really illicit, the share that was flagged. High recall = it rarely sleeps through a fire |
| F1 | One number that balances precision and recall. 1 is perfect |
| AUPRC | Detector quality over every possible threshold, 0 to 1. Random guessing scores about the share of illicit items (0.065 on the test period) |
| CTI feed | A published blacklist of addresses known to belong to criminals |
| Attribution | Naming who is behind an address by finding it on a CTI feed |

---

## 1. Overview

**Purpose:** the whole pipeline on one screen.

### The four boxes

| Box | Figure | What it shows | How to read it |
|---|---|---|---|
| 1 · Detect | Test AUPRC · Random Forest = **0.803** | Quality of the selected detector on the test period it never saw | 0 to 1, higher is better; random guessing is about 0.07. The caption adds what that means in practice: how many illicit transactions it catches, and how many of its alerts are correct |
| 2 · Attribute | Named actors found = **9** | Groups of wallets that a threat feed names | Small on purpose: only 11 feed-listed wallets exist among 822,942, so most alerts cannot be named |
| 3 · Explain | Forensic reports = **37** | Transactions that received a full written report | 25 top alerts + 12 that touch a feed-listed wallet. *Mean explanation fidelity* (0.65) says how well the explanations reproduce the model's scores on average |
| Live · in real time | Live precision | Share of live alerts that are real attacker addresses | Checked against the simulator's answer key. The caption gives recall, alert count and which detectors are running |

Each box links to its detail page.

### The dataset row

| Figure | Value | Meaning |
|---|---|---|
| Illicit transactions | 4,545 | Labelled as linked to crime |
| Licit transactions | 42,019 | Labelled as legitimate |
| Unlabelled transactions | 157,205 | Never labelled. They stay in the graph but cannot train or grade a model |
| Illicit : licit | 1:9.2 | How rare crime is among labelled transactions |

The caption above the row gives the dataset name, its **fingerprint** (a
checksum of the built graph: same fingerprint = same data), 203,769
transactions, 234,355 payment links and 165 features per transaction.

**What to say:** "Because crime is rare, accuracy is a misleading score. A
model that always says 'licit' would be over 90% accurate and useless. That is
why every page reports precision, recall and AUPRC instead."

### Chart: Labelled transactions per time step

- **Bars**: one per two-week snapshot. Red = illicit; switch to *Illicit and
  licit* to add blue.
- **Shaded bands**: grey = train (1-29), orange = validation (30-34), green =
  test (35-49).
- **Dashed red line at step 43**: a large dark market shut down. Illicit
  activity changes after it.

**What to say:** "The models only ever see the grey part. Everything we report
is measured on the green part, which is later in time, so it is a fair test of
predicting the future."

---

## 2. Model comparison

**Purpose:** which detector is best, and by how much.

**Models, in one line each**

| Model | What it is |
|---|---|
| Random Forest | Many decision trees voting on each transaction's features |
| Isolation Forest | Looks for "unusual" items without ever seeing labels. A baseline |
| GraphSAGE | A graph neural network: also looks at each transaction's neighbours |
| GCN / GAT | Two other graph neural networks (the *rolling* variants retrain as time moves on) |
| Temporal GNN | A graph network that takes the time order into account |
| Subgraph-contrastive GNN | A graph network trained to tell illicit neighbourhoods from licit ones |

### Chart: bars per model

- **Blue bar** = test AUPRC. **Orange bar** = best illicit F1.
- **Dashed vertical lines** = F1 scores published in the original Elliptic paper
  (Weber et al. 2019): Random Forest 0.796, GCN 0.418. They let you compare with
  published work.
- Longer is better; 1.0 is perfect.

### Table

| Column | Meaning |
|---|---|
| Model | ★ marks the selected detector |
| Val AUPRC | Score on the validation period. **This picks the winner** |
| Test AUPRC | Score on the test period. Reported only, never used to choose |
| Threshold | The detector's own operating threshold on the risk score |
| Best illicit F1 | Its best balance of precision and recall |
| at threshold pct | Where that best point sits: 96 means "flag the top 4% of scores" |
| Precision / Recall | At that best point |

Current values:

| Model | Val AUPRC | Test AUPRC | Best F1 |
|---|---|---|---|
| Random Forest ★ | 0.986 | 0.803 | 0.808 |
| GAT (rolling) | 0.917 | 0.531 | 0.551 |
| Subgraph-contrastive GNN | 0.902 | 0.573 | 0.535 |
| GAT | 0.892 | 0.497 | 0.443 |
| GraphSAGE | 0.846 | 0.562 | 0.548 |
| GCN (rolling) | 0.842 | 0.554 | 0.561 |
| Temporal GNN | 0.785 | 0.426 | 0.447 |
| GCN | 0.783 | 0.472 | 0.506 |
| Isolation Forest | 0.096 | 0.036 | 0.001 |

Full table, including the tuned Random Forest and per-period F1:
`artifacts/results/comparison.md`.

**What to say:** "Every model scores lower on test than on validation. The test
period contains the shutdown at step 43, so this gap is the cost of the world
changing after training."

### Chart: Do Elliptic++'s 17 extra features help?

- Two bars per model: **blue** = the 165 standard features, **purple** = 182
  features (the 17 extras are real quantities such as BTC amounts and fees).
- Read the difference: Temporal GNN gains 0.16, GraphSAGE loses 0.07, Random
  Forest loses 0.02.
- This is an **ablation**: change one thing, keep the rest fixed, see the effect.

**What to say:** "More features are not automatically better, which is why the
headline results use the standard 165."

### Chart: Precision / recall vs threshold

- Lines per model; buttons switch between F1, Precision and Recall.
- **X axis**: how strict the cut-off is (95 = flag the top 5%). Further right =
  fewer alerts.
- Moving right, precision usually rises and recall falls.

### Chart: Precision-recall curves

- One line per model. Each point is one possible threshold.
- Up and to the right is better. **The area under a line is its AUPRC.**
- **Dashed horizontal line** = random guessing (6.5%).

### Confusion matrix

Pick a model. Four counts at its operating threshold on the 16,670 labelled test
transactions. For the Random Forest:

| | Predicted illicit | Predicted licit |
|---|---|---|
| Actually illicit | 565 caught | 518 missed |
| Actually licit | 4 false alarms | 15,583 correctly cleared |

**What to say:** "It almost never raises a false alarm, but it misses about half
of the illicit transactions. The next page shows where it misses them."

---

## 3. Stream replay

**Purpose:** can the detector keep up with data arriving over time, and does it
stay accurate?

This is a **replay of recorded data**: the test period is fed in one time step
at a time, as if live. A **sliding window** means each new batch is scored
together with the two steps before it, so links to recent transactions count.

| Figure | Value | Meaning |
|---|---|---|
| Mean batch latency | 89 ms | Average time to score one time step |
| Max batch latency | 147 ms | The slowest step |
| Throughput | 12,223 events/s | Transactions processed per second in the replay |
| Alerts raised | 569 | Transactions at or above the threshold |

The budget is 2,000 ms per batch. Going over it would switch the scorer to a
*degraded mode* that batches less often; a warning would list the steps.

| Chart | What it shows | How to read it |
|---|---|---|
| Alerts per time step (bars) | Alerts raised in each step | Tall until step 42, then almost nothing |
| Batch latency (line) | Milliseconds per step | A flat line far below 2,000 = it keeps up easily |
| Detection quality per time step (lines) | Precision (blue), recall (orange), F1 (grey) per step | The dashed line marks step 43 |

**The key finding:** before step 43 the detector caught 565 of 914 illicit
transactions (62%), with no false alarms. From step 43 on it caught 0 of 169,
and its only 4 alerts were false.

**What to say:** "This is concept drift: a model trained on old behaviour goes
stale when behaviour changes, like a spam filter facing a new kind of spam. It
is a known weakness on this dataset and the main limitation of any detector
trained once and left alone."

---

## 4. Synthetic data

**Purpose:** illicit examples are rare, so we generated artificial ones to give
the detectors more to learn from. This page asks two questions: do the fakes
look real, and do they help?

**Generators:** SMOTE and GraphSMOTE blend existing illicit examples into new
ones (GraphSMOTE also wires them into the graph). CTGAN and TVAE are neural
networks that learn to produce new rows. DiGress generates whole small graphs.

### Recommendation

The generator's own advice per detector, in words.

### Table: Generator comparison

| Column | Meaning | Good value |
|---|---|---|
| C2ST AUC | A classifier tries to tell real from fake | 0.5 = it cannot. 1.0 = fakes are obvious |
| MMD, W1 | Two distances between real and fake feature distributions | Lower. ✅ = under the 0.1 threshold |
| Degree / Clustering pass | For generators that create links: is the fake graph shaped realistically? | ✅. "—" = the generator makes no links |
| Δ val AUPRC | Change in a probe model's validation score when the fakes are added | Positive = helped |
| Synthetic edges, Fit (s) | Links created, and training time | - |

The caption gives the **noise floor**: the same measures between two samples of
*real* data (C2ST 0.50, MMD 0.024, W1 0.040). A generator near the floor is as
close to real data as real data is to itself.

Current reading: SMOTE and GraphSMOTE are indistinguishable from real rows
(C2ST 0.51 and 0.52); CTGAN, TVAE and DiGress are easy to spot (0.94 to 1.00).

### DiGress subgraph quality

| Figure | Value | Meaning |
|---|---|---|
| Validity | 66.8% | Generated graphs that are well formed |
| Uniqueness | 76.0% | Not duplicates of each other |
| Novelty | 76.5% | Not copies of real ones |
| Typology match | 50.6% | Shaped like a known laundering pattern |

The **bar chart** counts generated graphs per pattern (fan-in, fan-out, peel
chain, scatter-gather, other).

### Distribution plots (tabs)

Real versus synthetic distributions drawn on top of each other. The closer the
two shapes, the more realistic the generator.

### Chart: Does synthetic data help the real detectors?

- For each model: one bar for real data only, one per generator added.
- The caption names the biggest gain and biggest loss.
- Current reading: SMOTE lifts the Random Forest by 0.05; CTGAN lifts the
  Temporal GNN by 0.23; GraphSMOTE hurts the Subgraph-contrastive GNN by 0.20.

**What to say:** "Synthetic data only ever goes into training. Validation and
test stay 100% real, so these bars are directly comparable. The effect depends
heavily on which model you pair with which generator."

---

## 5. Entity investigation

**Purpose:** follow one transaction through detect, attribute and explain.

### Filter and table

Filter buttons: All, Top alerts, CTI-linked, Attributed, Unattributed.

| Column | Meaning |
|---|---|
| transaction | Its id in the graph |
| risk | The detector's score, as a bar |
| verdict | ILLICIT if the score reaches the threshold, otherwise LICIT |
| reported because | *top alert* = among the most suspicious. *CTI-linked* = touches an address on a threat feed, listed whatever its score |
| time step | Which snapshot it belongs to |
| attribution | The named actor, or "unattributed" |
| wallets | Addresses that sent (in) and received (out) it |
| explainer | Which method produced the explanation |
| fidelity | How well the explanation reproduces the score |
| money trail | Whether a path to known-illicit activity was traced |

Click a row to select it. A sentence in plain words then summarises that
transaction.

**What to say:** "None of the 25 top alerts is on a feed, so they are all
unattributed. The 12 CTI-linked transactions are on a feed, so they are named,
but the detector scored all 12 as licit. A blacklist entry and suspicious
behaviour are two different kinds of evidence."

### Tab: Summary

| Element | What it shows |
|---|---|
| Risk score, Verdict | The score and the decision |
| Dataset label | What Elliptic's own label says, if it has one |
| Time step | Its snapshot |
| Chart: Why the detector scored it this way | One bar per feature: how much the score drops when that feature is reset to a typical value. Red raised the score, blue lowered it. Feature names are anonymised by the dataset's authors |
| Attribution | Green box = named actor; blue box = no feed match |
| MITRE ATT&CK | Technique codes from a public catalogue of attacker methods, e.g. T1486 = data encrypted for ransom |
| Sent from / Paid to | The Bitcoin addresses involved; feed-listed ones are marked |
| Fund flow | Chains of transaction ids linking it to known-illicit activity, read left to right as money moving |

### Tab: Explanation graph

- **Circles** = transactions. Red = known illicit, blue = known licit, grey =
  unlabelled. **Gold ring** = the selected one. **Gold arrows** = a traced
  money trail.
- The explainer (SubgraphX) searched for the **smallest group of neighbouring
  transactions that still produces the same score**. That group is the drawing.

| Figure | Meaning |
|---|---|
| Fidelity | If the model saw only the drawn group, how much of the score is kept. Close to 1 = the drawing captures the real reason |
| Sparsity | How much of the neighbourhood was cut away. Higher = more focused |
| Subgraph nodes | Transactions in the drawing |
| Explainer | SubgraphX, or the simpler GNNExplainer when SubgraphX ran out of time |

### Tab: Report & downloads

The written forensic report for this transaction, and download buttons for it
and for the whole run. **STIX 2.1** is a standard file format for sharing threat
intelligence between security tools.

---

## 6. Wallets & actors

**Purpose:** the same analysis per wallet (address) instead of per transaction.
Feeds list addresses, so this is where naming someone is possible.

| Figure | Value | Meaning |
|---|---|---|
| Wallets | 822,942 | Addresses in the wallet graph |
| Links (payments) | 2,775,637 | Money flows between them |
| Illicit wallets | 14,266 | Labelled illicit |
| Illicit : licit | 1:17.6 | Rarer than at transaction level |

### Wallet detector

| Figure | Value | Meaning |
|---|---|---|
| Test AUPRC | 0.352 | Quality on unseen wallets. Harder than the transaction task |
| Validation AUPRC | 0.684 | Score on the tuning period |
| Best illicit F1 | 0.384 | Best balance of precision and recall |
| Operating threshold | 0.98 | The pass mark, tuned on validation |
| Flagged | 10.5% | Share of all wallets at or above it |

**What to say:** "This model's scores run high. At the default 0.5 it would flag
43% of all wallets. Tuning the threshold on validation data brings that to
10.5%, catching 58% of known-illicit wallets and 2.8% of known-licit ones."

### Chart: score distribution

- Bars show how risk scores are spread for known illicit (red) and known licit
  (blue) wallets, each scaled to 100%.
- **Dashed line** = the threshold; everything to its right is flagged.
- Overlap between red and blue is where the detector confuses the two.

### Table: Named actors

| Column | Meaning |
|---|---|
| actor | The name the feed gives: ransomware family, scam site or sanctioned party |
| feed | Which blacklist lists it |
| what the feed says | Category and type |
| sanction programmes | For OFAC entries: the legal programme, e.g. CYBER2 = malicious cyber activity |
| ransom payments / received | For ransomware: payments recorded and their USD value |
| active | First and last recorded payment |
| wallets in dataset | How many of its wallets appear in our data |
| flagged | How many of those the wallet detector flagged |
| ATT&CK | Technique codes linked to it |

Below: a selector to download any actor's STIX bundle.

---

## 7. Threat feeds

**Purpose:** show what the blacklists contain and how little of them overlaps
the dataset. This is the reason most alerts are unattributed.

| Figure | Value | Meaning |
|---|---|---|
| Feed addresses (all coins) | 18,102 | Every address on the three feeds |
| Valid Bitcoin addresses | 12,807 | Bitcoin entries that pass a checksum test, counted once |
| Found in the dataset | 11 | Of those, how many exist as a wallet in our data |
| Labelled illicit by Elliptic++ | 0 | Of the 11, how many the dataset itself calls illicit |

### Table: How much of each feed is in the dataset?

A funnel per feed, left to right:

| Feed | Bitcoin entries | Valid, unique | Rejected | Found in wallet graph | Transactions touched |
|---|---|---|---|---|---|
| OFAC sanctions | 532 | 531 | 1 | 2 | 26 |
| Ransomwhere | 11,186 | 11,186 | 0 | 7 | 7 |
| CryptoScamDB | 1,364 | 1,090 | 4 | 2 | 2 |

*Transactions touched* = dataset transactions that send from or pay to a listed
address.

**What to say:** "Matching works; there is just very little to match. The feeds
cover other years and other coins than this dataset. And of the 11 wallets that
do match, the dataset labels none as illicit, so a feed listing and a dataset
label do not simply repeat each other."

### Table: Listed wallets found in the dataset

One row per matched wallet: its address, actor, feed, category, programme, ransom
received, ATT&CK codes, whether the detector flagged it, and the dataset's label.

### Inside each feed (tabs)

| Tab | Charts | What they show |
|---|---|---|
| OFAC sanctions | Two bar charts | Sanctioned parties with the most Bitcoin addresses; addresses per sanction programme. 532 addresses belong to 65 named parties |
| Ransomwhere | Four figures, two bar charts | Payment addresses, families, payments and total ransom; families ranked by ransom received; ransom per year |
| CryptoScamDB | Two bar charts | Addresses by coin (most are not Bitcoin); Bitcoin addresses by scam type |

---

## 8. Live chain

**Purpose:** the same detect, attribute, explain loop running in real time.

**Setup to explain:** a real Bitcoin node runs on the laptop in **regtest**
mode, a private sandbox network with worthless coins. A simulator makes ordinary
payments every five seconds and, on request, a ransomware laundering campaign.
A monitor scores every address in every new block.

**Two detectors:**

- **Rules**: hand-written laundering patterns plus closeness to a blacklisted
  address.
- **Trained model**: a Random Forest that learned from labelled data produced by
  an earlier simulation. It looks at behaviour only and never sees the
  blacklist.

**Laundering stages** (the simulated campaign, one per block):

| Stage | Meaning |
|---|---|
| Ransom | The victim pays the attacker's address, which goes on the blacklist |
| Peel chain | The money hops through fresh addresses, shaving a little off at each hop |
| Fan-out | The rest is split across eight "mule" addresses |
| Sweep | The mules send everything to one address |
| Cash-out | That address pays into an exchange |

### Top row

| Figure | Meaning |
|---|---|
| Block height | Blocks on the chain; grows by one every few seconds |
| Addresses / Transactions | Activity seen so far |
| Alerts | Addresses flagged by either detector |
| Precision (recall underneath) | Alerts that are real attacker addresses / attacker addresses caught. Known exactly because the attack is simulated |
| Block latency (ms) | Time to read and score one block. Budget 2,000 ms |

A **red banner** appears while a campaign runs and names the current stage.
**Start attack** (top right) launches one.

### Tab: Alerts

- **Table**: one row per flagged address. *risk* = the higher of the two
  detectors' scores. *detected by* = rules, trained model, or both.
  *attribution* = the group the feed names; "linked to … (fund flow)" means the
  address is not on the feed but its money traces back to one that is. *link to
  CTI* = how many hops away. *ground truth* = its real role in the simulated
  attack.
- **Chain activity**: the simulator's latest transactions. Red dot = part of the
  attack, grey = normal traffic.

### Tab: Investigate

For the alert chosen in the selector above the tabs:

| Chart | What it shows | How to read it |
|---|---|---|
| Why the rules flagged it (orange) | Points each matching rule added | Every address starts at -2.6. More than 2.6 points in total pushes the rule score past 0.5 |
| What drove the trained model's score (purple) | How much the model's score drops when one behaviour is reset to normal | Longer bar = stronger reason. No blacklist information is used |

The left column gives the verdict, which detector fired, attribution, the money
trail, ATT&CK codes and the real role. The forensic report is at the bottom.

### Tab: Fund-flow graph

- **Boxes** = addresses. Dark red = on the blacklist, orange = flagged (with its
  risk), grey = other. **Blue border** = the selected alert.
- **Arrows** = payments, labelled in BTC. "N hop(s)" = distance from the
  blacklisted address.
- Buttons choose how many hops around the alert to draw.

**What to say:** "Read it left to right: ransom, peel chain, fan-out, sweep,
exchange. The last box is where a compliance team would freeze the deposit."

### Tab: Detection quality

| Element | What it shows |
|---|---|
| Table: Detector comparison | One row each for the rules, the trained model, and either. Columns: alerts, attacker addresses caught, false alarms, missed, precision, recall, blocks to detect |
| Paragraph: About the trained model | What it was trained on (13,980 labelled snapshots from 20 simulated campaigns, a different random seed from this chain) and how it did on held-out campaigns |
| Chart: What the model learned to look at | Feature importance. Top three: how fast the sender turned its money around, BTC received, number of distinct senders |
| Table: Detection by laundering stage | Per stage: addresses, how many flagged, and how many by each detector |
| Chart: New alerts per block | Spikes line up with campaign stages |
| Chart: Time to score each block | Milliseconds per block against the 2,000 ms budget |

**What to say:** "The rules are precise because they anchor on the blacklist.
The trained model needs no blacklist and still catches nearly every attacker
address, but it raises false alarms: an ordinary wallet paying a little and
sending the rest to a fresh change address looks just like a peel chain. The two
are complementary."

### Tab: Data

Download buttons: the run as a labelled dataset (addresses, payments, and
per-block snapshots, which are the trained model's training data) and the live
STIX bundle.

---

## 9. Demo control

**Purpose:** run the demo without touching a terminal.

| Element | What it does |
|---|---|
| Start attack | Asks the simulator for a campaign on the next block |
| Reset live chain | Deletes the test chain and its outputs; the next start begins fresh. Asks for confirmation |
| Trained model line | Whether the monitor is using the trained model |
| Components table | One row per container: state, Docker status, last block handled |
| Batch demo banner | Whether the batch pipeline is running, finished or failed |
| Logs | The last lines each component printed; downloadable |

---

## 10. Reproduce

**Purpose:** prove every number can be rebuilt.

| Element | What it shows |
|---|---|
| System overview (diagram) | Boxes for each stage and arrows for data flowing between them |
| Commands, in order | The script for each step and what it writes |
| Data sources (table) | Every raw file with its size, download time and **SHA-256** checksum, a fingerprint that proves which version was used |
| Graph summaries | Fingerprint, node, edge and feature counts for both graphs |
| How fresh is each result? (table) | When each result file was written, so stale results stand out |

---

## Three limits to state yourself

1. **Attribution coverage is tiny by nature.** The blacklists and the dataset
   barely overlap (11 wallets).
2. **Every detector degrades after step 43.** Stream replay shows it.
3. **The live demo is a simulation.** Its scores show the pipeline works end to
   end; they are not real-world accuracy.
