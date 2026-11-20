"""Schema-faithful mock raw data (Member 1).

The real datasets need a Kaggle account, a Google-Drive download and a request
form, which makes CI and a fresh clone awkward. :func:`make_mock` writes files
with *exactly* the column names, shapes and value encodings of the real ones,
so ``scripts/build_data.py`` runs end to end and the property tests have
something to chew on::

    python -m bfp.data.mock --out data/mock
    python scripts/build_data.py --raw data/mock/elliptic --feeds data/mock/feeds

The numbers are random. **Mock output is never a result** - anything reported
in the write-up has to come from the real datasets.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from .address import b58check

__all__ = ["make_mock", "b58check", "WALLET_FEATURES", "ELLIPTICPP_EXTRA_FEATURES"]

#: The 17 de-anonymised transaction features Elliptic++ adds.
ELLIPTICPP_EXTRA_FEATURES = [
    "in_txs_degree", "out_txs_degree", "total_BTC", "fees", "size",
    "num_input_addresses", "num_output_addresses",
    "in_BTC_min", "in_BTC_max", "in_BTC_mean", "in_BTC_median", "in_BTC_total",
    "out_BTC_min", "out_BTC_max", "out_BTC_mean", "out_BTC_median", "out_BTC_total",
]

_WALLET_SCALARS = [
    "num_txs_as_sender", "num_txs_as_receiver", "first_block_appeared_in",
    "last_block_appeared_in", "lifetime_in_blocks", "total_txs",
    "first_sent_block", "first_received_block", "num_timesteps_appeared_in",
]
_WALLET_GROUPS = [
    "btc_transacted", "btc_sent", "btc_received", "fees", "fees_as_share",
    "blocks_btwn_txs", "blocks_btwn_input_txs", "blocks_btwn_output_txs",
    "transacted_w_address",
]
#: 54 Elliptic++ wallet-behaviour columns.
WALLET_FEATURES = _WALLET_SCALARS + [
    f"{g}_{s}" for g in _WALLET_GROUPS for s in ("total", "min", "max", "mean", "median")]

_TIME_STEPS = 49


def _address(rng: np.random.Generator, version: int = 0x00) -> str:
    return b58check(bytes([version]) + rng.integers(0, 256, size=20, dtype=np.uint8).tobytes())


def _labels(rng: np.random.Generator, n: int) -> np.ndarray:
    """Elliptic class codes with a realistically lopsided mix."""
    return rng.choice(np.array(["1", "2", "unknown"]), size=n, p=[0.10, 0.60, 0.30])


def _within_step_edges(rng: np.random.Generator, ids_by_step: list[np.ndarray],
                       per_node: float = 2.0) -> pd.DataFrame:
    """Edges that never cross a time step - the real Elliptic property."""
    src, dst = [], []
    for ids in ids_by_step:
        if ids.size < 2:
            continue
        m = int(round(per_node * ids.size))
        a = rng.choice(ids, size=m)
        b = rng.choice(ids, size=m)
        keep = a != b
        src.append(a[keep])
        dst.append(b[keep])
    if not src:
        return pd.DataFrame({"a": np.array([], dtype=np.int64), "b": np.array([], dtype=np.int64)})
    return pd.DataFrame({"a": np.concatenate(src), "b": np.concatenate(dst)})


# --------------------------------------------------------------------------- #
# datasets
# --------------------------------------------------------------------------- #
def _make_transactions(rng: np.random.Generator, nodes_per_step: int):
    """Shared transaction skeleton: Elliptic and Elliptic++ use the same txIds."""
    n = nodes_per_step * _TIME_STEPS
    tx_ids = rng.choice(np.arange(230000000, 230000000 + 20 * n), size=n, replace=False)
    time_step = np.repeat(np.arange(1, _TIME_STEPS + 1), nodes_per_step)
    classes = _labels(rng, n)
    local = rng.standard_normal((n, 93))
    agg = rng.standard_normal((n, 72))
    ids_by_step = [tx_ids[time_step == t] for t in range(1, _TIME_STEPS + 1)]
    edges = _within_step_edges(rng, ids_by_step)
    return tx_ids, time_step, classes, local, agg, edges


def _write_elliptic(path: str, tx_ids, time_step, classes, local, agg, edges) -> str:
    os.makedirs(path, exist_ok=True)
    # The Kaggle features file has NO header: txId, time step, 93 local, 72 aggregate.
    feats = np.column_stack([tx_ids.astype(np.float64), time_step.astype(np.float64), local, agg])
    pd.DataFrame(feats).to_csv(os.path.join(path, "elliptic_txs_features.csv"),
                               header=False, index=False)
    pd.DataFrame({"txId": tx_ids, "class": classes}).to_csv(
        os.path.join(path, "elliptic_txs_classes.csv"), index=False)
    edges.rename(columns={"a": "txId1", "b": "txId2"}).to_csv(
        os.path.join(path, "elliptic_txs_edgelist.csv"), index=False)
    return path


def _write_ellipticpp(path: str, rng, tx_ids, time_step, classes, local, agg, edges,
                      addresses) -> str:
    os.makedirs(path, exist_ok=True)
    n = len(tx_ids)
    cols = {"txId": tx_ids, "Time step": time_step}
    for i in range(93):
        cols[f"Local_feature_{i + 1}"] = local[:, i]
    for i in range(72):
        cols[f"Aggregate_feature_{i + 1}"] = agg[:, i]
    for name in ELLIPTICPP_EXTRA_FEATURES:
        # raw, un-standardised magnitudes - what normalize=auto log1p-z-scores
        cols[name] = np.abs(rng.lognormal(mean=1.0, sigma=1.5, size=n)).round(6)
    pd.DataFrame(cols).to_csv(os.path.join(path, "txs_features.csv"), index=False)
    pd.DataFrame({"txId": tx_ids, "class": classes}).to_csv(
        os.path.join(path, "txs_classes.csv"), index=False)
    edges.rename(columns={"a": "txId1", "b": "txId2"}).to_csv(
        os.path.join(path, "txs_edgelist.csv"), index=False)

    # Actors dataset: wallet <-> transaction edge lists.
    m = min(4 * n, 6 * len(addresses))
    pd.DataFrame({"input_address": rng.choice(addresses, size=m),
                  "txId": rng.choice(tx_ids, size=m)}).drop_duplicates().to_csv(
        os.path.join(path, "AddrTx_edgelist.csv"), index=False)
    pd.DataFrame({"txId": rng.choice(tx_ids, size=m),
                  "output_address": rng.choice(addresses, size=m)}).drop_duplicates().to_csv(
        os.path.join(path, "TxAddr_edgelist.csv"), index=False)
    return path


def _write_wallets(path: str, rng, addresses) -> str:
    os.makedirs(path, exist_ok=True)
    n = len(addresses)
    cols = {"address": addresses, "Time step": rng.integers(1, _TIME_STEPS + 1, size=n)}
    # The real release keeps classes in their own file, one row per address.
    pd.DataFrame({"address": addresses, "class": _labels(rng, n)}).to_csv(
        os.path.join(path, "wallets_classes.csv"), index=False)
    for name in WALLET_FEATURES:
        if name.startswith(("num_", "first_", "last_", "lifetime_", "total_txs")):
            cols[name] = rng.integers(0, 500000, size=n)
        elif "share" in name:
            cols[name] = rng.random(n).round(6)
        else:
            cols[name] = np.abs(rng.lognormal(mean=0.5, sigma=2.0, size=n)).round(6)
    pd.DataFrame(cols).to_csv(os.path.join(path, "wallets_features.csv"), index=False)

    m = 3 * n
    pd.DataFrame({"input_address": rng.choice(addresses, size=m),
                  "output_address": rng.choice(addresses, size=m)}).drop_duplicates().to_csv(
        os.path.join(path, "AddrAddr_edgelist.csv"), index=False)
    return path


def _write_elliptic2(path: str, rng, n_nodes: int = 900, n_suspicious: int = 20,
                     n_licit: int = 40, n_background: int = 300) -> str:
    """``n_nodes`` clusters inside subgraphs, plus ``n_background`` that are in none."""
    os.makedirs(path, exist_ok=True)
    n_total = n_nodes + n_background
    all_ids = rng.choice(np.arange(500000, 500000 + 10 * n_total), size=n_total, replace=False)
    cl_ids = all_ids[:n_nodes]
    feats = {"clId": all_ids}
    for i in range(1, 44):
        feats[f"feat#{i}"] = np.abs(rng.lognormal(mean=0.0, sigma=1.5, size=n_total)).round(6)
    pd.DataFrame(feats).to_csv(os.path.join(path, "background_nodes.csv"), index=False)

    n_cc = n_suspicious + n_licit
    cc_ids = np.arange(1, n_cc + 1)
    cc_label = np.array(["suspicious"] * n_suspicious + ["licit"] * n_licit)
    order = rng.permutation(n_cc)
    cc_ids, cc_label = cc_ids[order], cc_label[order]
    pd.DataFrame({"ccId": cc_ids, "ccLabel": cc_label}).sort_values("ccId").to_csv(
        os.path.join(path, "connected_components.csv"), index=False)

    # every background node belongs to one component; a few sit in two
    assign = rng.permutation(n_nodes)
    members: list[tuple[int, int]] = []
    chunks = np.array_split(assign, n_cc)
    for cc, chunk in zip(cc_ids, chunks):
        members.extend((int(cl_ids[i]), int(cc)) for i in chunk)
    shared = rng.choice(n_nodes, size=max(n_nodes // 25, 1), replace=False)
    for i in shared:
        members.append((int(cl_ids[i]), int(rng.choice(cc_ids))))
    membership = pd.DataFrame(members, columns=["clId", "ccId"]).drop_duplicates()
    membership.sort_values(["ccId", "clId"]).to_csv(os.path.join(path, "nodes.csv"), index=False)

    # edges inside each component (Elliptic2 ships them per subgraph)
    src, dst, ecc = [], [], []
    for cc, group in membership.groupby("ccId"):
        ids = group["clId"].to_numpy()
        if ids.size < 2:
            continue
        m = int(round(1.5 * ids.size))
        a, b = rng.choice(ids, size=m), rng.choice(ids, size=m)
        keep = a != b
        src.append(a[keep])
        dst.append(b[keep])
        ecc.append(np.full(int(keep.sum()), cc))
    pd.DataFrame({"clId1": np.concatenate(src), "clId2": np.concatenate(dst),
                  "ccId": np.concatenate(ecc)}).to_csv(
        os.path.join(path, "edges.csv"), index=False)
    # the background graph also links subgraph nodes to clusters outside any subgraph
    outside = rng.choice(all_ids[n_nodes:], size=n_nodes)
    pd.DataFrame({"clId1": np.concatenate([*src, cl_ids]),
                  "clId2": np.concatenate([*dst, outside])}) \
        .drop_duplicates().to_csv(os.path.join(path, "background_edges.csv"), index=False)
    return path


# --------------------------------------------------------------------------- #
# feeds
# --------------------------------------------------------------------------- #
def _write_feeds(path: str, rng, addresses) -> str:
    """OFAC / Ransomwhere / CryptoScamDB look-alikes.

    Some entries are wallets that exist in the mock graph (so the alignment
    report has something to find) and some are not. The SDN list carries
    exactly one deliberately broken row - a TRON address filed under "XBT",
    which is the real failure mode of the live list - so the strict-validation
    counter has something to catch.
    """
    os.makedirs(path, exist_ok=True)
    pool = list(rng.choice(addresses, size=16, replace=False))
    fresh = [_address(rng, 0x05) for _ in range(12)]

    ofac = pool[:6] + fresh[:4]
    tron = b58check(bytes([0x41]) + rng.integers(0, 256, size=20, dtype=np.uint8).tobytes())

    def sdn_entry(uid: int, program: str, currency: str, address: str) -> str:
        # two addresses share each mock entity, as real SDN entries list several wallets
        return f"""  <sdnEntry>
    <uid>{uid}</uid>
    <lastName>MOCK SANCTIONED ENTITY {(uid - 36000) // 2}</lastName>
    <sdnType>Entity</sdnType>
    <programList><program>{program}</program></programList>
    <idList>
      <id>
        <uid>{uid + 1000}</uid>
        <idType>Digital Currency Address - {currency}</idType>
        <idNumber>{address}</idNumber>
      </id>
    </idList>
  </sdnEntry>"""

    entries = "\n".join(sdn_entry(36000 + i, "CYBER2", "XBT", a) for i, a in enumerate(ofac))
    entries += "\n" + sdn_entry(36000 + len(ofac), "DPRK3", "XBT", tron)
    entries += "\n" + sdn_entry(36001 + len(ofac), "CYBER2", "ETH",
                                "0x72a5843cc08275C8171E582972Aa4fDa8C397B2A")
    with open(os.path.join(path, "sdn.xml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" standalone="yes"?>\n'
                '<sdnList xmlns="https://tempuri.org/sdnList.xsd">\n'
                f'  <publshInformation><Publish_Date>01/01/2026</Publish_Date>'
                f'</publshInformation>\n{entries}\n</sdnList>\n')

    with open(os.path.join(path, "ofac_sanctioned_addresses_XBT.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(ofac) + "\n")

    families = ["WannaCry", "Locky", "Conti", "REvil", "Ryuk"]
    ransom = pool[6:13] + fresh[4:9]
    with open(os.path.join(path, "ransomwhere_export.json"), "w", encoding="utf-8") as f:
        json.dump({"result": [
            {"address": a, "blockchain": "bitcoin", "family": families[i % len(families)],
             "balance": 0, "createdAt": "2026-01-01T00:00:00.000Z",
             # amount in satoshi, time in Unix seconds, like the real export
             "transactions": [{"hash": f"{i:02x}{j:02x}" * 16, "time": 1590000000 + 86400 * j,
                               "amount": 50_000_000 * (j + 1), "amountUSD": 4500.0 * (j + 1)}
                              for j in range(i % 3)]}
            for i, a in enumerate(ransom)]}, f, indent=1)

    scam = pool[13:16] + fresh[9:]
    lines = ["# mock CryptoScamDB blacklist"]
    for i, a in enumerate(scam):
        lines += [f"- name: mock-scam-{i}", f"  url: http://mock-scam-{i}.example",
                  "  category: Scamming", "  subcategory: Fake ICO",
                  "  addresses:", "    BTC:", f"    - {a}"]
    # CryptoScamDB really does list Ethereum addresses alongside Bitcoin ones,
    # and most of its entries have no addresses at all
    lines += ["- name: mock-scam-eth", "  category: Scamming", "  addresses:", "    ETH:",
              "    - '0xD0cC2B24980CBCCA47EF755Da88B220a82291407'",
              "- name: mock-scam-no-address", "  category: Phishing"]
    with open(os.path.join(path, "cryptoscamdb_urls.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def make_mock(out_dir: str, seed: int = 1, nodes_per_step: int = 40,
              n_addresses: int | None = None) -> dict[str, str]:
    """Write mock raw files for every dataset and feed under ``out_dir``.

    Returns a mapping from dataset name (plus ``"feeds"``) to its directory, so
    tests and scripts can pass the paths straight to
    :meth:`~bfp.data.builder.GraphBuilderImpl.build`.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    n_addresses = n_addresses or 12 * nodes_per_step

    tx = _make_transactions(rng, nodes_per_step)
    addresses = np.array(sorted({_address(rng, 0x00 if i % 4 else 0x05)
                                 for i in range(n_addresses)}))

    paths = {
        "elliptic": _write_elliptic(os.path.join(out_dir, "elliptic"), *tx),
        "elliptic++": _write_ellipticpp(os.path.join(out_dir, "ellipticpp"), rng, *tx, addresses),
        "elliptic++wallets": _write_wallets(os.path.join(out_dir, "ellipticpp_wallets"), rng,
                                            addresses),
        "elliptic2": _write_elliptic2(os.path.join(out_dir, "elliptic2"), rng),
        "feeds": _write_feeds(os.path.join(out_dir, "feeds"), rng, addresses),
    }
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description="Write schema-faithful mock raw data")
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nodes-per-step", type=int, default=40)
    a = ap.parse_args()
    paths = make_mock(a.out, seed=a.seed, nodes_per_step=a.nodes_per_step)
    for name, p in paths.items():
        print(f"[mock] {name:20s} -> {p}")
    print("\nMock numbers are never results. Build with:\n"
          f"  python scripts/build_data.py --raw {paths['elliptic']} "
          f"--feeds {paths['feeds']} --out artifacts/mock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
