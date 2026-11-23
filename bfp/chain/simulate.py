"""Regtest traffic simulator for the live demo.

Drives a local Bitcoin Core node in ``-regtest`` mode (no real money, no
faucet). Every round it creates licit background traffic, optionally advances
a simulated ransomware laundering campaign, and mines one block:

background (licit)
    users pay a merchant and each other, deposit to an exchange; the exchange
    batches withdrawals (a fan-out that is a deliberate false-positive trap);
    the merchant occasionally consolidates (a fan-in trap).

campaign (illicit, one stage per block, triggered by a control file or a timer)
    1. victim pays a ransom to address R          -> R is published in a *simulated* CTI feed
    2. peel chain: R -> h1 -> ... -> h5, each hop peels 5-10% to a cash-out address
    3. fan-out (smurfing) from h5 to 8 mule addresses
    4. each mule sweeps to one consolidation address C
    5. C sweeps everything to an exchange deposit address (cash-out)

The attacker path is built with explicit UTXOs (``send`` with ``inputs`` and
``add_inputs: false``) so the on-chain shape is exactly the typology above.
Ground truth (address -> role) is written to ``artifacts/live/ground_truth.json``
so the monitor can report live precision / recall. Everything is labelled
SIMULATED; nothing here touches mainnet.

Run:  python -m bfp.chain.simulate            (or scripts/chain_simulate.py)
Trigger a campaign now:  python scripts/chain_ctl.py attack
"""
from __future__ import annotations

import argparse
import os
import random
import time
from decimal import Decimal

from ._io import live_path, read_json, write_json
from .graph import canon
from .rpc import BitcoinRPC, RPCError, btc, sats

__all__ = ["Simulator", "main"]

USERS = [f"user{i}" for i in range(6)]
WALLETS = ["miner", *USERS, "merchant", "exchange", "victim", "attacker"]
FEE_RATE = 2           # sat/vB
FAMILY = "DemoLocker (simulated)"


class Simulator:
    def __init__(self, rpc: BitcoinRPC, interval_s: float = 5.0, seed: int = 42,
                 attack_at: int = 8, attack_every: int = 40, live_dir: str | None = None,
                 log=print) -> None:
        self.rpc = rpc
        self.w = {name: rpc.for_wallet(name) for name in WALLETS}
        self.interval_s = interval_s
        self.rng = random.Random(seed)
        self.attack_at = attack_at
        self.attack_every = attack_every
        self.live_dir = live_dir
        self.log = log
        self.round = 0
        self.campaign: dict | None = None
        self.campaign_count = 0
        self.auto_campaigns = bool(attack_at or attack_every)   # off after a stop request
        self.events: list[dict] = []
        self.miner_addr = ""

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def _path(self, *p: str) -> str:
        return live_path(*p, root=self.live_dir)

    def setup(self) -> None:
        self.rpc.wait_ready(log=self.log)
        fresh = self.rpc.getblockcount() == 0
        if fresh:
            # new chain: previous feed / ground truth refer to addresses that no longer exist
            for f in ("demo_feed.json", "ground_truth.json"):
                try:
                    os.remove(self._path(f))
                except OSError:
                    pass
        loaded = set(self.rpc.listwallets())
        on_disk = {w["name"] for w in self.rpc.listwalletdir().get("wallets", [])}
        for name in WALLETS:
            if name in loaded:
                continue
            if name in on_disk:
                self.rpc.loadwallet(name)
            else:
                self.rpc.createwallet(name)
        self.miner_addr = self.w["miner"].getnewaddress("coinbase")
        height = self.rpc.getblockcount()
        if height < 110:
            self.log(f"[sim] mining {110 - height} blocks to mature coinbase")
            self.rpc.generatetoaddress(110 - height, self.miner_addr)
        if fresh or Decimal(str(self.w["victim"].getbalance())) < 3:
            self._fund_wallets()
        gt = read_json(self._path("ground_truth.json"), {}) or {}
        self.campaign_count = len(gt.get("campaigns", []))

    def _fund_wallets(self) -> None:
        plan = {**{u: 10 for u in USERS}, "merchant": 2, "exchange": 40, "victim": 20}
        outs = {self.w[n].getnewaddress("funding"): btc(sats(v)) for n, v in plan.items()}
        txid = self.w["miner"].sendmany("", outs)
        self._event("funding", f"miner funded {len(outs)} wallets", [txid])
        self.rpc.generatetoaddress(1, self.miner_addr)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _event(self, kind: str, text: str, txids: list[str] | None = None,
               illicit: bool = False) -> None:
        ev = {"round": self.round, "kind": kind, "text": text, "txids": txids or [],
              "illicit": illicit, "time": time.strftime("%H:%M:%S")}
        self.events = (self.events + [ev])[-60:]
        self.log(f"[sim] r{self.round} {kind}: {text}")

    def _vout(self, txid: str, address: str) -> tuple[int, int]:
        tx = self.rpc.getrawtransaction(txid, 1)
        key = canon(address)
        for o in tx["vout"]:
            if canon(o.get("scriptPubKey", {}).get("address")) == key:
                return int(o["n"]), sats(o["value"])
        raise RuntimeError(f"{address} not paid by {txid}")

    def _spend(self, wallet: str, inputs: list[dict], outputs: list[tuple[str, int]]) -> str:
        """Spend exactly ``inputs`` into ``outputs`` (sats); fee comes off output 0."""
        res = self.w[wallet].send(
            [{addr: btc(v)} for addr, v in outputs], None, "unset", FEE_RATE,
            {"inputs": [{"txid": i["txid"], "vout": i["vout"]} for i in inputs],
             "add_inputs": False, "subtract_fee_from_outputs": [0]})
        return res["txid"]

    def _new(self, wallet: str, label: str = "") -> str:
        return self.w[wallet].getnewaddress(label)

    def _bal(self, wallet: str) -> Decimal:
        return Decimal(str(self.w[wallet].getbalances()["mine"]["trusted"]))

    # ------------------------------------------------------------------ #
    # licit background traffic
    # ------------------------------------------------------------------ #
    def background(self) -> None:
        r = self.rng
        for u in [*USERS, "victim"]:         # keep everyone solvent
            if self._bal(u) < (4 if u == "victim" else 1):
                txid = self.w["miner"].sendtoaddress(self._new(u, "topup"), btc(sats(5)))
                self._event("topup", f"miner topped up {u}", [txid])
        for _ in range(r.randint(2, 4)):
            kind = r.choices(["shop", "p2p", "deposit"], weights=[5, 3, 2])[0]
            u = r.choice(USERS)
            try:
                if kind == "shop":
                    amt = r.uniform(0.01, 0.3)
                    to, who = self._new("merchant", "sale"), "merchant"
                elif kind == "p2p":
                    v = r.choice([x for x in USERS if x != u])
                    amt, to, who = r.uniform(0.05, 0.8), self._new(v, "p2p"), v
                else:
                    amt, to, who = r.uniform(0.3, 1.5), self._new("exchange", "deposit"), "exchange"
                txid = self.w[u].sendtoaddress(to, btc(sats(round(amt, 6))))
                self._event(kind, f"{u} paid {who} {amt:.4f} BTC", [txid])
            except RPCError as exc:
                self._event("skip", f"{kind} by {u} failed: {exc.message}")
        if r.random() < 0.25 and self._bal("exchange") > 5:
            payees = r.sample(USERS, k=r.randint(5, 6))
            outs = {self._new(p, "withdrawal"): btc(sats(round(r.uniform(0.1, 0.6), 6))) for p in payees}
            outs[self._new("exchange", "hot")] = btc(sats(round(r.uniform(0.1, 0.4), 6)))
            txid = self.w["exchange"].sendmany("", outs)
            self._event("withdrawals", f"exchange batched {len(outs)} payouts (licit fan-out)", [txid])
        if r.random() < 0.12 and self._bal("merchant") > 0.5:
            txid = self.w["merchant"].sendall([self._new("merchant", "cold")])["txid"]
            self._event("consolidate", "merchant swept takings to cold storage (licit fan-in)", [txid])

    # ------------------------------------------------------------------ #
    # simulated ransomware laundering campaign
    # ------------------------------------------------------------------ #
    def _role(self, addr: str, role: str) -> None:
        self.campaign["roles"][canon(addr)] = role

    def start_campaign(self) -> None:
        self.campaign_count += 1
        cid = f"campaign-{self.campaign_count}"
        ransom = self._new("attacker", f"{cid}-ransom")
        amount = sats(round(self.rng.uniform(1.8, 3.2), 4))
        txid = self.w["victim"].sendtoaddress(ransom, btc(amount))
        vout, value = self._vout(txid, ransom)
        height = self.rpc.getblockcount() + 1
        self.campaign = {"id": cid, "family": FAMILY, "started_height": height, "stage": "peel",
                         "hop": 0, "roles": {}, "utxo": {"txid": txid, "vout": vout,
                                                         "value": value, "address": ransom}}
        self._role(ransom, "ransom_address")
        self._publish_feed(ransom, height)
        self._event("ransom", f"victim paid {btc(amount)} BTC ransom to {ransom[:16]}... "
                    f"(reported to the simulated Ransomwhere feed)", [txid], illicit=True)
        self._save_ground_truth()

    def _publish_feed(self, address: str, height: int) -> None:
        path = self._path("demo_feed.json")
        feed = read_json(path, {}) or {}
        entries = feed.get("entries", [])
        entries.append({"feed": "ransomwhere", "address": address, "family": FAMILY,
                        "category": "ransomware", "listed_at_height": height,
                        "note": "SIMULATED threat-intel entry for the regtest demo"})
        write_json(path, {"entries": entries, "simulated": True})

    def _save_ground_truth(self) -> None:
        path = self._path("ground_truth.json")
        gt = read_json(path, {}) or {}
        camps = [c for c in gt.get("campaigns", []) if c["id"] != self.campaign["id"]]
        camps.append({k: v for k, v in self.campaign.items() if k != "utxo"})
        write_json(path, {"campaigns": camps, "simulated": True})

    def advance_campaign(self) -> None:
        c = self.campaign
        u = c["utxo"]
        if c["stage"] == "peel":
            c["hop"] += 1
            nxt = self._new("attacker", f"{c['id']}-hop{c['hop']}")
            out = self._new("attacker", f"{c['id']}-peel{c['hop']}")
            peel = int(u["value"] * self.rng.uniform(0.05, 0.10))
            txid = self._spend("attacker", [u], [(nxt, u["value"] - peel), (out, peel)])
            self._role(nxt, f"peel_hop_{c['hop']}")
            self._role(out, "peel_cash_out")
            vout, value = self._vout(txid, nxt)
            c["utxo"] = {"txid": txid, "vout": vout, "value": value, "address": nxt}
            self._event("peel", f"{c['id']} peel hop {c['hop']}: {btc(peel)} BTC peeled off",
                        [txid], illicit=True)
            if c["hop"] >= 5:
                c["stage"] = "fanout"
        elif c["stage"] == "fanout":
            mules = [self._new("attacker", f"{c['id']}-mule{i}") for i in range(8)]
            share = u["value"] // len(mules)
            outs = [(mules[0], u["value"] - share * (len(mules) - 1))] + [(m, share) for m in mules[1:]]
            txid = self._spend("attacker", [u], outs)
            c["mules"] = []
            for m in mules:
                self._role(m, "mule")
                vout, value = self._vout(txid, m)
                c["mules"].append({"txid": txid, "vout": vout, "value": value, "address": m})
            self._event("fan-out", f"{c['id']} split funds across {len(mules)} mule addresses",
                        [txid], illicit=True)
            c["stage"] = "sweep"
        elif c["stage"] == "sweep":
            cons = self._new("attacker", f"{c['id']}-consolidation")
            self._role(cons, "consolidation")
            txids, utxos = [], []
            for m in c.pop("mules"):
                txid = self._spend("attacker", [m], [(cons, m["value"])])
                vout, value = self._vout(txid, cons)
                txids.append(txid)
                utxos.append({"txid": txid, "vout": vout, "value": value})
            c["cons_utxos"] = utxos
            self._event("sweep", f"{c['id']} mules swept into one consolidation address",
                        txids, illicit=True)
            c["stage"] = "cashout"
        elif c["stage"] == "cashout":
            deposit = self._new("exchange", "deposit")
            utxos = c.pop("cons_utxos")
            total = sum(x["value"] for x in utxos)
            txid = self._spend("attacker", utxos, [(deposit, total)])
            c["roles"][canon(deposit)] = "exchange_deposit_receiving_illicit"
            self._event("cash-out", f"{c['id']} cashed out {btc(total)} BTC to an exchange deposit",
                        [txid], illicit=True)
            c["stage"] = "done"
            c["finished_height"] = self.rpc.getblockcount() + 1
        self._save_ground_truth()
        if c["stage"] == "done":
            self.campaign = None

    # ------------------------------------------------------------------ #
    # main loop
    # ------------------------------------------------------------------ #
    def _take_flag(self, name: str) -> bool:
        """True (and the file is removed) if the control file ``name`` was written."""
        flag = self._path("control", name)
        if not os.path.exists(flag):
            return False
        try:
            os.remove(flag)
        except OSError:
            pass
        return True

    def stop_campaign(self) -> None:
        """Stop request: end the running campaign now and turn off automatic campaigns.

        The campaign's transactions so far are already on the chain, so its addresses keep
        their roles in the ground truth; it is marked ``stopped`` (with ``stopped_height``)
        instead of getting a ``finished_height``. Start attack still works on demand."""
        self._take_flag("attack")                 # a pending request is cancelled too
        self.auto_campaigns = False
        c = self.campaign
        if c is None:
            self._event("stop", "attacks stopped: no campaign running; automatic campaigns off")
            return
        was = c["stage"]
        c.pop("mules", None)
        c.pop("cons_utxos", None)
        c["stage"] = "stopped"
        c["stopped_height"] = self.rpc.getblockcount()
        self._save_ground_truth()
        self._event("stop", f"{c['id']} stopped during its {was} stage; automatic campaigns off",
                    illicit=True)
        self.campaign = None

    def _attack_requested(self) -> bool:
        if self._take_flag("attack"):
            return True
        if not self.auto_campaigns:
            return False
        if self.attack_at and self.round == self.attack_at:
            return True
        return bool(self.attack_every and self.round > self.attack_at
                    and (self.round - self.attack_at) % self.attack_every == 0)

    def step(self) -> None:
        self.round += 1
        self.background()
        if self._take_flag("stop"):
            self.stop_campaign()
        elif self.campaign is not None:
            self.advance_campaign()
        elif self._attack_requested():
            self.start_campaign()
        self.rpc.generatetoaddress(1, self.miner_addr)
        self._status()

    def _status(self) -> None:
        write_json(self._path("simulator.json"), {
            "round": self.round, "height": self.rpc.getblockcount(),
            "interval_s": self.interval_s,
            "campaign": None if self.campaign is None else
            {"id": self.campaign["id"], "stage": self.campaign["stage"], "hop": self.campaign["hop"]},
            "campaigns_started": self.campaign_count,
            "auto_campaigns": self.auto_campaigns,
            "events": self.events[::-1][:40], "updated": time.strftime("%Y-%m-%d %H:%M:%S")})

    def run(self, rounds: int = 0) -> None:
        self.setup()
        self.log(f"[sim] ready at height {self.rpc.getblockcount()}; "
                 f"block every {self.interval_s}s, first campaign at round {self.attack_at}")
        while True:
            t0 = time.time()
            try:
                self.step()
            except RPCError as exc:
                self._event("error", str(exc))
            if rounds and self.round >= rounds:
                return
            time.sleep(max(0.0, self.interval_s - (time.time() - t0)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="bfp regtest traffic + laundering simulator")
    ap.add_argument("--interval", type=float, default=float(os.environ.get("BFP_BLOCK_INTERVAL", 5)))
    ap.add_argument("--attack-at", type=int, default=int(os.environ.get("BFP_ATTACK_AT", 8)),
                    help="round of the first automatic campaign (0 = only on demand)")
    ap.add_argument("--attack-every", type=int, default=int(os.environ.get("BFP_ATTACK_EVERY", 40)),
                    help="repeat a campaign every N rounds (0 = never)")
    ap.add_argument("--rounds", type=int, default=0, help="stop after N rounds (0 = forever)")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("BFP_SEED", 42)),
                    help="traffic + campaign randomness; use a different seed for the "
                         "session that generates training data than for the demo")
    args = ap.parse_args(argv)
    Simulator(BitcoinRPC(), interval_s=args.interval, seed=args.seed,
              attack_at=args.attack_at, attack_every=args.attack_every).run(args.rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
