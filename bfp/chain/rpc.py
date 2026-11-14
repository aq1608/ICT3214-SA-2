"""Minimal Bitcoin Core JSON-RPC client (stdlib only).

Used by the live regtest demo (`bfp.chain.simulate` / `bfp.chain.monitor`).
No third-party dependency: `urllib` + `json`, with retry while the node boots.

The RPC URL comes from ``BFP_RPC_URL`` (default
``http://bfp:bfp-regtest-only@127.0.0.1:18443``). Those credentials are
regtest-only demo values; the compose file binds the port to localhost.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal
from typing import Any

__all__ = ["BitcoinRPC", "RPCError", "DEFAULT_RPC_URL", "btc", "sats"]

DEFAULT_RPC_URL = "http://bfp:bfp-regtest-only@127.0.0.1:18443"


class RPCError(RuntimeError):
    """A JSON-RPC error returned by bitcoind (``code`` is bitcoind's error code)."""

    def __init__(self, code: int, message: str, method: str = "") -> None:
        super().__init__(f"{method}: [{code}] {message}")
        self.code = code
        self.message = message


def sats(value: Any) -> int:
    """BTC amount (float / str / Decimal) -> integer satoshis."""
    return int((Decimal(str(value)) * 100_000_000).to_integral_value())


def btc(value_sats: int) -> Decimal:
    """Integer satoshis -> exact BTC Decimal (8 dp) for RPC arguments."""
    return (Decimal(int(value_sats)) / Decimal(100_000_000)).quantize(Decimal("0.00000001"))


class BitcoinRPC:
    """Tiny JSON-RPC client. ``wallet`` scopes calls to ``/wallet/<name>``."""

    def __init__(self, url: str | None = None, wallet: str | None = None,
                 timeout: float = 30.0) -> None:
        url = url or os.environ.get("BFP_RPC_URL", DEFAULT_RPC_URL)
        p = urllib.parse.urlsplit(url)
        self._auth = None
        if p.username:
            raw = f"{urllib.parse.unquote(p.username)}:{urllib.parse.unquote(p.password or '')}"
            self._auth = "Basic " + base64.b64encode(raw.encode()).decode()
        netloc = p.hostname + (f":{p.port}" if p.port else "")
        self.base = f"{p.scheme}://{netloc}"
        self.url = url
        self.wallet = wallet
        self.timeout = timeout
        self._id = 0

    def for_wallet(self, name: str) -> "BitcoinRPC":
        return BitcoinRPC(self.url, wallet=name, timeout=self.timeout)

    @property
    def endpoint(self) -> str:
        return f"{self.base}/wallet/{urllib.parse.quote(self.wallet)}" if self.wallet else self.base

    def call(self, method: str, *params: Any) -> Any:
        self._id += 1
        body = json.dumps({"jsonrpc": "1.0", "id": self._id, "method": method,
                           "params": list(params)}, default=_json_default).encode()
        req = urllib.request.Request(self.endpoint, data=body,
                                     headers={"Content-Type": "application/json"})
        if self._auth:
            req.add_header("Authorization", self._auth)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read(), parse_float=Decimal)
        except urllib.error.HTTPError as exc:
            # bitcoind returns HTTP 500 with a JSON error body for RPC errors
            try:
                payload = json.loads(exc.read(), parse_float=Decimal)
            except Exception:  # noqa: BLE001
                raise RPCError(exc.code, f"HTTP {exc.code}", method) from exc
        err = payload.get("error")
        if err:
            raise RPCError(int(err.get("code", -1)), str(err.get("message")), method)
        return payload.get("result")

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *params: self.call(name, *params)

    def wait_ready(self, timeout_s: float = 180.0, log=print) -> None:
        """Block until bitcoind answers RPC (it rejects calls while warming up)."""
        deadline = time.time() + timeout_s
        last = ""
        while True:
            try:
                self.call("getblockchaininfo")
                return
            except (RPCError, OSError, urllib.error.URLError) as exc:
                msg = str(exc)
                if msg != last:
                    log(f"[rpc] waiting for bitcoind at {self.base} ({msg})")
                    last = msg
                if time.time() > deadline:
                    raise TimeoutError(f"bitcoind not reachable at {self.base}") from exc
                time.sleep(2)


def _json_default(o: Any):
    if isinstance(o, Decimal):
        # bitcoind parses amounts from strings exactly; avoids float rounding
        return format(o, "f")
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")
