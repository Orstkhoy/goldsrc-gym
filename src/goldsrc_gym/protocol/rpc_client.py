"""
Rank 1 — Localhost-only (127.0.0.1) newline-delimited JSON-RPC 2.0 control plane client.
"""

from __future__ import annotations

import json
import re
import socket
from typing import Any

SAFE_MAP_RE = re.compile(r"^[A-Za-z0-9_-]{1,31}$")
SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_METHODS = {
    "ping",
    "load_map",
    "save_slot",
    "restore_slot",
    "set_strict_scripts",
    "export_repro",
    "shutdown",
}


def build_rpc_request_line(req_id: int, method: str, params: dict[str, Any] | None = None) -> bytes:
    if method not in ALLOWED_METHODS:
        raise ValueError(f"Unsupported control RPC method: {method}")
    if req_id < 1:
        raise ValueError("req_id must be >= 1")
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": int(req_id),
        "method": method,
    }
    if params:
        if "map_stem" in params and not SAFE_MAP_RE.match(str(params["map_stem"])):
            raise ValueError(f"Unsafe map_stem identifier: {params['map_stem']!r}")
        if "slot_id" in params and not SAFE_IDENT_RE.match(str(params["slot_id"])):
            raise ValueError(f"Unsafe slot_id identifier: {params['slot_id']!r}")
        payload["params"] = params
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


class QaRpcClient:
    """Thin localhost-only JSON-lines control client for `goldsrc_reborn --qa-rpc`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 27100, timeout_s: float = 5.0) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(f"QaRpcClient refuses non-loopback host {host!r} per SECURITY.md")
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._next_id = 1
        self._sock: socket.socket | None = None
        self._rfile: Any = None

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self._rfile = sock.makefile("rb")

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._sock is None or self._rfile is None:
            self.connect()
        assert self._sock is not None and self._rfile is not None
        req_id = self._next_id
        self._next_id += 1
        wire = build_rpc_request_line(req_id, method, params)
        self._sock.sendall(wire)
        raw_line = self._rfile.readline()
        if not raw_line:
            raise ConnectionError("Engine closed JSON-RPC control socket")
        resp = json.loads(raw_line.decode("utf-8"))
        if "error" in resp:
            raise RuntimeError(f"Engine RPC error on {method}: {resp['error']}")
        return dict(resp.get("result", {}))

    def close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except OSError:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
