"""Minimal MCP (streamable HTTP) client for the TanukiTrade server, plus a rate limiter.

Protocol: JSON-RPC 2.0 over POST. Flow: initialize -> notifications/initialized ->
tools/list | tools/call. Responses may be plain JSON or a single SSE event.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any

import requests

from .config import RATE_LIMIT_PER_MIN, Settings


class RateLimiter:
    """Sliding 60 s window, kept a little under the documented 120/min."""

    def __init__(self, per_minute: int = RATE_LIMIT_PER_MIN - 10):
        self.per_minute = per_minute
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._hits and now - self._hits[0] > 60:
                    self._hits.popleft()
                if len(self._hits) < self.per_minute:
                    self._hits.append(now)
                    return
                wait = 60 - (now - self._hits[0])
            time.sleep(max(wait, 0.05))


class McpError(RuntimeError):
    pass


class TanukiMcpClient:
    def __init__(self, settings: Settings, limiter: RateLimiter | None = None):
        if not settings.token:
            raise McpError("TANUKI_TOKEN is not set")
        self.s = settings
        self.limiter = limiter or RateLimiter()
        self._id = 0
        self._session: str | None = None
        self._http = requests.Session()
        self.calls_made = 0

    # -- transport -------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.s.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session:
            h["Mcp-Session-Id"] = self._session
        return h

    def _rpc(self, method: str, params: dict | None = None, notify: bool = False) -> Any:
        self.limiter.acquire()
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self._id += 1
            body["id"] = self._id
        r = self._http.post(self.s.mcp_url, headers=self._headers(), data=json.dumps(body), timeout=30)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", "5")))
            return self._rpc(method, params, notify)
        if r.status_code == 401:
            raise McpError("401: token rejected (check TANUKI_TOKEN, no 'Bearer' prefix, no whitespace)")
        r.raise_for_status()
        self._session = r.headers.get("Mcp-Session-Id", self._session)
        if notify or not r.text.strip():
            return None
        payload = self._parse(r)
        if "error" in payload:
            raise McpError(str(payload["error"]))
        return payload.get("result")

    @staticmethod
    def _parse(r: requests.Response) -> dict:
        if "text/event-stream" in r.headers.get("Content-Type", ""):
            for line in r.text.splitlines():
                if line.startswith("data:"):
                    return json.loads(line[5:].strip())
            raise McpError("empty SSE response")
        return r.json()

    # -- public API ------------------------------------------------------
    def connect(self) -> None:
        last: Exception | None = None
        for ver in ("2025-06-18", "2025-03-26", "2024-11-05"):  # newest the server accepts wins
            try:
                self._rpc("initialize", {"protocolVersion": ver, "capabilities": {},
                                         "clientInfo": {"name": "my-agenticai-capstone", "version": "0.1.0"}})
                self._rpc("notifications/initialized", notify=True)
                return
            except McpError as e:
                if "401" in str(e):
                    raise
                last = e
        raise McpError(f"initialize failed: {last}")

    def list_tools(self) -> list[dict]:
        return (self._rpc("tools/list", {}) or {}).get("tools", [])

    def call(self, tool: str, arguments: dict | None = None) -> dict:
        """Call a tool. Returns the decoded JSON envelope ({ok, data, meta}).

        Tool-level errors (isError: true, e.g. ENDPOINT_NOT_ENABLED) raise McpError.
        """
        self.calls_made += 1
        res = self._rpc("tools/call", {"name": tool, "arguments": arguments or {}}) or {}
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            raise McpError(f"{tool}: {text[:300]}")
        if "structuredContent" in res:
            return res["structuredContent"]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"ok": True, "data": {"items": []}, "meta": {"raw": text[:500]}}
