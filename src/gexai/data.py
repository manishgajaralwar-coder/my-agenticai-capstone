"""Data layer: a Source (live MCP or mock) + the verified argument shapes of each tool.

Argument styles were confirmed from the live server's tool schemas (2026-11-28):
  ARRAY   symbols: [..] (<=300), no expiry                      e.g. list_volatility_iv_metrics
  SINGLE  symbol and/or expiry (>=1 required), method optional   e.g. list_gamma_profile_states
  STRIKE  symbol AND expiry required                             e.g. list_gamma_strikes_abs_gex
  HISTORY snapshot_date (YYYY-MM-DD ET) + symbol/expiry          e.g. list_history_gamma_profile_states
There is NO `expiries` array on any tool: omit `expiry` to get every expiry for a symbol in one call
and pick rows by their `aliases` list ("0", "w1", "M1", "ALL"...).
"""
from __future__ import annotations

import threading
import time
from typing import Protocol

from .config import Settings
from .guardrails import tool_guard
from .mcp_client import McpError, TanukiMcpClient
from .mock import mock_call

ARRAY = {"list_volatility_iv_metrics", "list_volatility_backwardation_summary", "list_0dte_expected_move_boxes",
         "list_technical_price_change", "list_technical_realized_volatility", "list_fundamentals_conversion_factor",
         "list_chain_activity", "list_symbols", "list_fundamentals_profile", "list_earnings"}
SINGLE = {"list_gamma_profile_states", "list_key_levels_primary", "list_key_levels_secondary", "list_gamma_net_exposures",
          "list_volatility_term_structure", "list_volatility_call_put_skew", "list_range_tanuki_smart_range",
          "list_chain_max_pain_summary", "list_range_binary_expected_move", "list_range_std1_sigma",
          "list_range_delta_interpolated_ladder"}
STRIKE = {t for t in [
    "list_gamma_strikes_net_gex", "list_gamma_strikes_net_dex", "list_gamma_strikes_net_oi", "list_gamma_strikes_abs_oi",
    "list_gamma_strikes_abs_gex", "list_gamma_strikes_net_volume", "list_gamma_strikes_gex_by_volume",
    "list_gamma_strikes_net_vanna", "list_gamma_strikes_net_charm"]}
HISTORY = {"list_history_gamma_profile_states", "list_history_key_levels_primary", "list_history_key_levels_secondary",
           "list_history_gamma_net_exposures"}


def build_calls(tool: str, symbols: list[str], expiry: str | None = None, snapshot_date: str | None = None) -> list[dict]:
    """Expand a logical request into the exact argument dicts the server accepts."""
    if tool in ARRAY:
        return [{"symbols": symbols}]
    if tool in SINGLE:
        return [{"symbol": s, **({"expiry": expiry} if expiry else {})} for s in symbols]
    if tool in STRIKE:
        return [{"symbol": s, "expiry": expiry or "0"} for s in symbols]
    if tool in HISTORY:
        return [{"symbol": s, "snapshot_date": snapshot_date, **({"expiry": expiry} if expiry else {})} for s in symbols]
    return [{"symbols": symbols}]


def by_alias(rows: list[dict], alias: str) -> dict | None:
    return next((r for r in rows if alias in (r.get("aliases") or [])), None)


class Source(Protocol):
    mode: str
    calls_made: int

    def call(self, tool: str, args: dict) -> list[dict]: ...


class MockSource:
    mode = "mock"

    def __init__(self) -> None:
        self.calls_made = 0
        self._lock = threading.Lock()

    def call(self, tool: str, args: dict) -> list[dict]:
        ok = tool_guard(tool, args)
        if not ok.ok:
            raise McpError("; ".join(ok.reasons))
        with self._lock:
            self.calls_made += 1
        return mock_call(tool, args)["data"]["items"]


class LiveSource:
    mode = "live"

    def __init__(self, settings: Settings) -> None:
        self.client = TanukiMcpClient(settings)
        self.client.connect()
        self._lock = threading.Lock()  # one session, serialise JSON-RPC ids

    @property
    def calls_made(self) -> int:  # type: ignore[override]
        return self.client.calls_made

    def call(self, tool: str, args: dict) -> list[dict]:
        ok = tool_guard(tool, args)
        if not ok.ok:
            raise McpError("; ".join(ok.reasons))
        items: list[dict] = []
        cursor = None
        for _ in range(6):  # page cap
            a = {**args, **({"cursor": cursor} if cursor else {})}
            env = self._with_retry(tool, a)
            data = env.get("data") or {}
            items += data.get("items", []) if isinstance(data, dict) else []
            cursor = (env.get("meta") or {}).get("next_cursor")
            if not cursor:
                break
        return items

    def _with_retry(self, tool: str, args: dict) -> dict:
        for attempt in range(4):
            try:
                with self._lock:
                    return self.client.call(tool, args)
            except McpError as e:
                if "DATA_WARMING" in str(e) and attempt < 3:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
        raise McpError(f"{tool}: retries exhausted")


def make_source(settings: Settings) -> Source:
    if settings.live:
        try:
            return LiveSource(settings)
        except Exception as e:  # fall back loudly, never silently
            print(f"[gexai] live MCP unavailable ({e}); using SYNTHETIC mock data")
    return MockSource()
