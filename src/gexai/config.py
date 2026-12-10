"""Runtime configuration. The token is read from the environment only, never from args or logs."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

MCP_URL = "https://mcp.tanukitrade.com/mcp/v1"

# Priority instruments requested for first load. User-facing spellings are normalised
# (TradingView style "/NQ1!" -> API style "/NQ1").
DEFAULT_SYMBOLS = ["SPX", "/NQ1", "/ES1", "NDX", "TQQQ"]

# Expiry aliases documented by the API: 0, 1, w1-w4, M1-M3, ALL.
DEFAULT_EXPIRIES = ["0", "w1", "M1", "ALL"]
VALID_EXPIRIES = {"0", "1", "w1", "w2", "w3", "w4", "M1", "M2", "M3", "ALL"}

RATE_LIMIT_PER_MIN = 120  # shared by REST and MCP, per user


@dataclass
class Settings:
    token: str | None = field(default_factory=lambda: os.environ.get("TANUKI_TOKEN"))
    mcp_url: str = field(default_factory=lambda: os.environ.get("TANUKI_MCP_URL", MCP_URL))
    anthropic_key: str | None = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY"))
    model: str = field(default_factory=lambda: os.environ.get("GEXAI_MODEL", "claude-sonnet-5-5"))
    # Force mock data even when a token exists (useful for evals / demos).
    force_mock: bool = field(default_factory=lambda: os.environ.get("GEXAI_MOCK", "") == "1")
    # Calls above this in a single plan require human approval.
    hitl_call_budget: int = field(default_factory=lambda: int(os.environ.get("GEXAI_HITL_CALLS", "12")))

    @property
    def live(self) -> bool:
        return bool(self.token) and not self.force_mock
