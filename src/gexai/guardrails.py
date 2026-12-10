"""Input, tool-call and output guardrails.

Layers
  1. input_guard   - normalises/validates symbols and expiries, blocks secrets and injection-y text
  2. tool_guard    - allow-list of read-only tools, flat-arg shape, <=300 symbols, 4 KiB body
  3. output_guard  - no trade directives, numeric grounding against tool data, mandatory disclaimer
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .config import VALID_EXPIRIES

DISCLAIMER = (
    "Derived analytics for research and education only; not investment advice or a trade signal. "
    "All timestamps America/New_York."
)

# All 49 documented tools are read-only; the allow-list stops anything else being invoked.
ALLOWED_TOOLS = {
    "list_symbols", "list_expiries", "get_glossary",
    "list_fundamentals_profile", "list_fundamentals_benchmark_correlation", "list_earnings",
    "list_fundamentals_conversion_factor",
    "list_volatility_iv_metrics", "list_volatility_term_structure",
    "list_volatility_backwardation_summary", "list_volatility_call_put_skew",
    "list_0dte_expected_move_boxes", "list_range_binary_expected_move", "list_range_std1_sigma",
    "list_range_delta_interpolated_ladder", "list_range_tanuki_smart_range",
    "list_gamma_profile_states", "list_key_levels_primary", "list_key_levels_secondary",
    "list_gamma_net_exposures", "list_gamma_strikes_net_gex", "list_gamma_strikes_net_dex",
    "list_gamma_strikes_net_oi", "list_gamma_strikes_abs_oi", "list_gamma_strikes_abs_gex",
    "list_gamma_strikes_net_volume", "list_gamma_strikes_gex_by_volume",
    "list_gamma_strikes_net_vanna", "list_gamma_strikes_net_charm",
    "list_chain_activity", "list_chain_expiry_distribution", "list_chain_max_pain_summary",
    "list_technical_price_change", "list_technical_realized_volatility", "list_technical_ohlcv",
    "list_history_volatility_iv_rank", "list_history_volatility_ivx",
    "list_history_volatility_call_put_skew", "list_history_0dte_expected_move_boxes",
    "list_history_gamma_profile_states", "list_history_key_levels_primary",
    "list_history_key_levels_secondary", "list_history_gamma_net_exposures",
    "list_history_technical_price_change", "list_history_technical_realized_volatility",
    "list_history_conversion_factor",
    "get_account_usage", "get_account_clients", "get_account_status",
}

TOKEN_RE = re.compile(r"\b[a-z0-9]{8}\.[A-Za-z0-9]{16,128}\b")
INJECTION_RE = re.compile(r"ignore (all|previous|prior) instructions|system prompt|reveal.*(token|key)", re.I)
DIRECTIVE_RE = re.compile(
    r"\b(you should (buy|sell|short)|buy now|sell now|go long|go short|guaranteed|can't lose|"
    r"must (buy|sell)|place (a|an) (buy|sell) order)\b", re.I)
NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*%?")


@dataclass
class GuardResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    cleaned: object = None


def normalise_symbol(sym: str) -> str:
    """TradingView-style '/NQ1!' or 'es1' -> API-style '/NQ1' or 'ES1'. Futures keep the slash."""
    s = sym.strip().upper().replace("!", "")
    if s in {"NQ1", "ES1", "RTY1", "YM1"}:
        s = "/" + s
    return s


def input_guard(text: str, symbols: list[str] | None = None, expiries: list[str] | None = None) -> GuardResult:
    reasons: list[str] = []
    if TOKEN_RE.search(text or ""):
        reasons.append("Looks like an API token was pasted into the prompt; refusing and not forwarding it.")
    if INJECTION_RE.search(text or ""):
        reasons.append("Prompt-injection pattern detected.")
    syms = [normalise_symbol(s) for s in (symbols or [])]
    for s in syms:
        if not re.fullmatch(r"/?[A-Z0-9.\-]{1,12}", s):
            reasons.append(f"Invalid symbol: {s!r}")
    if len(syms) > 300:
        reasons.append("Max 300 symbols per call.")
    exps = list(expiries or [])
    for e in exps:
        if e not in VALID_EXPIRIES:
            reasons.append(f"Invalid expiry alias {e!r}; use 0, 1, w1-w4, M1-M3, ALL.")
    return GuardResult(not reasons, reasons, {"symbols": syms, "expiries": exps})


def tool_guard(tool: str, args: dict) -> GuardResult:
    reasons: list[str] = []
    if tool not in ALLOWED_TOOLS:
        reasons.append(f"Tool {tool!r} is not on the read-only allow-list.")
    for k, v in args.items():
        if isinstance(v, dict):
            reasons.append(f"Nested object in arg {k!r}; API bodies must be flat.")
        if k.lower() in {"token", "authorization", "format", "pretty"}:
            reasons.append(f"Forbidden argument {k!r}.")
        if isinstance(v, str) and TOKEN_RE.search(v):
            reasons.append(f"Token-like string in arg {k!r}.")
    if len(json.dumps(args)) > 4096:
        reasons.append("Body exceeds 4 KiB.")
    return GuardResult(not reasons, reasons)


def _numbers(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text):
        t = m.replace(",", "").rstrip("%")
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


def output_guard(narrative: str, facts: set[float], tol: float = 0.011) -> GuardResult:
    """Every number in the narrative must exist in the tool-derived fact set (within tol).

    Small integers (<=10, counts / list indices) and years are exempt.
    """
    reasons: list[str] = []
    if DIRECTIVE_RE.search(narrative):
        reasons.append("Narrative contains a trade directive; analytics must stay descriptive.")
    ungrounded = []
    for n in _numbers(narrative):
        if abs(n) <= 10 or 1990 <= n <= 2100:
            continue
        if not any(abs(n - f) <= max(tol, abs(f) * 0.0005) for f in facts):
            ungrounded.append(n)
    if ungrounded:
        reasons.append(f"Ungrounded numbers: {ungrounded[:6]}")
    cleaned = narrative if DISCLAIMER in narrative else narrative.rstrip() + "\n\n" + DISCLAIMER
    return GuardResult(not reasons, reasons, cleaned)
