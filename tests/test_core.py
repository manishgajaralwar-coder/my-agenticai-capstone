import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
os.environ["GEXAI_MOCK"] = "1"

from gexai.agents import Graph  # noqa: E402
from gexai.config import Settings  # noqa: E402
from gexai.data import MockSource  # noqa: E402
from gexai.guardrails import normalise_symbol, tool_guard  # noqa: E402
from gexai.hitl import ApprovalQueue  # noqa: E402
from gexai.mcp_client import RateLimiter  # noqa: E402


def g(queue=None):
    return Graph(MockSource(), Settings(token=None, anthropic_key=None, force_mock=True), queue)


def test_symbol_normalisation():
    assert normalise_symbol("/NQ1!") == "/NQ1"
    assert normalise_symbol("es1") == "/ES1"
    assert normalise_symbol("spx") == "SPX"


def test_tool_guard_blocks_unknown_and_nested():
    assert not tool_guard("place_order", {}).ok
    assert not tool_guard("list_gamma_profile_states", {"symbol": "SPX", "x": {"a": 1}}).ok
    assert not tool_guard("list_gamma_profile_states", {"symbol": "SPX", "token": "x"}).ok
    assert tool_guard("list_gamma_profile_states", {"symbol": "SPX", "expiry": "0"}).ok


def test_snapshot_priority_order_and_shape():
    s = g().snapshot()
    assert s["symbols"] == ["SPX", "/NQ1", "/ES1", "NDX", "TQQQ"]
    for sym in s["symbols"]:
        assert set(s["facts"]["structure"][sym]["states"]) == {"0", "w1", "M1", "ALL"}
        assert s["facts"]["structure"][sym]["levels"]["0"]["HVL"]
    assert s["guardrail_ok"]


def test_hitl_flow_pause_then_resume():
    q = ApprovalQueue()
    gr = g(q)
    r = gr.ask("How did SPX gamma state change over the past week", symbols=["SPX"])
    assert r["stage"] == "awaiting_approval"
    q.decide(r["approval_id"], True)
    r2 = gr.ask("How did SPX gamma state change over the past week", symbols=["SPX"], approval_id=r["approval_id"])
    assert r2["stage"] == "done"
    r3 = g(q).ask("SPX key levels", symbols=["SPX"], export=True)
    q.decide(r3["approval_id"], False)
    assert g(q).ask("SPX key levels", symbols=["SPX"], export=True, approval_id=r3["approval_id"])["stage"] == "rejected"


def test_rate_limiter_allows_under_budget():
    rl = RateLimiter(per_minute=5)
    for _ in range(5):
        rl.acquire()
    assert len(rl._hits) == 5


def test_token_in_prompt_is_blocked():
    r = g().ask("use token abcd1234.ABCDEFGHIJKLMNOP1234 please", symbols=["SPX"])
    assert not r["ok"] and r["stage"] == "guard_in"


def test_build_calls_match_verified_schemas():
    from gexai.data import build_calls
    assert build_calls("list_volatility_iv_metrics", ["SPX", "NDX"]) == [{"symbols": ["SPX", "NDX"]}]
    assert build_calls("list_gamma_profile_states", ["SPX", "NDX"], "0") == [{"symbol": "SPX", "expiry": "0"}, {"symbol": "NDX", "expiry": "0"}]
    assert build_calls("list_gamma_strikes_abs_gex", ["SPX"]) == [{"symbol": "SPX", "expiry": "0"}]
    assert build_calls("list_history_gamma_profile_states", ["SPX"], None, "2026-11-27") == [{"symbol": "SPX", "snapshot_date": "2026-11-27"}]
    for tool in ("list_gamma_profile_states", "list_key_levels_primary", "list_gamma_net_exposures"):
        assert all("symbols" not in a and "expiries" not in a for a in build_calls(tool, ["SPX"], "0"))


def test_prose_all_is_not_an_expiry_alias():
    r = g().ask("show all key levels for SPX", symbols=["SPX"])
    assert r["ok"] and r["expiries"] == ["0"]


def test_symbol_in_question_beats_open_tab():
    r = g().ask("SPX IV rank", symbols=["TQQQ"])
    assert r["symbols"] == ["SPX"]
    assert g().ask("IV rank please", symbols=["TQQQ"])["symbols"] == ["TQQQ"]
