"""Schema-shape regression test.

The ROW SHAPES below mirror the TanukiTrade MCP responses verified on 2026-11-28 (nesting, field names,
alias lists). All NUMBERS are illustrative, not vendor data, so this file is safe in a public repo.
If the adapters stop understanding the real shapes, this fails.
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
os.environ["GEXAI_MOCK"] = "1"

from gexai.agents import Agents  # noqa: E402
from gexai.config import Settings  # noqa: E402
from gexai.hitl import ApprovalQueue  # noqa: E402

SPOT = 6012.4
B = {"symbol": "SPX", "dte": 2, "is_monthly": False, "snapshot_type": "latest",
     "snapshot_at": "2026-01-05T10:00:00.000-05:00", "spot_price": SPOT, "sessions": []}
F = {
    "list_gamma_profile_states": [
        {**B, "expiration_date": "2026-01-07", "aliases": ["0"], "profile": {
            "state": "POS_TRANSITION", "polarity": "positive", "is_broken": False, "oi_share_pct": 3.1,
            "state_description": "Price is above HVL but below cTrans: positive gamma transition zone.",
            "confluence": [{"strike": 6005, "count": 3, "levels": ["P1", "pT", "HVL"]},
                           {"strike": 6100, "count": 3, "levels": ["Ab2", "nCV", "CV"]},
                           {"strike": 6015, "count": 1, "levels": ["Ab1"]}]}},
        {**B, "expiration_date": "2031-12-19", "aliases": ["ALL"], "profile": {
            "state": "POS", "polarity": "positive", "is_broken": False, "oi_share_pct": 100,
            "state_description": "", "confluence": []}},
    ],
    "list_key_levels_primary": [{**B, "expiration_date": "2026-01-07", "aliases": ["0"], "levels": {
        "P1": {"strike": 6005, "weight": -50.0}, "pT": {"strike": 6005, "weight": None},
        "HVL": {"strike": 6005, "weight": None}, "cT": {"strike": 6040, "weight": None},
        "C1": {"strike": 6045, "weight": 100}}}],
    "list_gamma_net_exposures": [{**B, "expiration_date": "2026-01-07", "aliases": ["0"], "exposure": {
        "net_gex": -1500000, "net_gex_prev_close": -1500000, "net_gex_change": 0, "net_dex": -20000000000,
        "net_dex_change": 0, "oi_share_pct": 3.1, "oi_share_pct_change": 0.1}}],
    "list_gamma_strikes_abs_gex": [{"strike": 6015, "value": 30000000.0, "levels": ["Ab1"]},
                                   {"strike": 6005, "value": 7000000.0, "levels": ["P1", "pT", "HVL"]},
                                   {"strike": 6100, "value": 20000000.0, "levels": ["Ab2", "nCV", "CV"]}],
    "list_volatility_iv_metrics": [{"symbol": "SPX", "type": "INDEX", "liquidity_rating": 5, "iv_rank": 50.0,
                                    "iv_percentile": 90.0, "ivx_avg": 20.0, "ivx_5d_change_pct": -5.0}],
    "list_volatility_backwardation_summary": [{"symbol": "SPX", "weekly": {"change_pct": -6.5},
                                               "monthly": {"change_pct": -4.0}}],
    "list_volatility_term_structure": [{"aliases": ["0"], "ivx": 15.0}, {"aliases": ["w1"], "ivx": 19.0},
                                       {"aliases": ["w2"], "ivx": 20.0}, {"aliases": ["w3", "M1"], "ivx": 20.5},
                                       {"aliases": ["M2"], "ivx": 20.2}, {"aliases": ["M3"], "ivx": 20.4},
                                       {"aliases": ["ALL"], "ivx": 19.5}],
    "list_volatility_call_put_skew": [{"aliases": ["w3", "M1"], "call_put_skew": -110.0, "is_optimal": False}],
    "list_0dte_expected_move_boxes": [{"symbol": "SPX", "latest": {"target_date": "2026-01-05", "snapshots": {
        "eod": {"spot_price": 5990.0, "em_upper": 6060.0, "em_lower": 5920.0},
        "pre": {"spot_price": 6000.0, "em_upper": 6075.0, "em_lower": 5925.0},
        "open": {"spot_price": 6005.0, "em_upper": 6070.0, "em_lower": 5940.0}}}}],
    "list_range_tanuki_smart_range": [{"spot_price": SPOT, "put": {"distance_pts": 80.0},
                                       "call": {"distance_pts": 70.0}, "skew": "put"}],
    "list_chain_max_pain_summary": [{"max_pain_strike": 6100, "distance_pts": 87.6, "distance_pct": 1.457}],
    "list_technical_price_change": [{"symbol": "SPX", "spot_price": SPOT, "change_pts": 40.0, "change_pct": 0.67}],
    "list_technical_realized_volatility": [{"symbol": "SPX", "hv_10d": 18.0, "hv_20d": 17.0, "hv_30d": 16.0,
                                            "iv_hv_spread_30_vol_pts": 3.0}],
    "list_fundamentals_conversion_factor": [{"symbol": "SPX", "conversion_factor": 1}],
}


class Replay:
    mode, calls_made = "replay", 0

    def call(self, tool, args):
        return F[tool]


def agents():
    return Agents(Replay(), Settings(token=None, anthropic_key=None, force_mock=True), ApprovalQueue())


def test_structure_on_real_shapes():
    st = agents().structure(["SPX"], ["0", "ALL"])["SPX"]
    assert st["states"]["0"]["state"] == "POS_TRANSITION" and st["states"]["0"]["polarity"] == "positive"
    assert st["levels"]["0"]["HVL"] == 6005 and st["hvl_side"] == "above"
    assert st["nearest"]["above"]["label"] == "cT" and st["nearest"]["above"]["dist_pts"] == 27.6
    assert {c["strike"] for c in st["confluence"]} == {6005, 6100}
    assert st["exposure"]["0"]["net_gex"] == -1500000
    assert st["top_abs_gex_0dte"][0]["strike"] == 6015


def test_vol_and_range_on_real_shapes():
    a = agents()
    v = a.vol(["SPX"])["SPX"]
    assert v["iv_rank"] == 50.0 and v["iv_bucket"] == "mid" and v["term_shape"] == "contango"
    assert v["call_put_skew_m1"] == -110.0 and v["largest_weekly_fall_pct"] == -6.5
    r = a.rng(["SPX"])["SPX"]
    assert r["box_snapshot"] == "open" and r["box_low"] == 5940.0 and r["box_target_date"] == "2026-01-05"
    assert r["smart_low"] == round(SPOT - 80.0, 2) and r["max_pain"] == 6100
    assert r["hv_20d"] == 17.0
