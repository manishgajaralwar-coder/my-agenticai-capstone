"""Synthetic stand-in for the Tanuki MCP server so the repo runs, tests and evals offline.

!! Every value is SYNTHETIC, but the ROW SHAPES mirror the real server (verified against live
responses from tools/list + calls on 2026-11-28), so adapters in agents.py are exercised for real.
"""
from __future__ import annotations

import hashlib
import random

BASE = {"SPX": 7300.0, "/ES1": 7312.0, "NDX": 26700.0, "/NQ1": 26750.0, "TQQQ": 48.8}
STEP = {"SPX": 5, "/ES1": 5, "NDX": 25, "/NQ1": 25, "TQQQ": 1}
CONVERSION = {"/ES1": 1.0014, "/NQ1": 41.1625}
TYPE = {"SPX": "INDEX", "NDX": "INDEX", "/ES1": "FUTURES", "/NQ1": "FUTURES", "TQQQ": "ETF"}
ALIAS_ROWS = [("2026-11-30", 2, ["0"]), ("2026-12-01", 3, ["1"]), ("2026-12-04", 6, ["w1"]),
              ("2026-12-11", 13, ["w2"]), ("2026-12-18", 20, ["w3", "M1"]), ("2027-01-15", 48, ["M2"]),
              ("2027-02-19", 83, ["M3"]), ("2031-12-19", 1847, ["ALL"])]
STATES = [("POS_TRANSITION", "positive", "Price is above HVL but below cTrans: positive gamma transition zone."),
          ("POS", "positive", "Positive gamma: dealers dampen moves."),
          ("NEG", "negative", "Negative gamma: dealers amplify moves."),
          ("NEG_TRANSITION", "negative", "Price is below HVL but above pTrans: negative gamma transition zone.")]
TS = "2026-11-28T10:26:06.000-05:00"


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16))


def _spot(s):
    return BASE.get(s, 100.0)


def _base(s, date, dte, aliases, monthly=False):
    return {"symbol": s, "expiration_date": date, "dte": dte, "aliases": aliases, "is_monthly": monthly,
            "snapshot_type": "latest", "snapshot_at": TS, "spot_price": _spot(s), "sessions": []}


def _ok(items, **extra):
    return {"ok": True, "data": {"items": items, **extra}, "meta": {"synthetic": True, "next_cursor": None}}


def _levels(s, r, labels):
    sp, st = _spot(s), STEP[s]
    off = {"P1": -2.2, "pT": -0.1, "HVL": 0.0, "cT": 0.6, "C1": 0.8, "P2": -0.6, "C2": -0.2, "C3": 0.2, "Ab1": 0.05, "D+": -1.4}
    return {l: {"strike": round(sp * (1 + off.get(l, 0.3) * 0.01 + r.uniform(-.0008, .0008)) / st) * st,
                "weight": None if l in ("pT", "HVL", "cT") else round(r.uniform(-100, 100), 2)} for l in labels}


def _selected(args):
    syms = args.get("symbols") or ([args["symbol"]] if args.get("symbol") else list(BASE))
    return [s for s in syms if s in BASE]


def mock_call(tool: str, args: dict) -> dict:
    syms = _selected(args)
    exp = args.get("expiry")

    def rows_for(s):
        return [(d, dte, al, m) for d, dte, al, m in
                [(a, b, c, ("M1" in c or "M2" in c or "M3" in c)) for a, b, c in ALIAS_ROWS]
                if not exp or exp in al]

    if tool == "list_gamma_profile_states":
        out = []
        for s in syms:
            for d, dte, al, m in rows_for(s):
                r = _rng(tool, s, d)
                st = r.choice(STATES)
                sp, step = _spot(s), STEP[s]
                conf = [{"strike": round(sp * (1 + k * .004) / step) * step, "count": r.randint(1, 4),
                         "levels": r.sample(["P1", "pT", "HVL", "cT", "C1", "C2", "Ab1", "D+"], 3)} for k in range(-3, 4)]
                out.append({**_base(s, d, dte, al, m), "profile": {"state": st[0], "polarity": st[1], "state_description": st[2],
                            "is_broken": r.random() < .12, "oi_share_pct": round(r.uniform(.5, 100 if al == ["ALL"] else 25), 2),
                            "confluence": conf}})
        return _ok(out)

    if tool in ("list_key_levels_primary", "list_key_levels_secondary"):
        labels = ["P1", "pT", "HVL", "cT", "C1"] if tool.endswith("primary") else ["P2", "C2", "C3", "Ab1", "D+"]
        return _ok([{**_base(s, d, dte, al, m), "levels": _levels(s, _rng(tool, s, d), labels)}
                    for s in syms for d, dte, al, m in rows_for(s)])

    if tool == "list_gamma_net_exposures":
        out = []
        for s in syms:
            for d, dte, al, m in rows_for(s):
                r = _rng(tool, s, d); g = round(r.uniform(-4e6, 6e6))
                out.append({**_base(s, d, dte, al, m), "exposure": {
                    "net_gex": g, "net_gex_prev_close": g - 1e5, "net_gex_change": round(r.uniform(-9e5, 9e5)),
                    "net_dex": round(r.uniform(-4e10, 2e10)), "net_dex_prev_close": 0, "net_dex_change": 0,
                    "oi_share_pct": round(r.uniform(.5, 20), 2), "oi_share_pct_prev_close": 1.0, "oi_share_pct_change": round(r.uniform(-1, 1), 2)}})
        return _ok(out)

    if tool in ("list_gamma_strikes_abs_gex", "list_gamma_strikes_net_gex"):
        s = syms[0]; r = _rng(tool, s, exp); sp, st = _spot(s), STEP[s]
        base = round(sp / st) * st
        items = [{"strike": base + k * st, "value": round(abs(r.gauss(0, 1)) * 5e6 * (1 + 4 / (1 + abs(k)))), "levels": []}
                 for k in range(-25, 26)]
        return _ok(items, symbol=s, expiration_date="2026-11-30", aliases=[exp], spot_price=sp, unmatched_levels={})

    if tool == "list_volatility_iv_metrics":
        return _ok([{"symbol": s, "type": TYPE[s], "is_synthetic": s.startswith("/"), "mapped_from": None, "snapshot_type": "latest",
                     "snapshot_at": TS, "liquidity_rating": _rng(tool, s).randint(3, 5), "iv_rank": round(_rng(tool, s).uniform(5, 95), 2),
                     "iv_percentile": round(_rng(tool, s, 1).uniform(5, 99), 2), "ivx_avg": round(_rng(tool, s, 2).uniform(15, 35), 2),
                     "ivx_5d_change_pct": round(_rng(tool, s, 3).uniform(-12, 8), 2)} for s in syms])

    if tool == "list_volatility_term_structure":
        out = []
        for s in syms:
            r = _rng(tool, s); b = r.uniform(15, 30); sl = r.uniform(-.5, 1.2)
            for i, (d, dte, al) in enumerate(ALIAS_ROWS):
                out.append({**_base(s, d, dte, al, "M1" in al), "ivx": round(b + sl * min(i, 6), 4),
                            "backwardation": {"weekly": None, "monthly": None}})
        return _ok(out)

    if tool == "list_volatility_call_put_skew":
        return _ok([{**_base(s, "2026-12-18", 20, ["w3", "M1"], True), "call_put_skew": round(_rng(tool, s).uniform(-150, -60), 2),
                     "is_optimal": False} for s in syms])

    if tool == "list_volatility_backwardation_summary":
        return _ok([{"symbol": s, "type": TYPE[s], "weekly": {"front_ivx": 24.37, "back_ivx": 22.56, "change_pct": round(_rng(tool, s).uniform(-12, 1), 2)},
                     "monthly": None} for s in syms])

    if tool == "list_0dte_expected_move_boxes":
        out = []
        for s in syms:
            sp = _spot(s); r = _rng(tool, s); w = sp * r.uniform(.004, .011)
            snap = lambda k: {"snapshot_at": TS, "spot_price": sp, "em_upper": round(sp + w * k, 2), "em_lower": round(sp - w * k, 2),
                              "sigma_upper": round(sp + w * k * 1.05, 2), "sigma_lower": round(sp - w * k * 1.05, 2)}
            out.append({"symbol": s, "snapshot_type": "latest", "latest": {"target_date": "2026-11-27", "snapshots": {"eod": snap(1), "pre": snap(1.1), "open": snap(.95)},
                        "widest": snap(1.1)}, "previous": None})
        return _ok(out)

    if tool == "list_range_tanuki_smart_range":
        out = []
        for s in syms:
            sp = _spot(s); r = _rng(tool, s); p, c = sp * r.uniform(.006, .016), sp * r.uniform(.006, .016)
            out.append({**_base(s, "2026-11-30", 2, ["0"]), "put": {"distance_pts": round(p, 4), "distance_pct": round(p / sp * 100, 4)},
                        "call": {"distance_pts": round(c, 4), "distance_pct": round(c / sp * 100, 4)}, "skew": "put" if p > c else "call",
                        "components": {"bem_pts": round(p * .8, 2), "std1_pts": round(p * 1.1, 2), "delta16_put_pts": round(p * 1.2, 2), "delta16_call_pts": round(c * 1.2, 2)}})
        return _ok(out)

    if tool == "list_chain_max_pain_summary":
        out = []
        for s in syms:
            sp, st = _spot(s), STEP[s]; mp = round(sp * (1 + _rng(tool, s).uniform(-.01, .01)) / st) * st
            out.append({**_base(s, "2026-11-30", 2, ["0"]), "max_pain_strike": mp, "distance_pts": round(mp - sp, 2), "distance_pct": round((mp - sp) / sp * 100, 4)})
        return _ok(out)

    if tool == "list_technical_price_change":
        return _ok([{"symbol": s, "type": TYPE[s], "is_synthetic": s.startswith("/"), "mapped_from": None, "session_complete": False,
                     "spot_price": _spot(s), "change_pts": round(_spot(s) * .009, 2), "change_pct": round(_rng(tool, s).uniform(-2, 3), 2), "snapshot_at": TS} for s in syms])

    if tool == "list_technical_realized_volatility":
        return _ok([{"symbol": s, "type": TYPE[s], "snapshot_date": "2026-11-27", "session_complete": True, "hv_10d": round(_rng(tool, s).uniform(10, 40), 2),
                     "hv_20d": round(_rng(tool, s, 1).uniform(10, 40), 2), "hv_30d": round(_rng(tool, s, 2).uniform(10, 40), 2),
                     "iv_hv_spread_30_vol_pts": round(_rng(tool, s, 3).uniform(-10, 5), 2)} for s in syms])

    if tool == "list_fundamentals_conversion_factor":
        return _ok([{"symbol": s, "mapped_from": None, "conversion_factor": CONVERSION.get(s, 1), "as_of_date": "2026-11-28", "fixed": False} for s in syms])

    if tool == "list_history_gamma_profile_states":
        out = []
        for s in syms:
            for sess in ("pre", "open", "close"):
                r = _rng(tool, s, args.get("snapshot_date"), sess); st = r.choice(STATES)
                out.append({**_base(s, "2026-11-30", 2, ["0"]), "snapshot_type": sess, "profile": {"state": st[0], "polarity": st[1], "state_description": st[2],
                            "is_broken": False, "oi_share_pct": 3.0, "confluence": []}})
        return _ok(out)

    if tool == "list_expiries":
        return _ok([{"symbol": s, "expiration_date": d, "aliases": al} for s in syms for d, _, al in ALIAS_ROWS])

    return _ok([])
