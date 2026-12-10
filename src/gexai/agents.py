"""Multi-agent graph for GEX AI Analytics (adapters verified against the live Tanuki MCP schemas).

    guard_in -> router -> [approve (HITL)] -> {structure, vol, range/tech} agents (fan-out)
             -> cross-asset analyst -> narrator (LLM or deterministic) -> critic (output guard) -> result

Agents are plain functions over shared state so they map 1:1 onto LangGraph nodes later.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from .config import DEFAULT_EXPIRIES, DEFAULT_SYMBOLS, Settings
from .data import Source, build_calls, by_alias
from .guardrails import DISCLAIMER, input_guard, output_guard
from .hitl import ApprovalQueue, needs_approval

CURVE_ALIASES = ["0", "w1", "w2", "M1", "M2", "M3"]

CONCEPT_ROUTES: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"iv ?rank|implied vol|ivx", re.I), ["list_volatility_iv_metrics"]),
    (re.compile(r"skew", re.I), ["list_volatility_call_put_skew"]),
    (re.compile(r"backwardation", re.I), ["list_volatility_backwardation_summary"]),
    (re.compile(r"term structure", re.I), ["list_volatility_term_structure"]),
    (re.compile(r"implied move|expected move|0dte box|box", re.I), ["list_0dte_expected_move_boxes"]),
    (re.compile(r"key level|confluence|hvl|wall", re.I),
     ["list_key_levels_primary", "list_key_levels_secondary", "list_gamma_profile_states"]),
    (re.compile(r"gamma state|profile|regime|positive gamma|negative gamma", re.I), ["list_gamma_profile_states"]),
    (re.compile(r"net gex|net exposure|oi change", re.I), ["list_gamma_net_exposures"]),
    (re.compile(r"abs(olute)? gex|largest|biggest", re.I), ["list_gamma_strikes_abs_gex"]),
    (re.compile(r"max pain", re.I), ["list_chain_max_pain_summary"]),
    (re.compile(r"realized vol|\brv\b|\bhv\b", re.I), ["list_technical_realized_volatility"]),
    (re.compile(r"earnings", re.I), ["list_earnings"]),
    (re.compile(r"week|history|past|last \d+ (day|session)", re.I), ["list_history_gamma_profile_states"]),
]


def _num(x: Any) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _collect_numbers(obj: Any, acc: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        for x in (v, round(v, 2), round(v, 1), round(v), abs(v), round(abs(v), 2)):
            acc.add(x)
        if abs(v) >= 1e6:
            acc.update({round(v / 1e9, 2), round(v / 1e6, 1), round(v / 1e6), round(v / 1e3)})
    elif isinstance(obj, dict):
        for x in obj.values():
            _collect_numbers(x, acc)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_numbers(x, acc)


def last_trading_day(today: dt.date | None = None) -> str:
    d = (today or dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()) - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d.isoformat()


class Agents:
    def __init__(self, source: Source, settings: Settings, queue: ApprovalQueue):
        self.src, self.s, self.queue = source, settings, queue

    # --- structure agent: gamma state, levels, confluence, strike ladder
    def structure(self, syms: list[str], exps: list[str]) -> dict:
        out: dict[str, dict] = {}
        for s in syms:
            prof = self.src.call("list_gamma_profile_states", {"symbol": s})
            prim = self.src.call("list_key_levels_primary", {"symbol": s})
            net = self.src.call("list_gamma_net_exposures", {"symbol": s})
            strikes = self.src.call("list_gamma_strikes_abs_gex", {"symbol": s, "expiry": "0"})
            spot = next((_num(r.get("spot_price")) for r in prof if r.get("spot_price")), None)
            states, levels, expo, conf_pts = {}, {}, {}, []
            for e in exps:
                pr = by_alias(prof, e)
                if pr:
                    p = pr.get("profile") or {}
                    states[e] = {"state": p.get("state"), "polarity": p.get("polarity"), "description": p.get("state_description"),
                                 "is_broken": bool(p.get("is_broken")), "oi_share_pct": _num(p.get("oi_share_pct")),
                                 "expiration_date": pr.get("expiration_date")}
                    for c in p.get("confluence") or []:
                        if (c.get("count") or 0) >= 3:
                            conf_pts.append({"strike": _num(c["strike"]), "count": c["count"],
                                             "labels": [f"{l}@{e}" for l in c.get("levels", [])]})
                kr = by_alias(prim, e)
                if kr:
                    levels[e] = {k: _num(v.get("strike")) for k, v in (kr.get("levels") or {}).items()}
                nr = by_alias(net, e)
                if nr:
                    x = nr.get("exposure") or {}
                    expo[e] = {"net_gex": _num(x.get("net_gex")), "net_gex_change": _num(x.get("net_gex_change")),
                               "net_dex": _num(x.get("net_dex")), "oi_share_pct_change": _num(x.get("oi_share_pct_change"))}
            focus = levels.get("0") or levels.get("ALL") or {}
            lo, hi = (spot * 0.98, spot * 1.02) if spot else (0, 1e12)
            ladder = [{"strike": _num(r["strike"]), "abs_gex": _num(r["value"]), "levels": r.get("levels", []),
                       "side": "above" if spot and r["strike"] >= spot else "below"}
                      for r in sorted(strikes, key=lambda r: r["strike"]) if lo <= r["strike"] <= hi]
            top = sorted(ladder, key=lambda r: -(r["abs_gex"] or 0))[:3]
            out[s] = {
                "spot": spot, "states": states, "levels": levels, "confluence": sorted(conf_pts, key=lambda c: -c["count"])[:6],
                "nearest": self._nearest(focus, spot),
                "hvl_side": None if not spot or not focus.get("HVL") else ("above" if spot >= focus["HVL"] else "below"),
                "exposure": expo,
                "top_abs_gex_0dte": [{"strike": t["strike"], "abs_gex": t["abs_gex"], "levels": t["levels"],
                                      "dist_pts": round(t["strike"] - spot, 2) if spot else None} for t in top],
                "strike_ladder_0dte": ladder,
            }
        return out

    @staticmethod
    def _nearest(levels: dict, spot: float | None) -> dict:
        if not spot or not levels:
            return {}
        pts = [(v, k) for k, v in levels.items() if v]
        above = sorted([p for p in pts if p[0] >= spot])
        below = sorted([p for p in pts if p[0] < spot], reverse=True)
        mk = lambda p: {"label": p[1], "strike": p[0], "dist_pts": round(p[0] - spot, 2), "dist_pct": round((p[0] - spot) / spot * 100, 2)}
        res = {}
        if above:
            res["above"] = mk(above[0])
        if below:
            res["below"] = mk(below[0])
        return res

    # --- volatility agent
    def vol(self, syms: list[str]) -> dict:
        ivm = {r["symbol"]: r for r in self.src.call("list_volatility_iv_metrics", {"symbols": syms})}
        bw = {r["symbol"]: r for r in self.src.call("list_volatility_backwardation_summary", {"symbols": syms})}
        out = {}
        for s in syms:
            ts = self.src.call("list_volatility_term_structure", {"symbol": s})
            sk = self.src.call("list_volatility_call_put_skew", {"symbol": s, "expiry": "M1"})
            curve = []
            for a in CURVE_ALIASES:
                r = by_alias(ts, a)
                if r:
                    curve.append({"expiry": a, "ivx": _num(r.get("ivx"))})
            shape = "n/a"
            if len(curve) >= 2 and None not in (curve[0]["ivx"], curve[-1]["ivx"]):
                d = curve[-1]["ivx"] - curve[0]["ivx"]
                shape = "contango" if d > 0.5 else "backwardation" if d < -0.5 else "flat"
            m = ivm.get(s, {})
            ivr = _num(m.get("iv_rank"))
            b = bw.get(s) or {}
            out[s] = {"ivx_avg": _num(m.get("ivx_avg")), "iv_rank": ivr, "iv_percentile": _num(m.get("iv_percentile")),
                      "ivx_5d_change_pct": _num(m.get("ivx_5d_change_pct")), "liquidity_rating": m.get("liquidity_rating"),
                      "iv_bucket": None if ivr is None else ("rich" if ivr >= 70 else "cheap" if ivr <= 30 else "mid"),
                      "term": curve, "term_shape": shape,
                      "largest_weekly_fall_pct": _num((b.get("weekly") or {}).get("change_pct")),
                      "largest_monthly_fall_pct": _num((b.get("monthly") or {}).get("change_pct")),
                      "call_put_skew_m1": _num(sk[0].get("call_put_skew")) if sk else None}
        return out

    # --- range + technical agent
    def rng(self, syms: list[str]) -> dict:
        boxes = {r["symbol"]: r for r in self.src.call("list_0dte_expected_move_boxes", {"symbols": syms})}
        px = {r["symbol"]: r for r in self.src.call("list_technical_price_change", {"symbols": syms})}
        rv = {r["symbol"]: r for r in self.src.call("list_technical_realized_volatility", {"symbols": syms})}
        out = {}
        for s in syms:
            latest = (boxes.get(s) or {}).get("latest") or {}
            snaps = latest.get("snapshots") or {}
            name = next((n for n in ("open", "pre", "eod") if snaps.get(n)), None)
            b = snaps.get(name, {}) if name else {}
            smart = (self.src.call("list_range_tanuki_smart_range", {"symbol": s, "expiry": "0"}) or [{}])[0]
            mp = (self.src.call("list_chain_max_pain_summary", {"symbol": s, "expiry": "0"}) or [{}])[0]
            spot = _num((px.get(s) or {}).get("spot_price"))
            lo, hi = _num(b.get("em_lower")), _num(b.get("em_upper"))
            pos = round((spot - lo) / (hi - lo) * 100, 1) if None not in (spot, lo, hi) and hi != lo else None
            sp_ = _num(smart.get("spot_price")) or spot
            put_d, call_d = _num((smart.get("put") or {}).get("distance_pts")), _num((smart.get("call") or {}).get("distance_pts"))
            out[s] = {"box_snapshot": name, "box_target_date": latest.get("target_date"), "box_low": lo, "box_high": hi,
                      "box_width_pts": round(hi - lo, 2) if None not in (lo, hi) else None, "pos_in_box_pct": pos,
                      "smart_low": round(sp_ - put_d, 2) if None not in (sp_, put_d) else None,
                      "smart_high": round(sp_ + call_d, 2) if None not in (sp_, call_d) else None,
                      "smart_skew": smart.get("skew"), "max_pain": _num(mp.get("max_pain_strike")),
                      "max_pain_dist_pct": _num(mp.get("distance_pct")),
                      "spot": spot, "chg_pct": _num((px.get(s) or {}).get("change_pct")), "chg_pts": _num((px.get(s) or {}).get("change_pts")),
                      "hv_20d": _num((rv.get(s) or {}).get("hv_20d")), "hv_30d": _num((rv.get(s) or {}).get("hv_30d")),
                      "iv_hv_spread_30": _num((rv.get(s) or {}).get("iv_hv_spread_30_vol_pts"))}
        return out

    # --- cross-asset analyst: futures->index level translation + regime agreement
    def cross(self, syms: list[str], struct: dict) -> dict:
        conv = {r["symbol"]: _num(r.get("conversion_factor")) for r in
                self.src.call("list_fundamentals_conversion_factor", {"symbols": syms})}
        translated = []
        for fut, idx in [("/ES1", "SPX"), ("/NQ1", "NDX")]:
            if fut in struct and idx in struct:
                fs, is_ = struct[fut]["spot"], struct[idx]["spot"]
                f_hvl = (struct[fut]["levels"].get("0") or {}).get("HVL")
                i_hvl = (struct[idx]["levels"].get("0") or {}).get("HVL")
                if fs and is_ and f_hvl and i_hvl:
                    t = round(f_hvl * is_ / fs, 2)
                    translated.append({"future": fut, "index": idx, "factor": conv.get(fut), "future_hvl": f_hvl,
                                       "future_hvl_as_index": t, "index_hvl": i_hvl, "gap_pts": round(t - i_hvl, 2)})
        zero = {s: (struct[s]["states"].get("0") or {}).get("polarity") for s in syms if s in struct}
        vals = {v for v in zero.values() if v}
        return {"translated_hvl": translated, "zero_dte_polarity": zero,
                "regime_agreement": "aligned" if len(vals) == 1 else "mixed" if vals else "n/a",
                "tqqq_note": "TQQQ is 3x leveraged: read direction from NDX//NQ1 structure; TQQQ's own chain shows TQQQ-specific flow."}

    # --- narrator
    def narrate(self, facts: dict, retry_strict: bool = False) -> str:
        if self.s.anthropic_key and not retry_strict:
            try:
                return self._llm(facts)
            except Exception:
                pass
        return self._deterministic(facts)

    def _llm(self, facts: dict) -> str:
        slim = {k: v for k, v in facts.items()}
        for s in slim["structure"]:
            slim["structure"] = {k: {kk: vv for kk, vv in v.items() if kk != "strike_ladder_0dte"} for k, v in slim["structure"].items()}
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                          headers={"x-api-key": self.s.anthropic_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          json={"model": self.s.model, "max_tokens": 700,
                                "system": ("You are a market-structure analyst. Use ONLY numbers present in the JSON. "
                                           "Be descriptive, never give buy/sell instructions. 6 bullets max, plain text."),
                                "messages": [{"role": "user", "content": json.dumps(slim)[:12000]}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text")

    @staticmethod
    def _deterministic(f: dict) -> str:
        lines = []
        for s, st in f["structure"].items():
            z, a = st["states"].get("0", {}), st["states"].get("ALL", {})
            n = st["nearest"]
            line = f"{s}: 0DTE gamma {z.get('state', 'n/a')} ({z.get('polarity', 'n/a')}){' [broken]' if z.get('is_broken') else ''}, all-expiry {a.get('polarity', 'n/a')}"
            if st.get("hvl_side") and st["spot"]:
                line += f"; spot {st['spot']:.2f} is {st['hvl_side']} HVL"
            if n.get("above"):
                line += f"; next above {n['above']['label']} {n['above']['strike']:.2f} ({n['above']['dist_pts']:+.2f} pts)"
            if n.get("below"):
                line += f", below {n['below']['label']} {n['below']['strike']:.2f} ({n['below']['dist_pts']:+.2f} pts)"
            v = f["vol"].get(s, {})
            if v.get("iv_rank") is not None:
                line += f"; IV rank {v['iv_rank']:.2f} ({v['iv_bucket']}), term {v['term_shape']}"
            lines.append("- " + line)
        lines.append(f"- Cross-asset: zero-DTE regimes are {f['cross']['regime_agreement']}.")
        return "\n".join(lines)

    # --- critic
    def critic(self, narrative: str, facts: dict) -> tuple[str, list[str], bool]:
        known: set[float] = set()
        _collect_numbers(facts, known)
        res = output_guard(narrative, known)
        if res.ok:
            return res.cleaned, [], True
        retry = output_guard(self.narrate(facts, retry_strict=True), known)
        if retry.ok:
            return retry.cleaned, ["LLM narrative failed grounding; fell back to deterministic."] + res.reasons, True
        return retry.cleaned, res.reasons + retry.reasons, False


class Graph:
    def __init__(self, source: Source, settings: Settings | None = None, queue: ApprovalQueue | None = None):
        self.s = settings or Settings()
        self.queue = queue or ApprovalQueue()
        self.agents = Agents(source, self.s, self.queue)
        self.src = source

    def snapshot(self, symbols: list[str] | None = None, expiries: list[str] | None = None) -> dict:
        """Standing dashboard plan (pre-approved): fixed read-only calls, rate-limited client-side."""
        g = input_guard("", symbols or DEFAULT_SYMBOLS, expiries or DEFAULT_EXPIRIES)
        if not g.ok:
            return {"ok": False, "errors": g.reasons}
        syms, exps = g.cleaned["symbols"], g.cleaned["expiries"]
        before = self.src.calls_made
        with ThreadPoolExecutor(max_workers=3) as ex:
            fs, fv, fr = ex.submit(self.agents.structure, syms, exps), ex.submit(self.agents.vol, syms), ex.submit(self.agents.rng, syms)
            struct, vol, rng = fs.result(), fv.result(), fr.result()
        facts = {"structure": struct, "vol": vol, "range": rng, "cross": self.agents.cross(syms, struct)}
        text, issues, ok = self.agents.critic(self.agents.narrate(facts), facts)
        return {"ok": True, "mode": self.src.mode, "symbols": syms, "expiries": exps, "facts": facts, "narrative": text,
                "guardrail_ok": ok, "guardrail_issues": issues, "mcp_calls": self.src.calls_made - before, "disclaimer": DISCLAIMER}

    def route(self, question: str) -> list[str]:
        tools: list[str] = []
        for pat, ts in CONCEPT_ROUTES:
            if pat.search(question):
                tools += [t for t in ts if t not in tools]
        return tools or ["list_gamma_profile_states", "list_key_levels_primary"]

    KEY_FIELDS = ("aliases", "state", "polarity", "iv_rank", "iv_percentile", "ivx_avg", "ivx", "call_put_skew",
                  "max_pain_strike", "spot_price", "change_pct", "hv_20d", "net_gex", "snapshot_type")

    @classmethod
    def _summarise(cls, tool: str, rows: Any) -> str:
        """Compact, grounded view of a tool result: up to 4 rows, key scalar fields only."""
        if not isinstance(rows, list):
            return f"- {tool}: error ({str(rows.get('error', ''))[:120]})"
        out = [f"- {tool}: {len(rows)} rows"]
        for r in rows[:4]:
            flat = {**r, **(r.get("profile") or {}), **(r.get("exposure") or {})}
            parts = []
            for k in cls.KEY_FIELDS:
                v = flat.get(k)
                if v is None or isinstance(v, (dict, bool)):
                    continue
                parts.append(f"{k}={'/'.join(v) if isinstance(v, list) else v}")
            if r.get("levels") and isinstance(r["levels"], dict):
                parts += [f"{k}={(v or {}).get('strike')}" for k, v in r["levels"].items()]
            if parts:
                out.append(f"    {r.get('symbol', '')} " + ", ".join(parts[:7]))
        return "\n".join(out)

    def ask(self, question: str, symbols: list[str] | None = None, expiries: list[str] | None = None,
            export: bool = False, approval_id: str | None = None) -> dict:
        found = re.findall(r"(?<![A-Za-z])(/?[A-Z]{2,5}1?!?)(?![a-z])", question)
        stop = {"IV", "OI", "GEX", "DEX", "HVL", "ALL", "ET", "AI", "RV", "HV", "DTE"}
        # symbols named in the question win; the caller's list (e.g. the open tab) is only a fallback
        named = [s for s in found if s not in stop]
        syms = named or symbols or DEFAULT_SYMBOLS[:1]
        # case-sensitive on purpose: "all" in prose ("ignore all ...") is not the ALL alias
        exps = expiries or re.findall(r"\b(0[dD][tT][eE]|w[1-4]|M[1-3]|ALL)\b", question) or ["0"]
        exps = ["0" if e.lower() == "0dte" else e for e in exps]
        g = input_guard(question, syms, exps)
        if not g.ok:
            return {"ok": False, "stage": "guard_in", "errors": g.reasons}
        syms, exps = g.cleaned["symbols"], g.cleaned["expiries"]
        tools = self.route(question)
        plan = [(t, a) for t in tools for e in exps[:1] for a in build_calls(t, syms, e, last_trading_day())]
        kind = needs_approval(len(plan), self.s.hitl_call_budget, any(t.startswith("list_history") for t in tools), export)
        if kind:
            ap = self.queue.get(approval_id) if approval_id else None
            if ap is None:
                ap = self.queue.request(kind, f"{kind}: {len(plan)} tool calls for {syms} {exps}",
                                        {"question": question, "tools": tools, "symbols": syms, "expiries": exps})
            if ap.status == "pending":
                return {"ok": True, "stage": "awaiting_approval", "approval_id": ap.id, "plan": tools}
            if ap.status == "rejected":
                return {"ok": False, "stage": "rejected", "approval_id": ap.id}
        results: dict[str, Any] = {}
        used: list[str] = []
        for t, a in plan:
            try:
                results.setdefault(t, []).extend(self.src.call(t, a))
                if t not in used:
                    used.append(t)
            except Exception as e:  # tool error is surfaced, not hidden
                results[t] = {"error": str(e)}
        known: set[float] = set()
        _collect_numbers(results, known)
        known |= {float(len(r)) for r in results.values() if isinstance(r, list)}
        summary = "\n".join(self._summarise(t, r) for t, r in results.items())
        g_out = output_guard(f"Tools used for {', '.join(syms)} / {', '.join(exps)}:\n{summary}", known)
        return {"ok": True, "stage": "done", "tools_used": used, "symbols": syms, "expiries": exps, "results": results,
                "summary": g_out.cleaned, "guardrail_ok": g_out.ok, "guardrail_issues": g_out.reasons}
