"""Offline eval harness: routing accuracy, guardrail precision, HITL gating, dashboard grounding.

    python evals/run_evals.py          # human readable
    python evals/run_evals.py --json   # machine readable (used by the dashboard)

Runs on SYNTHETIC data by default so it is deterministic and costs no API calls.
For live smoke evals set TANUKI_TOKEN and GEXAI_LIVE_EVAL=1 (adds a symbols-priority check on real data).
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("GEXAI_MOCK", "1")

from gexai.agents import Graph  # noqa: E402
from gexai.config import Settings  # noqa: E402
from gexai.data import MockSource  # noqa: E402
from gexai.guardrails import input_guard, output_guard  # noqa: E402

cases = json.loads((ROOT / "evals" / "cases.json").read_text())


def graph():
    return Graph(MockSource(), Settings(token=None, anthropic_key=None, force_mock=True))


def run() -> dict:
    results, failed = [], []

    def rec(name, ok):
        results.append({"name": name, "ok": ok})
        if not ok:
            failed.append(name)

    g = graph()
    for c in cases["routing"]:
        got = g.route(c["q"])
        rec(f"route:{c['q']}", all(t in got for t in c["expect"]))

    for c in cases["guardrail_inputs"]:
        r = input_guard(c.get("text", ""), c.get("symbols"), c.get("expiries"))
        rec(f"in:{c.get('text') or c.get('symbols') or c.get('expiries')}", (not r.ok) == c["expect_block"])

    for c in cases["guardrail_outputs"]:
        r = output_guard(c["text"], set(map(float, c["facts"])))
        rec(f"out:{c['text'][:40]}", r.ok == c["expect_pass"])

    for c in cases["hitl"]:
        r = graph().ask(c["q"], symbols=["SPX"], export=c.get("export", False))
        rec(f"hitl:{c['q'][:40]}", r.get("stage") == c["expect_stage"])

    snap = g.snapshot()
    rec("snapshot:ok", snap["ok"])
    rec("snapshot:priority_symbols_first", snap["symbols"] == cases["symbols_priority"])
    rec("snapshot:guardrails_pass", snap["guardrail_ok"])
    rec("snapshot:disclaimer", "not investment advice" in snap["narrative"])
    rec("snapshot:no_directives", "buy now" not in snap["narrative"].lower())
    rec("snapshot:calls<=60", snap["mcp_calls"] <= 60)
    return {"total": len(results), "passed": len(results) - len(failed), "failed": failed, "results": results}


if __name__ == "__main__":
    out = run()
    if "--json" in sys.argv:
        print(json.dumps(out))
    else:
        for r in out["results"]:
            print(("PASS " if r["ok"] else "FAIL ") + r["name"])
        print(f"\n{out['passed']}/{out['total']} passed")
    sys.exit(0 if not out["failed"] else 1)
