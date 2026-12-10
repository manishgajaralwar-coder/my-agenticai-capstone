"""Flask API + static dashboard.   python -m gexai.server  ->  http://127.0.0.1:8765"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time

from flask import Flask, jsonify, request, send_from_directory

from .agents import Graph
from .config import DEFAULT_EXPIRIES, DEFAULT_SYMBOLS, Settings
from .data import make_source
from .hitl import ApprovalQueue

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEB = ROOT / "web"


def create_app(settings: Settings | None = None) -> Flask:
    s = settings or Settings()
    queue = ApprovalQueue()
    graph = Graph(make_source(s), s, queue)
    app = Flask(__name__, static_folder=str(WEB), static_url_path="")
    cache: dict = {}

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/api/config")
    def config():
        return jsonify({"mode": graph.src.mode, "symbols": DEFAULT_SYMBOLS, "expiries": DEFAULT_EXPIRIES,
                        "prompt_pack": PROMPT_PACK})

    @app.get("/api/snapshot")
    def snapshot():
        syms = request.args.get("symbols")
        key = syms or "default"
        hit = cache.get(key)
        if hit and time.time() - hit[0] < 55 and not request.args.get("force"):
            return jsonify(hit[1])
        res = graph.snapshot(syms.split(",") if syms else None)
        cache[key] = (time.time(), res)
        return jsonify(res)

    @app.post("/api/ask")
    def ask():
        b = request.get_json(force=True)
        return jsonify(graph.ask(b.get("question", ""), b.get("symbols"), b.get("expiries"),
                                 bool(b.get("export")), b.get("approval_id")))

    @app.get("/api/approvals")
    def approvals():
        return jsonify(queue.list())

    @app.post("/api/approvals/<aid>")
    def decide(aid):
        b = request.get_json(force=True)
        return jsonify(vars(queue.decide(aid, bool(b.get("approve")), b.get("note", ""))))

    @app.get("/api/evals")
    def evals():
        p = subprocess.run([sys.executable, str(ROOT / "evals" / "run_evals.py"), "--json"],
                           capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "GEXAI_MOCK": "1"})
        return app.response_class(p.stdout or "{}", mimetype="application/json")

    return app


PROMPT_PACK = [
    "SPX 0DTE expected-move boxes: where is price inside today's box?",
    "What is the current 0DTE gamma profile state of /NQ1?",
    "SPX net GEX today, its change since yesterday, and which expiry's OI changed most",
    "/ES1 key levels with confluence through the first Friday expiry",
    "Which names have IV rank high and a negative gamma profile on 0, w1, M1, ALL?",
    "How did the SPX gamma state change over the past week (pre/open/close snapshots)?",
    "SPX 0DTE largest absolute GEX levels and distance from price",
    "NDX term structure and backwardation vs TQQQ",
]

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8765, debug=False)
