"""Dump the live MCP tool catalog (names, descriptions, JSON schemas) to docs/tool_catalog.json.

    export TANUKI_TOKEN=...      # token only, no 'Bearer' prefix
    python scripts/discover_tools.py

Run this once, then align FIELD_ALIASES in src/gexai/data.py and the tool args in agents.py.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from gexai.config import Settings  # noqa: E402
from gexai.mcp_client import TanukiMcpClient  # noqa: E402

s = Settings()
c = TanukiMcpClient(s)
c.connect()
tools = c.list_tools()
out = pathlib.Path(__file__).resolve().parents[1] / "docs" / "tool_catalog.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(tools, indent=2))
print(f"{len(tools)} tools written to {out}")
for t in tools:
    print(f"- {t['name']}: {(t.get('description') or '')[:90]}")
