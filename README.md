# My_AgenticAI_CapStone: GEX AI Analytics

Agentic dashboard on the TanukiTrade GEX MCP server (`https://mcp.tanukitrade.com/mcp/v1`, 49 read-only tools).
First load: **SPX, /NQ1, /ES1, NDX, TQQQ** (TradingView spellings like `/NQ1!` are normalised).

## Demo

[![Watch the 4-minute demo](docs/demo/GEX_AI_Analytics_Demo_poster.jpg)](docs/demo/GEX_AI_Analytics_Demo.mp4)

A 3 min 55 s narrated walkthrough (voice-over and light background music) on synthetic data: architecture, agents, dashboard, MCP routing, human approval, guardrails and evals. [Download the MP4](docs/demo/GEX_AI_Analytics_Demo.mp4).

📄 **System design document:** [docs/GEX_AI_Analytics_System_Design.pdf](docs/GEX_AI_Analytics_System_Design.pdf) (architecture, agent flow, MCP integration, HITL, guardrails, evals, risks and roadmap).

📄 **Problem definition, data processing and evaluation criteria:** [docs/GEX_AI_Analytics_Problem_Data_Evaluation.pdf](docs/GEX_AI_Analytics_Problem_Data_Evaluation.pdf)

| Capstone requirement | Where |
|---|---|
| Multi-agent | `agents.py`: router, structure, vol, range/tech, cross-asset analyst, narrator, critic |
| MCP | `mcp_client.py`: streamable-HTTP JSON-RPC, bearer token, 110/min limiter, pagination, DATA_WARMING retry |
| Human in the loop | `hitl.py` + dashboard panel: history pulls, oversized plans and exports pause until approved |
| Evals | `evals/run_evals.py`, `evals/cases.json`; `tests/` (includes a schema-shape regression test with illustrative values) |
| Guardrails | `guardrails.py`: input (token/injection/symbol/expiry), tool (read-only allow-list, flat args, 4 KiB), output (no directives, numeric grounding, disclaimer) |

## Run it yourself (Mac or Windows)
```bash
git clone <your repo> && cd my-agenticai-capstone
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 1. token: copy from app.tanukitrade.com -> Developer -> API Access. Token only, no "Bearer".
export TANUKI_TOKEN='xxxxxxxx.xxxxxxxxxxxxxxxx'         # Windows PowerShell: $env:TANUKI_TOKEN='...'

# 2. smoke test the connection + dump the live catalog (needs network)
python scripts/discover_tools.py                        # writes docs/tool_catalog.json (git-ignored)

# 3. offline checks (synthetic data, no token needed)
pytest -q && GEXAI_MOCK=1 python evals/run_evals.py

# 4. dashboard on LIVE data
python -m gexai.server                                  # http://127.0.0.1:8765  (badge says LIVE)
```
Without a token, or with `GEXAI_MOCK=1`, the app shows a SYNTHETIC badge. Optional `ANTHROPIC_API_KEY`
switches the narrator to Claude; the critic still enforces numeric grounding.
Never put the token in code, URLs, prompts or commits (`.env` is git-ignored).

## Verified against the live server (2026-11-28)
- Gamma, vol-surface, range and max-pain tools take a **single** `symbol` and/or `expiry` (+ optional `method`); no `expiries` array exists.
  Omit `expiry` to get every expiry for a symbol and pick rows by their `aliases` list.
- Array tools (`symbols`, max 300): iv_metrics, backwardation summary, 0DTE boxes, price change, realized vol, conversion factor.
- Strike tools require `symbol` + `expiry`. `/ES1` and `/NQ1` are synthetic (mapped from SPX and QQQ), so their IV equals the source's.
- `profile.state` has codes like `POS_TRANSITION`; polarity is `positive`/`negative`. Confluence comes inside the profile row.
- Boxes carry `eod`/`pre`/`open` snapshots for a `target_date` that can lag on weekends; the UI shows it.
- Weekend/holiday: alias `0` resolves to the next trading day's expiry.
- Not yet verified live: `list_earnings` argument shape, history tools other than gamma profile, signed `net_gex` strike bars (UI colours by above/below spot instead).

## Live run evidence

Verified against the live TanukiTrade MCP server on 10 December 2026: the dashboard showed the **LIVE · Tanuki MCP** badge and loaded SPX, /NQ1, /ES1, NDX and TQQQ with 46 MCP calls per refresh, with the AI read passing its guardrails.

| SPX | /NQ1 | TQQQ |
|---|---|---|
| ![SPX live](docs/live/live_spx_redacted.jpg) | ![/NQ1 live](docs/live/live_nq1_redacted.jpg) | ![TQQQ live](docs/live/live_tqqq_redacted.jpg) |

Human in the loop on live data: a history question paused, was approved, then ran `list_gamma_profile_states` and `list_history_gamma_profile_states` against the live server.

![HITL live](docs/live/live_hitl_redacted.jpg)

Market values are blurred on purpose: TanukiTrade's API terms allow private, non-commercial use and do not allow publishing API output. Unredacted captures are kept locally in `private/` (git-ignored) and deleted within 30 days of PRO access ending.

## Related work

- [CRM AI Project](https://github.com/absha03/crm-ai-project): the team capstone I built with [absha03](https://github.com/absha03), a CRM application with RAG-based customer Q&A, evals and observability. Fork: [manishgajaralwar-coder/crm-ai-project](https://github.com/manishgajaralwar-coder/crm-ai-project).

## Data and disclaimer
This repo contains code only. It ships no TanukiTrade data: you need your own TanukiTrade PRO subscription
and token, and their output is for private, non-commercial use. Mock and test values are synthetic.
Nothing here is investment advice or a trade signal. Code is MIT licensed (see `LICENSE`).

## Suggested next steps
1. Regime timeline from `list_history_gamma_profile_states` (pre/open/close) with flip alerts behind the approval gate.
2. Earnings/implied-move overlay for NDX heavyweights via `list_earnings`.
3. LLM-as-judge eval on narratives, LangGraph port, OpenTelemetry/Langfuse traces.
4. Overlay your GEXBot / SpotGamma / ThetaData levels on the same ladder.
