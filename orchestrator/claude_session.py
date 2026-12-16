"""Pieces of the Claude Code adapter, carried over from an earlier harness (tested there on real
sessions): the isolation flags, a scrubbed environment, and session cost parsing with a fallback
for sessions cut off before their result event. adapter.py builds on this file."""
import json
import os
import sys
from pathlib import Path

TOOLS = "Bash,Read,Edit,Write,Glob,Grep"   # no Agent/Task tool: an agent cannot spawn helpers
MIN_SESSION_USD = 0.25                     # don't start a session with less than this left


# Refused for agents: a substring `pkill -f` reaches processes outside the session. The
# session sandbox is the boundary (it also stops `sh -c` and `xargs kill`); this rule gives the agent
# a clear refusal for the common forms. Adds no prompt tokens. `kill <pid>` stays allowed.
DENIED_TOOLS = "Bash(pkill *),Bash(killall *)"


def claude_cmd(model, budget_usd):
    """Headless, isolated Claude Code session: 6 tools, no MCP servers, no user settings, no memory."""
    budget = [] if budget_usd is None else ["--max-budget-usd", f"{budget_usd:.2f}"]
    return ["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
            *budget, "--tools", TOOLS, "--disallowedTools", DENIED_TOOLS,
            "--permission-mode", "bypassPermissions", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "", "--safe-mode",
            "--no-session-persistence"]

# $/MTok, used only when a session ends without a result event (killed, crashed): then we
# price its per-message usage ourselves so a cut-off session is never free compute.
PRICES = {"claude-opus-5-5": dict(inp=4.0, out=20.0, cache_read=0.20, cache_5m=5.0, cache_1h=8.0),
          "claude-sonnet-5-5": dict(inp=2.0, out=10.0, cache_read=0.10, cache_5m=2.5, cache_1h=4.0)}


def usage_cost(usages, model):
    p = PRICES[model]
    total = 0.0
    for u in usages:
        cc = u.get("cache_creation") or {}
        c1h = cc.get("ephemeral_1h_input_tokens", 0)
        c5m = cc.get("ephemeral_5m_input_tokens", u.get("cache_creation_input_tokens", 0) - c1h)
        total += (u.get("input_tokens", 0) * p["inp"] + u.get("output_tokens", 0) * p["out"]
                  + u.get("cache_read_input_tokens", 0) * p["cache_read"] + c5m * p["cache_5m"] + c1h * p["cache_1h"]) / 1e6
    return total


def parse_session(path, model):
    """Cost, turns, result subtype, rate-limit states and whether cost came from the result event."""
    cost, turns, subtype, limits, usages = None, 0, None, [], {}
    with open(path) as stream:
        lines = list(stream)
    for line in lines:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(e, dict):
            continue
        if e.get("type") == "result":
            if e.get("total_cost_usd") is not None:
                cost = float(e["total_cost_usd"])
            turns, subtype = e.get("num_turns", 0), e.get("subtype")
        elif e.get("type") == "assistant":
            m = e.get("message") or {}
            if m.get("id") and m.get("usage"):
                usages[m["id"]] = m["usage"]  # one message can span several events; keep the last
        elif e.get("type") == "rate_limit_event":
            i = e.get("rate_limit_info") or {}
            limits.append({k: i.get(k) for k in ("status", "rateLimitType", "resetsAt")}
                          | {"utilization": {w: v.get("utilization") for w, v in (i.get("unifiedWindows") or {}).items()}})
    estimated = cost is None
    if estimated:
        cost = usage_cost(usages.values(), model)
        turns = len(usages)
    return cost, turns, subtype, limits, estimated



def child_env(agent):
    """A scrubbed environment: nothing from the parent Claude session leaks in."""
    # ANTHROPIC_API_KEY passes through when set, so trials can bill an API account instead of a subscription.
    keep = {k: os.environ[k] for k in ("HOME", "USER", "LANG", "TMPDIR", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN") if k in os.environ}
    keep["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin", "/usr/sbin",
                                    "/sbin", str(Path.home() / ".local" / "bin")])
    keep["TERM"] = "dumb"
    keep["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    # A neutral name: an agent ID such as r16 would tell an agent the team has at least 16 members.
    keep["GIT_AUTHOR_NAME"] = keep["GIT_COMMITTER_NAME"] = "researcher"
    keep["GIT_AUTHOR_EMAIL"] = keep["GIT_COMMITTER_EMAIL"] = "researcher@qr.local"
    return keep

