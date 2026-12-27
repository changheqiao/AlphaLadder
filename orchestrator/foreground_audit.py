"""Read the private foreground tool in Codex transcript and rollout records."""
import json


NAME = "qr_foreground.run"


def foreground_arguments(item):
    if not isinstance(item, dict):
        return None
    kind = item.get("type")
    if kind == "function_call":
        if (item.get("namespace"), item.get("name")) != ("mcp__qr_foreground", "run"):
            return None
    elif (kind not in ("mcp_tool_call", "McpToolCall")
          or (item.get("server"), item.get("tool")) != ("qr_foreground", "run")):
        return None
    args = item.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if isinstance(args, dict) and isinstance(args.get("command"), str):
        return args
    return None


def foreground_command(item):
    """Exact qr_foreground.run only. Return a command for attempts, including failures."""
    return (foreground_arguments(item) or {}).get("command")


def foreground_result(item):
    """Decode the child exit and output independently of the MCP transport status."""
    if foreground_command(item) is None:
        return None
    result = item.get("result")
    if not isinstance(result, dict):
        result = {}
    blocks = result.get("content") or []
    if not isinstance(blocks, list):
        blocks = []
    text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str))
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    valid = isinstance(payload, dict) and isinstance(payload.get("output"), str)
    error = item.get("error")
    if not valid:
        payload = {}
    code = payload.get("exit_code")
    timed_out = bool(payload.get("timed_out"))
    failed = (not valid or item.get("status") != "completed" or error or result.get("isError")
              or result.get("is_error") or timed_out or type(code) is not int or code != 0)
    return dict(status=item.get("status"), error=error, exit_code=code, is_error=bool(failed),
                timed_out=timed_out, truncated=bool(payload.get("truncated")),
                aggregated_output=payload.get("output", text))
