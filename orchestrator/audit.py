"""Best-effort transcript audit of workdir and development-store access."""
import json
from pathlib import Path
import re
import shlex

from orchestrator.foreground_audit import foreground_command


def events(path):
    if not Path(path).is_file():
        return
    with Path(path).open(errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def accesses(event, seen_foreground=None):
    if event.get("type") == "file_access":
        yield "path", event.get("path")
    message = event.get("message")
    tool_uses = message.get("content", []) if isinstance(message, dict) else []
    for use in tool_uses if isinstance(tool_uses, list) else []:
        if not isinstance(use, dict) or use.get("type") != "tool_use":
            continue
        inputs = use.get("input") or {}
        for field in ("file_path", "path"):
            if field in inputs:
                yield "path", inputs[field]
        if isinstance(inputs.get("command"), str):
            yield "command", inputs["command"]
    item = event.get("item") or (event.get("params") or {}).get("item") or {}
    if event.get("type") in {"item.started", "item.completed"}:
        command = foreground_command(item)
        if command is not None:
            # Audit the attempt even if interruption leaves no completed item.
            key = (item.get("id"), command)
            if seen_foreground is None or not key[0] or key not in seen_foreground:
                if seen_foreground is not None:
                    seen_foreground.add(key)
                yield "command", command
    if (event.get("type") == "item.completed" and item.get("type") == "command_execution") or (
        event.get("method") == "item/completed" and item.get("type") == "commandExecution"
    ):
        yield "command", item.get("command")


def inspect(path, workdir, development_store, tools_dir=None):
    allowed = [Path(workdir).resolve(), Path(development_store).resolve()]
    if tools_dir is not None:
        allowed.append(Path(tools_dir).resolve())
    flags, scratch, seen_foreground = [], 0, set()
    for event in events(path):
        for kind, value in accesses(event, seen_foreground):
            if not isinstance(value, str):
                continue
            if kind == "command":
                try:
                    tokens = shlex.split(value)
                except ValueError:
                    tokens = value.split()
                candidates = re.findall(r"(?:^|(?<=[\s'\"=]))(?:/[a-zA-Z_.][^\s'\"]*|(?:\.\./)+[^\s'\"]*)", value)
                candidates.extend(token for token in tokens if token.startswith("./"))
                if re.search(r"(?<![\w-])qr-python\b", value) or (
                    re.search(r"\bpython(?:3(?:\.\d+)?)?\b", value)
                    and ("QR_DEV_STORE" in value or str(allowed[1]) in value)
                ):
                    scratch += 1
            else:
                candidates = [value]
            for candidate in dict.fromkeys(candidates):
                if candidate.startswith(("/dev/null", "/usr/bin/", "/bin/")):
                    continue
                target = (allowed[0] / candidate).resolve()
                if not any(target.is_relative_to(root) for root in allowed):
                    flags.append({"path": str(target), "kind": kind})
    return {"flagged": flags, "scratch_analyses": scratch}
