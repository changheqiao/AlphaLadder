"""Thin command-line clients for the broker. The fake adapter uses these parsers too."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


WAIT_SECONDS, POLL_SECONDS = 90, 1.0
JOB_WAIT_SECONDS = 600
NOTE_CHARS = 1000
TOOL_SOURCE_BYTES = 16 * 1024
SCOPES = ("template", "team")
ORG_OPTIONS = ("scope", "skip_gate", "directive", "draw", "to", "item")


def install_tools(directory):
    """Give subprocesses the broker commands even when run directly from a checkout."""
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    python = shlex.quote(sys.executable)
    for action in ("submit", "evaluate", "quick", "wait", "library", "board", "post", "assign", "select", "budget",
                   "ledger", "propose", "reflect", "cards", "close", "review", "vote", "direct", "allocate",
                   "handover", "toolbox"):
        tool = directory / f"qr-{action}"
        tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} -m orchestrator.tools {action} "$@"\n')
        tool.chmod(0o700)
    # The harness Python with numpy, pandas and `qrbase.research` (a development-data helper) for
    # the agent's own analysis scripts. It reads only QR_DEV_STORE.
    tool = directory / "qr-python"
    tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} "$@"\n')
    tool.chmod(0o700)


def post(endpoint, token, action, data):
    if endpoint.startswith("fifo://"):
        from orchestrator import local_broker
        return local_broker.post(endpoint, token, action, data)
    request = Request(
        f"{endpoint}/{action}", data=json.dumps(data).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=20) as response:
            return json.load(response)
    except HTTPError as exc:
        with exc:
            raise ValueError(json.load(exc)["error"]) from None


def _seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected positive, finite seconds")
    return seconds


def _wait_jobs(jobs, request, timeout):
    """Wait in the CLI process. One deadline for the batch, no resubmissions or parallel FIFO reads."""
    deadline = time.monotonic() + timeout
    states = {job: {"status": "pending"} for job in jobs}
    pending = list(states)
    pause = 0.1
    while pending:
        for job in pending:
            if time.monotonic() >= deadline:
                break
            state = request("job", {"job": job})
            if state["status"] not in ("pending", "done", "failed"):
                raise ValueError(f"Unexpected job status for {job}")
            states[job] = state
        pending = [job for job in pending if states[job]["status"] == "pending"]
        remaining = deadline - time.monotonic()
        if not pending or remaining <= 0:
            break
        time.sleep(min(pause, remaining))
        pause = min(POLL_SECONDS, pause * 1.5)
    failed = any(state["status"] == "failed" for state in states.values())
    status = "pending" if pending else "failed" if failed else "done"
    return {"status": status, "jobs": states, "pending": pending, "timed_out": bool(pending)}


def _toolbox_parser(parser):
    ops = parser.add_subparsers(dest="op", required=True)
    ops.add_parser("list", help="Show open requests and published helpers")
    for op, help_text in (
        ("request", "Describe the generic helper you need"),
        ("claim", "Reserve an open request for development"),
        ("decline", "Explain why the request is being declined"),
        ("publish", "Publish a UTF-8 Python helper and usage notes"),
        ("get", "Inspect a helper or save a verified copy with --out"),
        ("feedback", "Report the outcome after trying a helper"),
    ):
        cmd = ops.add_parser(op, help=help_text)
        cmd.add_argument("name", metavar="NAME")
        if op == "publish":
            cmd.add_argument("file", type=Path, metavar="FILE", help="Python source, at most 16 KiB")
        if op in {"request", "decline", "publish"}:
            cmd.add_argument("text", metavar="TEXT", help=help_text)
        elif op == "get":
            cmd.add_argument("--out", type=Path, metavar="NEW_PATH", help="Save without overwriting or running")
        elif op == "feedback":
            cmd.add_argument("text", choices=("used", "failed"))


def _toolbox(args, request):
    """Paths belong to the calling seat. Only the helper text crosses the broker channel."""
    out = args.pop("out", None)
    if args["op"] == "publish":
        path = args.pop("file")
        if not path.is_file():
            raise ValueError("Publish a regular file")
        with path.open("rb") as stream:
            raw = stream.read(TOOL_SOURCE_BYTES + 1)
        if len(raw) > TOOL_SOURCE_BYTES:
            raise ValueError("Tool source exceeds 16 KiB")
        args["source"] = raw.decode("utf-8")
    result = request("toolbox", args)
    if args["op"] != "get":
        return result
    source = result.get("source")
    if not isinstance(source, str):
        raise ValueError("Missing tool source")
    raw = source.encode("utf-8")
    if len(raw) > TOOL_SOURCE_BYTES or hashlib.sha256(raw).hexdigest() != result.get("sha256"):
        raise ValueError("Invalid tool size or SHA-256")
    if out is None:
        return result
    with out.open("xb") as stream:
        stream.write(raw)
    return {**{k: v for k, v in result.items() if k != "source"}, "saved": str(out)}


def run_tool(argv, request):
    parser = argparse.ArgumentParser(prog="qr-tool")
    commands = parser.add_subparsers(dest="action", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("file", type=Path)
    submit.add_argument("--name", required=True)
    submit.add_argument("--why", required=True)
    submit.add_argument("--wait", action="store_true")
    submit.add_argument("--builds-on", nargs="*", default=[], metavar="ID",
                        help="Factor IDs this one develops (yours or, in a shared design, a teammate's)")
    submit.add_argument("--hypothesis", help="What you expect and why (needed where the design keeps a ledger)")
    submit.add_argument("--family", help="Factor family (needed where the design keeps a ledger)")
    submit.add_argument("--card", help="The card this factor implements (needed in a lead team)")
    submit.add_argument("--test", help="The card's test this factor runs, 1 to 5, or 'extension' (lead team v2)")
    submit.add_argument("--scope", choices=SCOPES, help="Where --builds-on IDs come from (organization templates)")
    submit.add_argument("--skip-gate", action="store_true", default=None,
                        help="Past the gate, straight to the program's checks (organization templates)")
    submit.add_argument("--directive", help="The direction this factor works on (organization templates)")
    submit.add_argument("--item", help="The idea handed to you that this factor is written for (teams with stages)")
    quick = commands.add_parser("quick")
    quick.add_argument("file", type=Path)
    quick.add_argument("--item", help="Tag this check with a handed idea ID for rolling code-stage evidence")
    quick.add_argument("--days", type=int)
    quick_wait = quick.add_mutually_exclusive_group()
    quick_wait.add_argument("--no-wait", dest="wait", action="store_false")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("ids", nargs="*")
    evaluate.add_argument("--folds", type=json.loads)
    evaluate.add_argument("--job")
    evaluate.add_argument("--wait", action="store_true")
    evaluate.add_argument("--scope", choices=SCOPES)
    for command in (submit, quick_wait, evaluate):
        command.add_argument("--wait-for", type=_seconds, metavar="SECONDS",
                             help="Block for up to SECONDS after enqueueing or looking up a job")
    wait_parser = commands.add_parser("wait", description="Wait for this session's scoring jobs together")
    wait_parser.add_argument("jobs", nargs="+", metavar="JOB")
    wait_parser.add_argument("--timeout", type=_seconds, default=JOB_WAIT_SECONDS, metavar="SECONDS",
                             help="Shared deadline for all jobs (default %(default)s seconds)")
    library = commands.add_parser("library")
    library.add_argument("--top", type=int)
    library.add_argument("--scope", choices=SCOPES, help="team: the whole team's library (organization templates)")
    commands.add_parser("board").add_argument("--scope", choices=SCOPES)
    ledger = commands.add_parser("ledger")
    ledger.add_argument("--family")
    ledger.add_argument("--verdict", choices=("supported", "failed"))
    ledger.add_argument("--query", help="Text to find in names and hypotheses")
    ledger.add_argument("--top", type=int)
    ledger.add_argument("--card", help="Records of one hypothesis card (lead team)")
    ledger.add_argument("--scope", choices=SCOPES)
    commands.add_parser("budget").add_argument(
        "--draw", action="store_true", default=None,
        help="Ask for your round's budget back as it was before the allocator's move (organization templates)")
    post_parser = commands.add_parser("post")
    post_parser.add_argument("text")
    post_parser.add_argument("--kind", choices=("finding", "dead_end", "idea"),
                             help="finding, dead_end or idea (needed where the design has a board)")
    post_parser.add_argument("--to", help="team, or a kind of group you belong to (organization templates)")
    commands.add_parser("assign").add_argument("assignments", type=json.loads)
    commands.add_parser("propose").add_argument("file", type=Path, help='JSON file: {"cards": [...]}')
    commands.add_parser("reflect").add_argument("file", type=Path,
                                                help='JSON file: {"summary": ..., "cards": {id: {...}}}')
    commands.add_parser("cards")
    commands.add_parser("review").add_argument("file", type=Path, help='JSON file: {"reviews": {...}, "veto": [...]}')
    commands.add_parser("vote").add_argument(
        "file", type=Path, help='JSON file: {"votes": {id: {"vote", "reason"}}}. '
        f'Each reason must be 1 to {NOTE_CHARS} characters after trimming whitespace.')
    commands.add_parser("direct").add_argument("file", type=Path, help='JSON file: {"all": TEXT} or {"seats": {...}}')
    commands.add_parser("allocate").add_argument("file", type=Path, help='JSON file: {"moves": {group: tokens}}')
    commands.add_parser("handover").add_argument(
        "file", type=Path, help='JSON file: {"ideas": [...]}, {"results": {id: {"result", "note"}}}, '
        '{"back": {id: why}} or, for rolling code seats, '
        '{"stopped": {id: {"jobs": [primary, fallback], "reason": why}}} using two qr-quick --item checks. '
        f'Each idea note may contain up to {NOTE_CHARS} characters. Each result note and reason must be '
        f'1 to {NOTE_CHARS} characters after trimming whitespace.')
    _toolbox_parser(commands.add_parser("toolbox", prog="qr-toolbox", description="Shared developer tools"))
    close = commands.add_parser("close")
    close.add_argument("card")
    close.add_argument("--test", help="The test to close (lead team v2: tests close one by one, in order)")
    close.add_argument("--outcome", required=True, choices=("works", "fails", "infeasible"))
    close.add_argument("--reason", required=True)
    select = commands.add_parser("select")
    select.add_argument("ids", nargs="*")
    select.add_argument("--scope", choices=SCOPES)
    # Options of organization templates are sent only when given, so every other design gets the
    # requests it always got.
    args = {key: value for key, value in vars(parser.parse_args(argv)).items()
            if value is not None or key not in ORG_OPTIONS}
    action = args.pop("action")
    if action == "toolbox":
        return _toolbox(args, request)
    if action == "wait":
        return _wait_jobs(args["jobs"], request, args["timeout"])
    wait_for = args.pop("wait_for", None)
    wait = args.pop("wait", False)
    if action in {"submit", "quick"}:
        source = args.pop("file")
        if source.stat().st_size > 64 * 1024:
            raise ValueError("Factor source exceeds 64 KiB")
        args["source"] = source.read_text()
    if action in {"propose", "reflect", "review", "vote", "direct", "allocate", "handover"}:
        path = args.pop("file")
        if path.stat().st_size > 64 * 1024:
            raise ValueError("The file exceeds 64 KiB")
        content = json.loads(path.read_text())
        if not isinstance(content, dict):
            raise ValueError("The file must hold one JSON object")
        args.update(content)
    if action == "evaluate" and args.get("job"):
        if args["ids"] or args["folds"] is not None:
            raise ValueError("--job queries a job without factor IDs or fold options")
        action, args = "job", {"job": args["job"]}
    if not wait and wait_for is None:
        return request(action, args)
    # Keep the short default for shells with a 120 s command limit. A longer wait is opt-in.
    result = args if action == "job" else request(action, args)
    job_id = result["job"]
    batch = _wait_jobs([job_id], request, wait_for or WAIT_SECONDS)
    result = {**result, **batch["jobs"][job_id]}
    if batch["timed_out"]:
        result["note"] = f"Still queued or running. Use qr-wait {job_id} in this session to resume waiting."
        if wait_for is not None:
            result["timed_out"] = True
    return result


def serialize_result(result, *, compact=False):
    """Format a CLI result without changing its fields or the broker protocol."""
    if compact:
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(result, ensure_ascii=False, indent=2)


def main():
    action = Path(sys.argv[0]).name.removeprefix("qr-")
    argv = sys.argv[1:] if action in {"tools.py", "tool"} else [action, *sys.argv[1:]]
    try:
        endpoint, token = os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"]
        result = run_tool(argv, lambda operation, data: post(endpoint, token, operation, data))
        print(serialize_result(result, compact=os.environ.get("QR_COMPACT_JSON") == "1"))
        if result.get("timed_out"):
            return 124
        return 1 if result.get("status") == "failed" else 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"qr tool: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
