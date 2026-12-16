"""Thin command-line clients for the broker. The fake adapter uses these parsers too."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


WAIT_SECONDS, POLL_SECONDS = 90, 1.0


def install_tools(directory):
    """Give subprocesses the broker commands even when run directly from a checkout."""
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    python = shlex.quote(sys.executable)
    for action in ("submit", "evaluate", "quick", "library", "board", "post", "assign", "select", "budget",
                   "ledger", "propose", "reflect", "cards", "close", "review"):
        tool = directory / f"qr-{action}"
        tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} -m orchestrator.tools {action} "$@"\n')
        tool.chmod(0o700)
    # The harness Python with numpy, pandas and `qrbase.research` (a development-data helper) for
    # the agent's own analysis scripts. It reads only QR_DEV_STORE.
    tool = directory / "qr-python"
    tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} "$@"\n')
    tool.chmod(0o700)


def post(endpoint, token, action, data):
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
    quick = commands.add_parser("quick")
    quick.add_argument("file", type=Path)
    quick.add_argument("--days", type=int)
    quick.add_argument("--no-wait", dest="wait", action="store_false")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("ids", nargs="*")
    evaluate.add_argument("--folds", type=json.loads)
    evaluate.add_argument("--job")
    evaluate.add_argument("--wait", action="store_true")
    library = commands.add_parser("library")
    library.add_argument("--top", type=int)
    commands.add_parser("board")
    ledger = commands.add_parser("ledger")
    ledger.add_argument("--family")
    ledger.add_argument("--verdict", choices=("supported", "failed"))
    ledger.add_argument("--query", help="Text to find in names and hypotheses")
    ledger.add_argument("--top", type=int)
    ledger.add_argument("--card", help="Records of one hypothesis card (lead team)")
    commands.add_parser("budget")
    post_parser = commands.add_parser("post")
    post_parser.add_argument("text")
    post_parser.add_argument("--kind", choices=("finding", "dead_end", "idea"),
                             help="finding, dead_end or idea (needed where the design has a board)")
    commands.add_parser("assign").add_argument("assignments", type=json.loads)
    commands.add_parser("propose").add_argument("file", type=Path, help='JSON file: {"cards": [...]}')
    commands.add_parser("reflect").add_argument("file", type=Path,
                                                help='JSON file: {"summary": ..., "cards": {id: {...}}}')
    commands.add_parser("cards")
    commands.add_parser("review").add_argument("file", type=Path, help='JSON file: {"reviews": {...}, "veto": [...]}')
    close = commands.add_parser("close")
    close.add_argument("card")
    close.add_argument("--test", help="The test to close (lead team v2: tests close one by one, in order)")
    close.add_argument("--outcome", required=True, choices=("works", "fails", "infeasible"))
    close.add_argument("--reason", required=True)
    commands.add_parser("select").add_argument("ids", nargs="*")
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    wait = args.pop("wait", False)
    if action in {"submit", "quick"}:
        source = args.pop("file")
        if source.stat().st_size > 64 * 1024:
            raise ValueError("Factor source exceeds 64 KiB")
        args["source"] = source.read_text()
    if action in {"propose", "reflect", "review"}:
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
    result = request(action, args)
    if not wait:
        return result
    # Return before agent CLIs give up on a shell command (Claude Code's Bash tool: 120 s), so a
    # long queue never leaves a command hanging in the background. Waiting again is cheap.
    job_id = args["job"] if action == "job" else result["job"]
    deadline = time.monotonic() + WAIT_SECONDS
    pause = 0.1
    while True:
        state = request("job", {"job": job_id})
        if state["status"] != "pending":
            return {**result, **state, "job": job_id}
        if time.monotonic() >= deadline:
            return {**result, **state, "job": job_id,
                    "note": f"Still queued or running. Check again with qr-evaluate --job {job_id} --wait, "
                            "or do other work meanwhile."}
        time.sleep(pause)
        pause = min(POLL_SECONDS, pause * 1.5)


def main():
    action = Path(sys.argv[0]).name.removeprefix("qr-")
    argv = sys.argv[1:] if action in {"tools.py", "tool"} else [action, *sys.argv[1:]]
    try:
        endpoint, token = os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"]
        result = run_tool(argv, lambda operation, data: post(endpoint, token, operation, data))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("status") == "failed" else 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"qr tool: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
