"""Opt-in local scoring clients. Only the existing broker admits and scores work."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

from orchestrator import tools


MAX_ROWS = 32
MAX_BYTES = 256 * 1024
# run_tool validates each action's arguments. Reject abbreviations and options that
# would give a batch row its own wait or turn it into a lookup.
OPTIONS = {
    "quick": {"--days", "--item"},
    "evaluate": {"--folds", "--scope"},
    "submit": {"--name", "--why", "--builds-on", "--hypothesis", "--family", "--card", "--test",
               "--scope", "--skip-gate", "--directive", "--item"},
}


def install_batch_tools(directory):
    """Install after install_tools, only in an opt-in run's private tools directory."""
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    python = shlex.quote(sys.executable)
    for action in ("batch", *OPTIONS):
        tool = directory / f"qr-{action}"
        tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} -m orchestrator.batch_tools {action} "$@"\n')
        tool.chmod(0o700)


def _prepare(words):
    if (not isinstance(words, list) or not words or not all(isinstance(word, str) for word in words)
            or words[0] not in OPTIONS):
        raise ValueError("Expected an array of CLI words starting with quick, submit or evaluate")
    action = words[0]
    for word in words[1:]:
        if word.startswith("-") and word.partition("=")[0] not in OPTIONS[action]:
            raise ValueError(f"Unsupported batch option: {word}")
    # Parse and snapshot sources for the entire batch before sending any request.
    argv = ["quick", "--no-wait", *words[1:]] if action == "quick" else words
    try:
        operation, data = tools.run_tool(argv, lambda op, payload: (op, payload))
    except SystemExit as exc:
        raise ValueError(f"Invalid qr-{action} arguments") from exc
    if operation == "evaluate" and not data["ids"]:
        raise ValueError("Expected at least one factor ID")
    return operation, data


def _available(request):
    state = request("capacity", {})
    if (not isinstance(state, dict) or type(state.get("available")) is not int or state["available"] < 0
            or type(state.get("paused")) is not bool or type(state.get("blocked")) is not bool):
        raise ValueError("Invalid scoring capacity response")
    if state["blocked"]:
        raise ValueError("Scoring blocked for this seat. Check the workspace before trying again.")
    return state["available"] > 0 and not state["paused"]


def _capacity_race(message):
    # Only Broker._admit issues these explicit pre-admission refusals. In
    # particular, a template rejection, an arbitrary "busy" or a lost reply
    # does not establish that it is safe to send the same request again.
    return (message.startswith(("busy: you already have ", "busy: the scoring queue is full.",
                                "busy: scoring is paused ("))
            and message.endswith("this refusal is not counted as a try"))


def _score(calls, request, timeout, parallel):
    """Overlap scoring at the broker, always using the session transport serially."""
    deadline = time.monotonic() + timeout
    rows = [{"status": "not_started"} for _ in calls]
    active = {}
    cursor = 0
    pause = 0.1
    error = None
    try:
        while cursor < len(calls) or active:
            while cursor < len(calls) and len(active) < parallel and time.monotonic() < deadline:
                if not _available(request) or time.monotonic() >= deadline:
                    break
                action, data = calls[cursor]
                try:
                    receipt = request(action, data)
                    if not isinstance(receipt, dict) or not isinstance(receipt.get("job"), str) or not receipt["job"]:
                        raise OSError("Missing scoring job ID")
                except (ValueError, OSError, KeyError) as exc:
                    if isinstance(exc, ValueError) and _capacity_race(str(exc)):
                        break
                    rows[cursor] = {"status": "failed", "error": str(exc)}
                    cursor += 1
                    if (not isinstance(exc, ValueError) or isinstance(exc, json.JSONDecodeError)
                            or str(exc).startswith("Local broker response")):
                        raise OSError("Admission uncertain. Do not resubmit automatically.") from exc
                    continue
                rows[cursor] = {**receipt, "status": "pending"}
                active[cursor] = receipt
                cursor += 1

            completed = False
            for index, receipt in list(active.items()):
                if time.monotonic() >= deadline:
                    break
                state = request("job", {"job": receipt["job"]})
                if not isinstance(state, dict) or state.get("status") not in ("pending", "done", "failed"):
                    raise ValueError(f"Unexpected job status for {receipt['job']}")
                rows[index] = {**state, **receipt}
                if state["status"] != "pending":
                    del active[index]
                    completed = True
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (cursor == len(calls) and not active):
                break
            if completed and cursor < len(calls):
                pause = 0.1
                continue
            time.sleep(min(pause, remaining))
            pause = min(tools.POLL_SECONDS, pause * 1.5)
    except (ValueError, OSError, KeyError) as exc:
        # A broken channel must not erase the receipts from earlier requests.
        error = str(exc)

    pending = [receipt["job"] for receipt in active.values()]
    not_started = list(range(cursor, len(calls)))
    timed_out = error is None and bool(pending or not_started)
    failed = error is not None or any(row["status"] == "failed" for row in rows)
    # Print recovery information before potentially large results. The foreground
    # shell captures a prefix of stdout unless the caller redirects it to a file.
    result = {"status": "pending" if timed_out else "failed" if failed else "done",
              "pending": pending, "not_started": not_started, "timed_out": timed_out}
    if error is not None:
        result["error"] = error
    result["rows"] = rows
    return result


def run_batch(argv, request):
    parser = argparse.ArgumentParser(prog="qr-batch", allow_abbrev=False)
    parser.add_argument("file", type=Path, help=f"JSON array of 1 to {MAX_ROWS} quick/submit/evaluate argument arrays")
    parser.add_argument("--timeout", type=tools._seconds, default=tools.JOB_WAIT_SECONDS,
                        help="Shared seconds for admission and scoring (default %(default)s)")
    parser.add_argument("--parallel", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    if not args.file.is_file() or args.file.stat().st_size > MAX_BYTES:
        raise ValueError("Expected a regular JSON file of at most 256 KiB")
    rows = json.loads(args.file.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"Expected 1 to {MAX_ROWS} rows")
    calls = []
    for index, words in enumerate(rows):
        try:
            calls.append(_prepare(words))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Row {index}: {exc}") from exc
    return _score(calls, request, args.timeout, args.parallel)


def run_scoring_tool(argv, request):
    """Keep async commands and existing job lookups on the original client."""
    action = argv[0]
    if action not in OPTIONS:
        raise ValueError("Expected quick, submit or evaluate")
    flags = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    flags.add_argument("--wait-for", type=tools._seconds)
    flags.add_argument("--wait", action="store_true")
    flags.add_argument("--no-wait", action="store_true")
    flags.add_argument("--job")
    opts, _ = flags.parse_known_args(argv[1:])
    if (opts.job is not None or opts.no_wait
            or (action != "quick" and opts.wait_for is None and not opts.wait)):
        return tools.run_tool(argv, request)

    # Let the original client validate even combinations of wait flags, read
    # the source, and assemble the exact broker payload. Take over at admission.
    class Prepared(Exception):
        pass

    def prepare(operation, data):
        raise Prepared(operation, data)

    try:
        return tools.run_tool(argv, prepare)
    except Prepared as call:
        if call.args[0] == "job":
            return tools.run_tool(argv, request)
        # Foreground commands have a 900 s outer deadline. A 90 s shell timeout can
        # elapse before scoring even starts on a busy team.
        batch = _score([call.args], request, opts.wait_for or tools.JOB_WAIT_SECONDS, 1)
    result = batch["rows"][0]
    if "error" in batch:
        detail = f" {result['error']}" if "error" in result else ""
        result = {**result, "status": "failed", "error": batch["error"] + detail}
    if result["status"] == "failed" and "job" not in result:
        # Preserve qr-tool's rejection contract, including the reason on stderr.
        raise ValueError(result["error"])
    if batch["timed_out"]:
        result["timed_out"] = True
        result["note"] = "No job was admitted before the deadline."
    if batch["pending"]:
        result["note"] = f"Use qr-wait {result['job']} in this session to resume waiting."
    return result


def main():
    action, *argv = sys.argv[1:]
    try:
        endpoint, token = os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"]

        def request(operation, data):
            return tools.post(endpoint, token, operation, data)

        result = run_batch(argv, request) if action == "batch" else run_scoring_tool([action, *argv], request)
        if action == "batch" or os.environ.get("QR_COMPACT_JSON") == "1":
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("timed_out"):
            return 124
        return 1 if result.get("status") == "failed" else 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"qr tool: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
