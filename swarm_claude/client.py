"""Seat-side `qr-swarm` and `qr-research` for a Claude seat.

The Swarm's own clients accept only the private pipe of a Codex seat. A Claude seat reaches the
same broker over loopback HTTP, the one connection its sandbox leaves open besides the model API.
Commands, arguments, broker actions and output are the Swarm's own; only the transport differs
(`orchestrator.tools.post` serves both). `tests/test_swarm_claude.py` holds the two in step.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from orchestrator import tools
from research_runtime.client import DECISIONS, EVIDENCE, REASONS


def install(directory):
    """Replace the pipe-only launchers in a trial's private tools directory."""
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    python = shlex.quote(sys.executable)
    for name in COMMANDS:
        launcher = Path(directory) / f"qr-{name}"
        launcher.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} -B -P -m swarm_claude.client {name} "$@"\n')
        launcher.chmod(0o700)


def swarm(argv):
    parser = argparse.ArgumentParser(prog="qr-swarm", allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    spawn = commands.add_parser("spawn", help="Invite one new teammate via the shared scheduler")
    spawn.add_argument("text", help="Invitation of up to 1000 characters")
    spawn.add_argument("--key", help="Use a distinct key for each identical invitation")
    commands.add_parser("peers", help="See active members, work queue, funds and unread count")
    send = commands.add_parser("send", help="Send a message to a teammate or all current peers")
    send.add_argument("to", help="A member ID such as r02, or all")
    send.add_argument("text", help="Up to 1000 characters")
    inbox = commands.add_parser("inbox", help="Read waiting messages or recover a page")
    inbox.add_argument("--after", type=int, help="Include previously delivered messages after this ID")
    commands.add_parser("rest", help="Rest after this session until a direct message or the next round")
    data = {k: v for k, v in vars(parser.parse_args(argv)).items() if v is not None}
    return data.pop("action"), data, lambda reply: tools.serialize_result(
        reply, compact=os.environ.get("QR_COMPACT_JSON") == "1")


def research(argv):
    parser = argparse.ArgumentParser(prog="qr-research")
    commands = parser.add_subparsers(dest="action", required=True)
    skip = commands.add_parser("skip", help="Record why a published helper did not fit")
    skip.add_argument("name")
    skip.add_argument("reason", choices=REASONS)
    checkpoint = commands.add_parser("checkpoint", help="Record a decision after a progress reminder")
    checkpoint.add_argument("evidence", choices=EVIDENCE)
    checkpoint.add_argument("decision", choices=DECISIONS)
    data = vars(parser.parse_args(argv))
    return data.pop("action"), data, json.dumps


COMMANDS = {"swarm": swarm, "research": research}


def main(argv=None):
    name, *argv = sys.argv[1:] if argv is None else argv
    action, data, show = COMMANDS[name](argv)
    try:
        reply = tools.post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], f"{name}_{action}", data)
        print(show(reply))
        return 0
    except (KeyError, ValueError, OSError, EOFError) as exc:
        print(f"qr-{name}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
