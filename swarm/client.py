"""Seat-side client for the self-organizing trial's authenticated local broker."""
import argparse
import os
from pathlib import Path
import shlex
import sys

from orchestrator import local_broker, tools


def install(directory):
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    python = shlex.quote(sys.executable)
    launcher = directory / "qr-swarm"
    launcher.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {python} -B -P -m swarm.client "$@"\n')
    launcher.chmod(0o700)


def main(argv=None):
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
    action = data.pop("action")
    try:
        endpoint = os.environ["QR_BROKER_URL"]
        if not endpoint.startswith("fifo:///"):
            raise ValueError("Use the session's private broker")
        reply = local_broker.post(endpoint, os.environ["QR_TOKEN"], "swarm_" + action, data)
        print(tools.serialize_result(reply, compact=os.environ.get("QR_COMPACT_JSON") == "1"))
        return 0
    except (KeyError, ValueError, OSError, EOFError) as exc:
        print(f"qr-swarm: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
