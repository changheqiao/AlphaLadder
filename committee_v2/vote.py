"""Committee's qr-vote client. The broker owns the ranked queue and commits the ballot."""
import argparse
import os
from pathlib import Path
import shlex
import sys

from orchestrator import tools

MAX_BYTES = 64 * 1024


def install(directory):
    # Only replace this trial's temporary launcher. The seat cannot import the host package.
    project = shlex.quote(str(Path(__file__).resolve().parents[1]))
    executable = shlex.quote(sys.executable)
    tool = directory / "qr-vote"
    tool.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {executable} -B -P -m committee_v2.vote "$@"\n')
    tool.chmod(0o700)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-vote", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--round", type=int, metavar="N",
                      help="Validate and submit all votes from stdin, one RANK approve|reject REASON per line")
    mode.add_argument("file", nargs="?", help="Legacy JSON ballot keyed by factor ID")
    args = parser.parse_args(argv)

    def request(action, data):
        return tools.post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], action, data)

    try:
        if args.file is not None:
            receipt = tools.run_tool(["vote", args.file], request)
        else:
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Ballot exceeds 64 KiB")
            receipt = request("vote", {"round": args.round, "ranked_ballot": raw.decode("utf-8")})
            if receipt.get("accepted") is not True or receipt.get("left_in_queue") != []:
                raise ValueError("No complete ballot receipt")
        print(tools.serialize_result(receipt, compact=os.environ.get("QR_COMPACT_JSON") == "1"))
        return 0
    except (KeyError, ValueError, OSError, EOFError) as exc:
        print(f"qr-vote: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
