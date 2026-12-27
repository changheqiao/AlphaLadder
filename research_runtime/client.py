"""Local acknowledgements for research sessions. No free-form notes or data."""
import argparse
import json
import os
import sys

from orchestrator.local_broker import post

STATS = ("rank", "residual", "trailing_mean", "weighted_mean")
REASONS = ("already_local", "poor_fit", "setup_cost", "unsafe")
EVIDENCE = ("negative", "inconclusive", "promising", "blocked")
DECISIONS = ("continue", "pivot", "stop")


def _send(action, data):
    return post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], action, data)


def report_stats(called):
    """One best-effort receipt at interpreter exit, without arguments or results."""
    names = sorted(set(STATS).intersection(called))
    if names and os.environ.get("QR_BROKER_URL", "").startswith("fifo:///"):
        try:
            _send("stats_called", {"names": names})
        except (OSError, ValueError, KeyError, EOFError):
            # Never change the command's exit code or put diagnostics in its data.
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-research")
    commands = parser.add_subparsers(dest="action", required=True)
    skip = commands.add_parser("skip", help="Record why a published helper did not fit")
    skip.add_argument("name")
    skip.add_argument("reason", choices=REASONS)
    checkpoint = commands.add_parser("checkpoint", help="Record a decision after a progress reminder")
    checkpoint.add_argument("evidence", choices=EVIDENCE)
    checkpoint.add_argument("decision", choices=DECISIONS)
    data = vars(parser.parse_args(argv))
    try:
        action = data.pop("action")
        print(json.dumps(_send("research_" + action, data)))
        return 0
    except (OSError, ValueError, KeyError, EOFError) as exc:
        print(f"qr-research: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
