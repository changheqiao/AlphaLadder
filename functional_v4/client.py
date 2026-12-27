"""Save a compact research decision for the same proposer only."""
import argparse
import json
import os
import sys

from orchestrator.local_broker import post


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-path")
    parser.add_argument("decision", choices=("finish", "resume"))
    for field in ("finding", "avoid", "next"):
        parser.add_argument(field)
    args = parser.parse_args(argv)
    try:
        response = post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], "proposal_path", vars(args))
        print(json.dumps(response))
        return 0
    except (OSError, ValueError, EOFError, KeyError) as exc:
        print(f"qr-path: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
