"""Send a single report, review or invited seminar over the seat's own broker channel."""
import argparse
import json
import os
from pathlib import Path
import sys

from orchestrator.local_broker import post


MAX_MESSAGE = 64 * 1024


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Repeated JSON field")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-lab", description=__doc__)
    parser.add_argument("file", help="Meeting JSON file, or - for standard input")
    args = parser.parse_args(argv)
    try:
        if args.file == "-":
            raw = sys.stdin.read(MAX_MESSAGE + 1)
        else:
            with Path(args.file).open(encoding="utf-8") as stream:
                raw = stream.read(MAX_MESSAGE + 1)
        if len(raw) > MAX_MESSAGE:
            raise ValueError("Meeting message too large")
        data = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise ValueError("Expected a meeting object")
        reply = post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], "lab_meeting", data)
        print(json.dumps(reply, ensure_ascii=False))
        return 0
    except (OSError, KeyError, ValueError, EOFError, RecursionError) as exc:
        print(f"qr-lab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
