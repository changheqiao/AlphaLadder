"""Read one handoff with the calling seat's current permissions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from orchestrator.local_broker import post


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-context")
    parser.add_argument("key", help="Assigned ID or your own earlier idea ID")
    parser.add_argument("--source", type=Path, help="Save assigned source to a new local .py file")
    args = parser.parse_args(argv)
    try:
        target = args.source
        if target and (target.suffix != ".py" or target.parent.resolve() != Path.cwd().resolve()):
            raise ValueError("Use a new .py file in the current directory")
        row = post(os.environ["QR_BROKER_URL"], os.environ["QR_TOKEN"], "context",
                   {"key": args.key, "source": bool(target)})
        if target:
            source = row.pop("source").encode()
            if hashlib.sha256(source).hexdigest() != args.key:
                raise ValueError("Source digest does not match this factor")
            with target.open("xb") as handle:
                handle.write(source)
            row["saved"] = target.name
        print(json.dumps(row, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, EOFError) as exc:
        print(f"qr-context: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
