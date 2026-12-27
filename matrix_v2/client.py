"""File one researcher's current Matrix report over the session's private FIFO."""
import argparse
import json
import os
from pathlib import Path
import stat
import sys

from orchestrator.local_broker import post


MAX_BYTES = 8192


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate report field")
    return obj


def read_report(name):
    if name not in ("REPORT-1.json", "REPORT-2.json"):
        raise ValueError("Use REPORT-1.json or REPORT-2.json in your work directory")
    # Check the opened descriptor. A substituted symlink or FIFO must never be followed or awaited.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular report file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Report exceeds {MAX_BYTES} bytes")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if (not isinstance(data, dict) or type(data.get("round")) is not int
            or name != f"REPORT-{data['round']}.json"):
        raise ValueError("Report round must match the file name")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-report", description=__doc__)
    parser.add_argument("file", help="REPORT-1.json or REPORT-2.json for this round")
    args = parser.parse_args(argv)
    try:
        endpoint = os.environ["QR_BROKER_URL"]
        if not endpoint.startswith("fifo:///") or Path(endpoint.removeprefix("fifo://")).parent.resolve() != Path.cwd():
            raise ValueError("Run qr-report from the seat's work directory")
        reply = post(endpoint, os.environ["QR_TOKEN"], "research_report", read_report(args.file))
        print(json.dumps(reply, ensure_ascii=False))
        return 0
    except (KeyError, OSError, ValueError, EOFError, RecursionError) as exc:
        print(f"qr-report: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
