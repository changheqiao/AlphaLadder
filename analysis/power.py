"""Estimate detectable mean differences from paired development scores."""
import argparse
import json
from pathlib import Path

from qrbase.stats import minimum_detectable_effect


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-power")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    left, right = [json.loads(path.read_text())["cv"]["daily"] for path in (args.left, args.right)]
    if [day["date"] for day in left] != [day["date"] for day in right]:
        parser.error("Both trials must have the same validation sessions")
    print(minimum_detectable_effect([a["pnl_bps"] - b["pnl_bps"] for a, b in zip(left, right)]))


if __name__ == "__main__":
    main()
