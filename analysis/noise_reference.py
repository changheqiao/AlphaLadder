"""Measure development selection inflation with seeded noise factors and the shared CV."""
import argparse
from pathlib import Path

from orchestrator.cli import load_engine
from qrbase.artifacts import write_json


def best_noise(evaluator, *, attempts=2000, seed=0):
    best = float("-inf")
    result = []
    for attempt in range(1, attempts + 1):
        source = f'''import numpy as np
def factor(day):
    rng = np.random.default_rng([{seed}, {attempt}, int(day.date.replace("-", ""))])
    tickers = day.universe()
    return dict(zip(tickers, rng.standard_normal(len(tickers))))
'''
        score = evaluator.evaluate([source])["pnl_bps"]
        best = max(best, score)
        result.append({"attempts": attempt, "pnl_bps": best})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-noise")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--attempts", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.attempts <= 0 or args.seed < 0:
        parser.error("attempts must be positive and seed must be nonnegative")
    evaluator = load_engine(args.data, args.output.parent, args.model)
    write_json(args.output, best_noise(evaluator, attempts=args.attempts, seed=args.seed))


if __name__ == "__main__":
    main()
