"""Time the pieces whose cost sets protocol v3 options, on the real development store.

    python -m analysis.bench --data /path/to/qr-scale-data [--workers 6] [--sandbox]

Prints the time to compute one factor on every day (uncached), one CV of 1 and of 10 factors,
qr-quick on all days and on 60, and the greedy step it implies for a few pool caps. Run it on
the machine that runs the trials; a fresh cache directory keeps the timings cold.
"""
import argparse
from pathlib import Path
import tempfile
import time

from baselines.factors import TEN_FACTORS
from orchestrator.cli import load_engine


def timed(label, function):
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    print(f"{label:<44} {seconds:8.1f} s", flush=True)
    return seconds, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--workers", type=int, default=6, help="Factor workers in the planned runs")
    parser.add_argument("--sandbox", action="store_true", help="Run factors in the trial sandbox, as trials do")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="qr-bench-") as scratch:
        evaluator = load_engine(args.data, Path(scratch), sandbox=args.sandbox)
        print(f"{len(evaluator.data.days)} development days, {len(evaluator.data.tickers)} securities")
        sources = list(TEN_FACTORS.values())
        compute, _ = timed("factor values, every day, uncached", lambda: evaluator.values(sources[0]))
        one, _ = timed("CV of 1 factor (values cached)", lambda: evaluator.evaluate(sources[:1]))
        for source in sources[1:]:
            evaluator.values(source)
        ten, _ = timed("CV of 10 factors (values cached)", lambda: evaluator.evaluate(sources))
        timed("qr-quick, every day (values cached)", lambda: evaluator.quick(sources[0]))
        timed("qr-quick, 60 days, uncached", lambda: evaluator.quick(sources[1] + "\n# new code\n", 60))
        print("\nGreedy selection, about 8 steps, CV of growing sets in parallel over the workers:")
        per_fit = (one + ten) / 2
        for cap in (24, 48, 96):
            minutes = 8 * cap * per_fit / args.workers / 60
            print(f"  pool cap {cap:>3}: about {minutes:6.1f} min")
        print(f"\nA submit costs about {compute + one:.0f} s of one worker; qr-quick on all days about "
              f"{compute:.0f} s and makes the later submit's values free.")


if __name__ == "__main__":
    main()
