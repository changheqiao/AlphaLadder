"""Selection-rule sensitivity of the finished E3 cells, on development CV (no agent runs).

    python -m analysis.selection_sensitivity --data DEV --runs runs \
        --output selection.json [--workers 6] [--starts 5]

Writes the JSON and a Markdown table next to it. Every rule works on the cell's recorded team pool
(accepted factors, near-copies dropped, cap 48) except `nominations`, recorded at selection time:

- as run: greedy forward selection from the best single factor (analysis.pool_diagnostic.select_pool),
  re-derived here and checked against the recorded final set;
- nominations: the same greedy over the nominated factors only;
- multi-start: the same greedy from each of the `starts` best single factors, keeping the best end
  point; the spread over starts is the path dependence;
- top-5, top-10, top-32: the k best factors by single-factor CV, no search (32 is the most a factor
  set can hold, so top-32 is the whole pool when the pool has 32 or fewer, like DESIGN.md's union-32).

Every rule selects on the same development CV it is scored on, so all of these are in-sample.
Scores the trials already computed come from the shared cache under `runs/cache`.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.cells import cells
from orchestrator.cli import load_engine
from orchestrator.jobs import EvaluationWorkers
from qrbase.artifacts import write_json

RULES = ("as_run", "nominations", "multi_start", "top_5", "top_10", "top_32")
MAX_SET = 32          # qrbase.cv refuses larger factor sets


def greedy(evaluate_many, sources, single, start=None, limit=32):
    """select_pool's greedy step, optionally from a forced first factor. Returns (set, CV)."""
    remaining = sorted(sources)
    chosen, best = [], float("-inf")
    if start is not None:
        chosen, best = [start], single[start]
        remaining.remove(start)
    while remaining and len(chosen) < limit:
        scores = evaluate_many([[sources[key] for key in [*chosen, candidate]] for candidate in remaining])
        score, winner = max(((result["pnl_bps"], candidate) for result, candidate in zip(scores, remaining)),
                            key=lambda pair: pair[0])
        if score <= best:
            break
        chosen.append(winner)
        remaining.remove(winner)
        best = score
    return chosen, best


def cell_rules(cell, evaluate_many, starts):
    summary, trial = cell["summary"], cell["trial"]
    selection = summary["selection"]
    pool = selection["team_pool"]["factor_ids"]
    sources = {key: (trial / "factors" / f"{key}.py").read_text() for key in pool}
    single = {key: result["pnl_bps"] for key, result in
              zip(pool, evaluate_many([[sources[key]] for key in pool]))}
    ranked = sorted(pool, key=lambda key: (-single[key], key))
    as_run, as_run_cv = greedy(evaluate_many, sources, single)
    paths = [(as_run, as_run_cv)] + [greedy(evaluate_many, sources, single, start=key)
                                     for key in ranked[1:starts]]
    best = max(range(len(paths)), key=lambda index: paths[index][1])
    fixed = evaluate_many([[sources[key] for key in ranked[:5]], [sources[key] for key in ranked[:10]],
                           [sources[key] for key in ranked[:MAX_SET]]])
    nomination = selection["nomination_greedy"]
    return {
        "id": cell["id"], "n": cell["n"], "design": cell["design"], "seed": cell["seed"], "pool": len(pool),
        "as_run": {"cv": summary["cv"]["pnl_bps"], "size": len(summary["final_set"]),
                   "reproduced": as_run == summary["final_set"] and abs(as_run_cv - summary["cv"]["pnl_bps"]) < 1e-9},
        "nominations": {"cv": nomination["cv_pnl_bps"], "size": len(nomination["factor_ids"])},
        "multi_start": {"cv": paths[best][1], "size": len(paths[best][0]), "best_start_rank": best + 1,
                        "cv_by_start": [cv for _, cv in paths],
                        "range": max(cv for _, cv in paths) - min(cv for _, cv in paths)},
        "top_5": {"cv": fixed[0]["pnl_bps"], "size": min(5, len(pool))},
        "top_10": {"cv": fixed[1]["pnl_bps"], "size": min(10, len(pool))},
        "top_32": {"cv": fixed[2]["pnl_bps"], "size": min(MAX_SET, len(pool))},
    }


def aggregate(rows):
    def means(key):
        grouped = defaultdict(lambda: defaultdict(list))
        for row in rows:
            for rule in RULES:
                grouped[row[key]][rule].append(row[rule]["cv"])
        return {str(value): {rule: float(np.mean(scores)) for rule, scores in by_rule.items()}
                for value, by_rule in sorted(grouped.items())}

    by_n, by_design = means("n"), means("design")
    order = {rule: {"N": sorted(by_n, key=lambda value: -by_n[value][rule]),
                    "design": sorted(by_design, key=lambda value: -by_design[value][rule])} for rule in RULES}
    against = {}
    for rule in RULES[1:]:
        differences = [row[rule]["cv"] - row["as_run"]["cv"] for row in rows]
        against[rule] = {"mean": float(np.mean(differences)), "min": float(min(differences)),
                         "max": float(max(differences)),
                         "cells_below_as_run": sum(value < -1e-9 for value in differences),
                         "cells_equal": sum(abs(value) <= 1e-9 for value in differences)}
    return {"by_n": by_n, "by_design": by_design, "order_best_first": order, "minus_as_run": against,
            "as_run_reproduced": sum(row["as_run"]["reproduced"] for row in rows),
            "multi_start_range": {"mean": float(np.mean([row["multi_start"]["range"] for row in rows])),
                                  "max": float(max(row["multi_start"]["range"] for row in rows))}}


def markdown(result):
    summary = result["aggregate"]
    lines = ["# Selection-rule sensitivity of the E3 cells (development CV, in-sample)", "",
             "Generated by `python -m analysis.selection_sensitivity`; rules are defined in the script's docstring.",
             f"As-run sets re-derived exactly: {summary['as_run_reproduced']} of {len(result['cells'])}. "
             f"Multi-start uses the {result['starts']} best single factors as first picks.", "",
             "| Group | " + " | ".join(RULES) + " |", "|---|" + "---|" * len(RULES)]
    for label, table in (("N", summary["by_n"]), ("design", summary["by_design"])):
        for value, row in table.items():
            lines.append(f"| {label} {value} | " + " | ".join(f"{row[rule]:.2f}" for rule in RULES) + " |")
    lines += ["", "| Rule | N order (best first) | design order (best first) |", "|---|---|---|"]
    for rule, order in summary["order_best_first"].items():
        lines.append(f"| {rule} | {' > '.join(order['N'])} | {' > '.join(order['design'])} |")
    lines += ["", "| Rule minus as run | mean | min | max | cells below | cells equal |", "|---|---|---|---|---|---|"]
    for rule, row in summary["minus_as_run"].items():
        lines.append(f"| {rule} | {row['mean']:+.2f} | {row['min']:+.2f} | {row['max']:+.2f} | "
                     f"{row['cells_below_as_run']} | {row['cells_equal']} |")
    lines += ["", f"Spread of the end point over greedy starts: mean {summary['multi_start_range']['mean']:.2f}, "
              f"max {summary['multi_start_range']['max']:.2f} bps/day.", "",
              "| Cell | N | design | pool | " + " | ".join(RULES) + " |", "|---|---|---|---|" + "---|" * len(RULES)]
    for row in result["cells"]:
        lines.append(f"| {row['id'].split('/')[-1]} | {row['n']} | {row['design']} | {row['pool']} | "
                     + " | ".join(f"{row[rule]['cv']:.2f} ({row[rule]['size']})" for rule in RULES) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-selection-sensitivity")
    parser.add_argument("--data", required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--starts", type=int, default=5)
    parser.add_argument("--limit", type=int, help="only the first cells, for a quick check")
    args = parser.parse_args(argv)
    chosen = [cell for cell in cells(args.runs) if cell["group"] == "E3"][:args.limit]
    evaluator = load_engine(args.data, args.runs)
    if {(cell["summary"]["data_id"], cell["summary"]["model_id"]) for cell in chosen} != {
            (evaluator.market.id, evaluator.model.id)}:
        parser.error("The store and fixed model must be the ones the cells used")
    workers = EvaluationWorkers(evaluator, args.workers)
    try:
        rows = []
        for cell in chosen:
            rows.append(cell_rules(cell, workers.evaluate_many, args.starts))
            write_json(args.output.with_suffix(".partial.json"), {"starts": args.starts, "cells": rows})
            print(f"{cell['id']}: " + ", ".join(f"{rule} {rows[-1][rule]['cv']:.2f}" for rule in RULES), flush=True)
    finally:
        workers.close()
    result = {"starts": args.starts, "cells": rows, "aggregate": aggregate(rows)}
    write_json(args.output, result)
    args.output.with_suffix(".partial.json").unlink(missing_ok=True)
    args.output.with_suffix(".md").write_text(markdown(result))
    print(args.output)


if __name__ == "__main__":
    main()
