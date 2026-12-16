"""Hold-out power, scoring queues and agents' behaviour from finished cells (the 2026-11-27 review).

    python -m analysis.review_numbers --runs runs --output review-numbers.json \
        [--noise noise-reference.json]

Writes the JSON and a Markdown table next to it. No agent runs and no scoring: everything comes from
the cells' summaries and event logs.

Power is a best case. The hold-out is assumed to have the development days' volatility and
correlation, and each development difference is taken as fully real. A contrast's standard error
over D sessions is sqrt(sd^2 / D + s_b^2 * (1/n_left + 1/n_right)): sd is the daily SD of the
difference between the two arms' average daily PnL, s_b the between-cell SD within a condition.
The detectable effect is (z_0.975 + z_0.8) times it, as in qrbase.stats.minimum_detectable_effect.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from analysis.cells import cells, daily_pnl, events
from qrbase.artifacts import write_json

SEALED_DAYS = 64      # 2026-08-03 to 2026-10-30 (PROBLEM.md)
FORWARD_DAYS = 190    # the sealed days plus about six months of forward sessions
DAYS = (SEALED_DAYS, FORWARD_DAYS)
Z = NormalDist()
Z_TEST, Z_POWER = Z.inv_cdf(0.975), Z.inv_cdf(0.8)


def pooled_sd(groups):
    """Between-cell SD within conditions, pooled over conditions with two or more cells."""
    groups = [values for values in groups if len(values) > 1]
    df = sum(len(values) - 1 for values in groups)
    return math.sqrt(sum((len(values) - 1) * np.var(values, ddof=1) for values in groups) / df)


def contrast(left, right, between, days=DAYS):
    dates = sorted(set.intersection(*(set(cell["daily"]) for cell in left + right)))

    def average(arm):
        return np.array([[cell["daily"][date] for date in dates] for cell in arm]).mean(axis=0)

    sd = float(np.std(average(left) - average(right), ddof=1))
    effect = float(np.mean([cell["cv"] for cell in left]) - np.mean([cell["cv"] for cell in right]))
    result = {"cells": [len(left), len(right)], "dev_effect": effect, "daily_sd": sd, "by_days": {}}
    for count in days:
        se = math.sqrt(sd ** 2 / count + between ** 2 * (1 / len(left) + 1 / len(right)))
        result["by_days"][str(count)] = {
            "se": se, "mde": (Z_TEST + Z_POWER) * se, "power_if_real": Z.cdf(abs(effect) / se - Z_TEST),
            # Both variance terms shrink as 1/n, so equal arms of n cells need n * (se / target)^2.
            "cells_per_arm_for_80pct": math.ceil(len(left) * (se / (abs(effect) / (Z_TEST + Z_POWER))) ** 2)
            if effect else None,
        }
    return result


def level(arm, days=DAYS):
    dates = sorted(set.intersection(*(set(cell["daily"]) for cell in arm)))
    average = np.array([[cell["daily"][date] for date in dates] for cell in arm]).mean(axis=0)
    sd = float(np.std(average, ddof=1))
    return {"cells": len(arm), "dev_mean": float(average.mean()), "daily_sd": sd,
            "by_days": {str(count): {"se": sd / math.sqrt(count),
                                     "significant_at": Z_TEST * sd / math.sqrt(count)} for count in days}}


def spearman(x, y):
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = values.argsort()
        result = np.empty(len(values))
        result[order] = np.arange(len(values))
        for value in np.unique(values):          # average ranks for ties
            tied = values == value
            result[tied] = result[tied].mean()
        return result
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def load(runs):
    loaded = []
    for cell in cells(runs):
        summary = cell["summary"]
        if cell["group"] not in {"E1", "E3"} or not isinstance(summary.get("cv"), dict):
            continue
        nomination = (summary.get("selection") or {}).get("nomination_greedy") or {}
        loaded.append({**cell, "cv": summary["cv"]["pnl_bps"], "daily": daily_pnl(summary),
                       "nominations_cv": nomination.get("cv_pnl_bps")})
    return loaded


def power(e1, e3):
    def pick(arm, **match):
        return [cell for cell in arm if all(cell[key] == value for key, value in match.items())]

    between = {"E1": pooled_sd(_groups(e1, ("model", "n"))), "E3": pooled_sd(_groups(e3, ("n", "design")))}
    models = sorted({cell["model"] for cell in e1})
    gpt = next(model for model in models if model.startswith("gpt"))
    contrasts = {
        "E3 L0 - L1": contrast(pick(e3, design="L0"), pick(e3, design="L1"), between["E3"]),
        "E3 L0 - L2": contrast(pick(e3, design="L0"), pick(e3, design="L2"), between["E3"]),
        "E3 N2 - N1": contrast(pick(e3, n=2), pick(e3, n=1), between["E3"]),
        "E3 N4 - N1": contrast(pick(e3, n=4), pick(e3, n=1), between["E3"]),
        "E1 N4 - N1, three models": contrast(pick(e1, n=4), pick(e1, n=1), between["E1"]),
        "E1 N2 - N1, three models": contrast(pick(e1, n=2), pick(e1, n=1), between["E1"]),
    }
    for model in models:
        contrasts[f"E1 {model} N4 - N1"] = contrast(pick(e1, model=model, n=4), pick(e1, model=model, n=1),
                                                    between["E1"])
        contrasts[f"E1 {model} N8 - N4"] = contrast(pick(e1, model=model, n=8), pick(e1, model=model, n=4),
                                                    between["E1"])
        if model != gpt:
            contrasts[f"E1 N8 {model} - {gpt}"] = contrast(pick(e1, model=model, n=8), pick(e1, model=gpt, n=8),
                                                           between["E1"])
    contrasts[f"E3 N1 (one agent, 28.8M) - E1 {gpt} N16"] = contrast(
        pick(e3, n=1), pick(e1, model=gpt, n=16), max(between.values()))
    everything = level(e3)
    baseline = e3[0]["summary"]["baseline"]
    baseline_sd = baseline["cv_se_bps"] * math.sqrt(len(e3[0]["daily"]))
    floor = abs(baseline_sd - everything["daily_sd"])   # SD of the difference at correlation 1
    return {
        "method": __doc__.split("Power is a best case.")[1].strip(), "between_cell_sd": between,
        "contrasts": contrasts,
        "level": {"E3 all cells": everything, "E1 N=1": level(pick(e1, n=1))},
        "agents_vs_baseline": {
            "baseline_dev": baseline["cv_pnl_bps"], "baseline_daily_sd": baseline_sd,
            "dev_gap": everything["dev_mean"] - baseline["cv_pnl_bps"],
            "by_days": {str(count): {"se_at_least": floor / math.sqrt(count),
                                     "significant_only_above": Z_TEST * floor / math.sqrt(count)}
                        for count in DAYS}},
    }


def _groups(arm, keys):
    grouped = defaultdict(list)
    for cell in arm:
        grouped[tuple(cell[key] for key in keys)].append(cell["cv"])
    return list(grouped.values())


def queue_and_spend(e1, e3):
    rows = {}
    for cell in e1 + e3:
        summary, n = cell["summary"], cell["n"]
        waits, stops = [], Counter()
        for event in events(cell["trial"], "job_started", "session_ended"):
            if event["type"] == "job_started":
                waits.append((event.get("action"), event.get("queue_seconds") or 0.0))
            else:
                stops[event.get("status")] += 1
        key = f'{cell["group"]} {cell["model"]} N{n}'
        row = rows.setdefault(key, {"cells": 0, "cv": [], "tokens_per_agent": [], "evaluate_per_agent": [],
                                    "cell_mean_wait": [], "evaluate_waits": [], "all_waits": [], "stops": Counter()})
        row["cells"] += 1
        row["cv"].append(cell["cv"])
        row["tokens_per_agent"].append(summary["total_tokens"] / n)
        row["evaluate_per_agent"].append(summary["evaluate_calls"] / n)
        row["cell_mean_wait"].append(float(np.mean([wait for _, wait in waits])) if waits else 0.0)
        row["evaluate_waits"].extend(wait for action, wait in waits if action == "evaluate")
        row["all_waits"].extend(wait for _, wait in waits)
        row["stops"].update(stops)
    table = {}
    for key, row in sorted(rows.items()):
        sessions = sum(row["stops"].values())
        table[key] = {
            "cells": row["cells"], "dev_cv": float(np.mean(row["cv"])),
            "tokens_per_agent": float(np.mean(row["tokens_per_agent"])),
            "evaluate_per_agent": float(np.mean(row["evaluate_per_agent"])),
            # Per score: the mean over every job of the group (the 2026-11-27 figures).
            "queue_mean_s": float(np.mean(row["all_waits"])) if row["all_waits"] else 0.0,
            "queue_cell_mean_s": float(np.mean(row["cell_mean_wait"])),
            "queue_p90_s": float(np.quantile(row["all_waits"], 0.9)) if row["all_waits"] else 0.0,
            "evaluate_queue_mean_s": float(np.mean(row["evaluate_waits"])) if row["evaluate_waits"] else 0.0,
            "natural_stop_share": row["stops"]["ok"] / sessions if sessions else None,
            "session_status": dict(row["stops"]),
        }
    measures = {"evaluate_calls": [c["summary"]["evaluate_calls"] for c in e1],
                "distinct_factors": [c["summary"]["distinct_factors"] for c in e1],
                "total_tokens": [c["summary"]["total_tokens"] for c in e1],
                "final_set_size": [len(c["summary"]["final_set"]) for c in e1]}
    return table, {name: spearman([c["cv"] for c in e1], values) for name, values in measures.items()}


def behaviour(e3):
    by_design = defaultdict(lambda: defaultdict(list))
    rounds = defaultdict(Counter)
    for cell in e3:
        summary = cell["summary"]
        collaboration = summary.get("collaboration") or {}
        row = by_design[cell["design"]]
        row["submissions"].append(summary["submissions"])
        row["evaluate_calls"].append(summary["evaluate_calls"])
        row["builds_on_own"].append(collaboration.get("builds_on_own", 0))
        row["builds_on_teammate"].append(collaboration.get("builds_on_teammate", 0))
        if cell["n"] >= 2:       # cells that have teammates
            row["builds_on_own_n2plus"].append(collaboration.get("builds_on_own", 0))
            row["builds_on_teammate_n2plus"].append(collaboration.get("builds_on_teammate", 0))
        row["near_copies_skipped"].append(summary["selection"]["team_pool"]["near_copies_skipped"])
        for kind, count in (collaboration.get("board_posts") or {}).items():
            row[f"board_{kind}"].append(count)
        first = {}
        for event in events(cell["trial"], "submit"):
            rounds[event["round"]]["submissions"] += 1
            first.setdefault(event["factor_id"], event["round"])
        for key, number in first.items():
            rounds[number]["new_factors"] += 1
            rounds[number]["in_final_set"] += key in summary["final_set"]
    designs = {design: {name: {"mean": float(np.mean(values)), "total": int(np.sum(values))}
                        for name, values in sorted(row.items())} for design, row in sorted(by_design.items())}
    submissions = sum(row["submissions"] for row in rounds.values())
    finals = sum(row["in_final_set"] for row in rounds.values())
    by_round = {str(number): {**row, "share_of_submissions": row["submissions"] / submissions,
                              "share_of_final_sets": row["in_final_set"] / finals,
                              "hit_rate": row["in_final_set"] / row["new_factors"]}
                for number, row in sorted(rounds.items())}
    return {"by_design": designs, "by_round": by_round}


def noise_at_k(noise, loaded):
    """DESIGN.md 7.3: best of K noise factors at each cell's K (its evaluate calls and submissions)."""
    best = {row["attempts"]: row["pnl_bps"] for row in noise}
    rows = defaultdict(lambda: defaultdict(list))
    for cell in loaded:
        attempts = min(cell["summary"]["attempts"], max(best))
        row = rows[f'{cell["group"]} {cell["model"]} N{cell["n"]}']
        row["k"].append(cell["summary"]["attempts"])
        row["cv"].append(cell["cv"])
        row["noise"].append(best[attempts])
    return {key: {"cells": len(row["k"]), "median_k": float(np.median(row["k"])), "dev_cv": float(np.mean(row["cv"])),
                  "noise_at_k": float(np.mean(row["noise"])),
                  "dev_cv_minus_noise": float(np.mean(np.subtract(row["cv"], row["noise"])))}
            for key, row in sorted(rows.items())}


def markdown(result):
    lines = ["# Review numbers (development data only)", "",
             "Generated by `python -m analysis.review_numbers`; see the JSON for every field.", "",
             "## Best-case hold-out power", "",
             "| Contrast | cells | dev effect | power, 64 days | power, 190 days | detectable at 64 days |",
             "|---|---|---|---|---|---|"]
    for name, row in result["power"]["contrasts"].items():
        short, long = row["by_days"][str(SEALED_DAYS)], row["by_days"][str(FORWARD_DAYS)]
        lines.append(f"| {name} | {row['cells'][0]} v {row['cells'][1]} | {row['dev_effect']:+.2f} | "
                     f"{short['power_if_real']:.0%} | {long['power_if_real']:.0%} | {short['mde']:.2f} |")
    lines += ["", "| Level | cells | dev mean | significant above, 64 days | 190 days |", "|---|---|---|---|---|"]
    for name, row in result["power"]["level"].items():
        lines.append(f"| {name} | {row['cells']} | {row['dev_mean']:.2f} | "
                     f"{row['by_days'][str(SEALED_DAYS)]['significant_at']:.2f} | "
                     f"{row['by_days'][str(FORWARD_DAYS)]['significant_at']:.2f} |")
    gap = result["power"]["agents_vs_baseline"]
    lines += ["", f"Agents (all E3 cells) against the ten-factor baseline: development gap {gap['dev_gap']:.2f}; "
              f"even at correlation 1 the 64-day difference is significant only above "
              f"{gap['by_days'][str(SEALED_DAYS)]['significant_only_above']:.2f} "
              f"(baseline daily SD {gap['baseline_daily_sd']:.1f} bps).",
              f"Between-cell SD within a condition: E1 {result['power']['between_cell_sd']['E1']:.2f}, "
              f"E3 {result['power']['between_cell_sd']['E3']:.2f}.", "",
              "## Scoring queue, spend and stops", "",
              "| Cells | n | dev CV | tokens per agent | evaluate per agent | queue mean s | queue p90 s | natural stops |",
              "|---|---|---|---|---|---|---|---|"]
    for name, row in result["queue_and_spend"].items():
        stops = "" if row["natural_stop_share"] is None else f"{row['natural_stop_share']:.0%}"
        lines.append(f"| {name} | {row['cells']} | {row['dev_cv']:.2f} | {row['tokens_per_agent'] / 1e6:.2f}M | "
                     f"{row['evaluate_per_agent']:.1f} | {row['queue_mean_s']:.1f} | {row['queue_p90_s']:.0f} | {stops} |")
    names = sorted({name for row in result["behaviour"]["by_design"].values() for name in row})
    lines += ["", "Spearman correlation of E1 development CV with: " + ", ".join(
        f"{name} {value:.2f}" for name, value in result["e1_correlations"].items()) + ".", "",
        "## E3 behaviour by design", "", "| Design | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names)]
    for design, row in result["behaviour"]["by_design"].items():
        cells_ = [f"{row[name]['mean']:.1f} (total {row[name]['total']})" if name in row else "" for name in names]
        lines.append(f"| {design} | " + " | ".join(cells_) + " |")
    lines += ["", "Board posts appear only in L2; means are per cell.", "", "## E3 by round", "",
              "| Round | submissions | share | new factors | in final sets | share of final sets | hit rate |",
              "|---|---|---|---|---|---|---|"]
    for number, row in result["behaviour"]["by_round"].items():
        lines.append(f"| {number} | {row['submissions']} | {row['share_of_submissions']:.0%} | {row['new_factors']} | "
                     f"{row['in_final_set']} | {row['share_of_final_sets']:.0%} | {row['hit_rate']:.0%} |")
    if "noise_reference" in result:
        lines += ["", "## Noise reference at each cell's K (DESIGN.md 7.3)", "",
                  "| Cells | n | median K | dev CV | best of K noise | dev CV minus noise |", "|---|---|---|---|---|---|"]
        for name, row in result["noise_reference"].items():
            lines.append(f"| {name} | {row['cells']} | {row['median_k']:.0f} | {row['dev_cv']:.2f} | "
                         f"{row['noise_at_k']:.2f} | {row['dev_cv_minus_noise']:+.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-review-numbers")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise", type=Path, help="output of analysis.noise_reference")
    args = parser.parse_args(argv)
    loaded = load(args.runs)
    e1 = [cell for cell in loaded if cell["group"] == "E1"]
    e3 = [cell for cell in loaded if cell["group"] == "E3"]
    queue, correlations = queue_and_spend(e1, e3)
    result = {"cells": {"E1": len(e1), "E3": len(e3)}, "power": power(e1, e3), "queue_and_spend": queue,
              "e1_correlations": correlations, "behaviour": behaviour(e3)}
    if args.noise:
        result["noise_reference"] = noise_at_k(json.loads(args.noise.read_text()), e1 + e3)
    write_json(args.output, result)
    args.output.with_suffix(".md").write_text(markdown(result))
    print(args.output)


if __name__ == "__main__":
    main()
