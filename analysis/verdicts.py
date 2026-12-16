"""Verdicts on the common beliefs about agent teams, by one rule fixed before the data.

    python -m analysis.verdicts --runs RUNS --output verdicts.json     # development scores of finished cells
    python -m analysis.verdicts --plan 9 --batch 0 --pair-sd 0.84      # what an arm nobody has run could conclude

On sealed or forward days `analysis/unseal.py` turns the scoring pass's output into the same records and calls `judge_all`.

Each belief in `analysis/beliefs.json` is a mechanism and a control condition. Cells are paired (same model,
seed, size or whatever the contrast names) and the benefit is mechanism minus control, in bps a day. The
conclusion is a one-sided 90% bound on that benefit, not a p-value:

| label | meaning |
|---|---|
| `hurts` | the benefit is below 0 at the upper 90% bound |
| `no_worthwhile_benefit` | the upper 90% bound is below the threshold: if the mechanism helps at all, it helps by less than that, so it is not worth its complexity (also when the gain is real but tiny) |
| `helps` | the benefit is above 0 at the lower 90% bound, and it can be at least the threshold |
| `unclear` | the bound is too wide to say any of these |

So "nobody can tell" is kept apart from "it was bounded, and there is no benefit worth having". The verdict
must also hold when every cell's set is chosen by the other rule (nomination greedy); if the two rules disagree,
it is `unclear`, except that harm under one and no worthwhile benefit under the other is the weaker of the two.

**The threshold.** On development days it is DELTA = 0.5 bps a day, what two runs of one design differed by in step 6b
(step 6d's rule left the threshold as it was). On sealed
and forward days it is DELTA_HELD_OUT = 1.0, half of what 1 bp of cost a side takes from the book: the day-to-day error
is too large to bound less. Out of sample a benefit of 1.0 is also less than the development scores suggest, because
they are inflated by selection. `analysis.unseal.belief_odds` says how often each threshold can be met.

**A window in which nobody earns anything cannot tell designs apart.** On sealed or forward days
`no_worthwhile_benefit` therefore needs the pooled signal of the registration's rule 1 (`signal=True`); without it the
label is `unclear`, whatever the bound says.

**Leans.** An `unclear` benefit can still point one way. `lean` is "up" or "down" when the as-run mean is at least one
`error` away from zero (the error of the bound, so the sweep's shift and the days are in it), at least two thirds of the
pairs are on that side, and the other selection rule's mean is on that side too. It is a reason for a recommendation and
not a finding: with no true benefit, 10% to 18% of the arms set against an earlier sweep still lean (three or six pairs
that scatter by 0.5 to 0.87; 12% to 18% in version 3, at 0.5 to 0.7). Most of those lean up,
because what points down is usually bounded already (`no_worthwhile_benefit`, which is then the right label). `--plan` and
`analysis.unseal --odds` count the leans. The four labels do not depend on them, and a window without signal has none.

**How a verdict is shown.** A lean is its own tier in every table and printout: `helps`, `leans up`, `unclear`, `leans
down`, `no_worthwhile_benefit`, `hurts`, where `unclear` is left for a benefit that points neither way. Until 2026-12-06 a
lean was shown as "unclear, leans up". Only the wording changed: in the records `label` is still `unclear` and `lean`
says which way, and no verdict moved.

**Noise.** E3's three L2 cells at N=4 were rerun twice with the same design: step 6b (12-02) and step 6d's round A
(12-08). That gives three comparisons of the same seeds, E3 to 6b, E3 to A and 6b to A. Their SDs per pair are 0.48,
0.80 and 1.18 bps a day, and their shifts, sqrt(max(0, m^2 - s^2 / n)), are 0.33, 0.59 and 0. The between-pair SD
used is the root mean square of the SDs, 0.87, and the part of the shift that is common to a sweep (a hosted model can
drift between days) is the root mean square of the shifts, 0.39. Version 3 had 0.5 and 0.33, from 6b alone; step 6d's
rule lets them only go up . The comparisons share cells, so they are not independent. The
contrasts file says, for each pair, how much of the shared shift applies. Error^2 = max(0.87^2 / pairs + days^2, the
pairs' own variance / pairs) + (batch * 0.39)^2. `days` is zero on development days; on sealed days it is the day-to-day error of the paired
difference (the larger of the independent-day error and the one from means of five consecutive sessions, which keeps
runs of correlated days together). The pairs' own variance is in there so that a bound is never tighter than the pairs'
scatter says: a benefit can differ from seed to seed and from model to model, which a rerun of one design does not show.
On sealed days that variance already holds each pair's day noise, so the larger of the two counts, not their sum. The
quantile is t with pairs - 1 degrees of freedom (2 when a shared shift is in play, because it rests on few reruns: one
when this was written, two since step 6d).

Beliefs marked `seen` were looked at on development data before this rule was written. On development data their
verdicts are descriptive. The rule pre-registers only what is computed on cells nobody had run and on sealed or
forward days.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

SD_PAIR = 0.87             # bps a day: SD of the difference between two cells of one design (step 6d; 0.5 in version 3)
SD_SHARED = 0.39           # bps a day: shift common to a whole sweep (step 6d; 0.33 in version 3)
SD_CELL = 0.34             # bps a day: a cell's own error, scaled from 6b's rerun pairs (0.48 / sqrt 2); step 6d's rule left it
DELTA = 0.5                # bps a day: the smallest benefit worth a more complex design, on development days
DELTA_HELD_OUT = 1.0       # the same on sealed or forward days
LEVEL = 0.9                # one-sided
T90 = {1: 3.078, 2: 1.886, 3: 1.638, 4: 1.533, 5: 1.476, 6: 1.440, 7: 1.415, 8: 1.397, 9: 1.383, 10: 1.372,
       12: 1.356, 15: 1.341, 20: 1.325, 30: 1.310}
BLOCK = 5
LABELS = ("helps", "hurts", "no_worthwhile_benefit", "unclear")
# The tiers as `--plan` prints them, from the best news to the worst: (shown name, key in `chances`).
TIERS = (("helps", "helps"), ("leans up", "leans_up"), ("unclear", "unclear_without_lean"), ("leans down", "leans_down"),
         ("no_worthwhile_benefit", "no_worthwhile_benefit"), ("hurts", "hurts"))
LEAN_ERRORS = 1.0          # a lean: the as-run mean at least this many errors from zero ...
LEAN_SHARE = 2 / 3         # ... and at least this share of the pairs on the same side
BELIEFS = Path(__file__).with_name("beliefs.json")

# The first protocol. Its as-run set already is nominations then greedy, so its cells have one selection rule.
# E2r is the `random_direction` arm run beside E2's `open` cells; it needs its own name, or it would be paired with E1's.
FIRST_PROTOCOL = ("E1", "E1r", "E2", "E2r")

# Experiment name -> family, for the contrasts file. A name not listed is ignored and reported.
FAMILIES = (
    ("e1r-", "E1r"), ("e1-", "E1"), ("e2r-", "E2r"), ("e2-", "E2"), ("e3a-", "anchor"), ("e3b-", "E3b"), ("e4-l2-", "S6a"), ("e4-l0-", "S6a"),
    ("e4-l3r", "S5c"), ("e4-l5v2", "S5c"), ("e4-l3-", "S5"), ("e4-l4-", "S5"), ("e4-l5-", "S5"),
    ("e7-", "S7"),     # step 7: L3 with Opus alone and with a mixed team; the model field tells them apart
    ("e3c-l2-gpt62-sol-20261208a", "anchor2a"), ("e3c-l2-gpt62-sol-20261208b", "anchor2b"),   # step 6d: E3's L2 anchors rerun a second time
)


def family(experiment):
    """The contrasts' name for an experiment folder; None for pilots, smokes and anything unknown."""
    # Pilots, smokes, the stopped L5 variant and the first-generation E3 runs are not formal cells.
    if any(word in experiment for word in ("smoke", "lead-budget")) or experiment.startswith(("2026-", "gpt62-sol-b")):
        return None
    if experiment.startswith("e3-partitioned-l0-l2-20261126") or experiment.startswith(("n01-", "n02-", "n04-")):
        return "E3"
    return next((name for prefix, name in FAMILIES if experiment.startswith(prefix)), None)


def quantile(degrees):
    """One-sided 90% point of Student's t (a normal beyond the table)."""
    if degrees < 1:
        raise ValueError("A bound needs at least two pairs")
    keys = [k for k in T90 if k <= degrees]
    return T90[max(keys)] if degrees <= max(T90) else 1.2816


def matches(record, condition):
    for key, wanted in condition.items():
        values = wanted if isinstance(wanted, list) else [wanted]
        if record.get(key) not in values:
            return False
    return True


def pairs(records, contrast):
    """[(mechanism cell, control cell)] that agree on the contrast's `pair_on` keys, each cell used once."""
    key = lambda r: tuple(r.get(name) for name in contrast["pair_on"])
    control = {}
    for record in records:
        if matches(record, contrast["control"]):
            control.setdefault(key(record), []).append(record)
    found, seen = [], set()
    for record in records:
        if matches(record, contrast["mechanism"]):
            partners = control.get(key(record), [])
            if len(partners) > 1:
                raise ValueError(f"{contrast['id']}: several controls for {key(record)}; name more keys in pair_on")
            if partners and key(record) in seen:
                raise ValueError(f"{contrast['id']}: several cells with the mechanism for {key(record)}; name more keys in pair_on")
            seen.add(key(record))
            found += [(record, partner) for partner in partners]
    return found


def day_error(differences):
    """Standard error of the mean of a daily series. Means of BLOCK consecutive sessions (the latest full blocks)
    keep runs of correlated days together; the independent-day error is the floor, because few blocks are noisy."""
    values = np.asarray(differences, dtype=float)
    blocks = len(values) // BLOCK
    if blocks < 2:
        raise ValueError("Too few sessions for a day-to-day error")
    means = values[len(values) - blocks * BLOCK:].reshape(blocks, BLOCK).mean(axis=1)
    return float(max(means.std(ddof=1) / math.sqrt(blocks), values.std(ddof=1) / math.sqrt(len(values))))


def verdict(differences, *, batch, error_days=0.0, delta=DELTA):
    """The label of one contrast from its per-pair benefits (mechanism minus control)."""
    d = np.asarray(differences, dtype=float)
    count = len(d)
    if count < 2:
        return {"pairs": count, "label": "unclear", "reason": "fewer than two pairs"}
    own = max(SD_PAIR ** 2 / count + error_days ** 2, d.var(ddof=1) / count)       # never tighter than the pairs' scatter
    error = math.sqrt(own + (batch * SD_SHARED) ** 2)
    q = quantile(count - 1 if batch == 0 else min(2, count - 1))
    mean = float(d.mean())
    low, high = mean - q * error, mean + q * error
    label = ("hurts" if high < 0 else "no_worthwhile_benefit" if high < delta else "helps" if low > 0 else "unclear")
    return {"pairs": count, "benefit": mean, "error": error, "at_least": low, "at_most": high,
            "pairs_up": int((d > 0).sum()), "per_pair": [round(float(x), 4) for x in d], "quantile": q, "label": label}


def combine(first, second):
    """What both ways of choosing a cell's set agree on. Harm implies no worthwhile benefit, so a pair of
    `hurts` and `no_worthwhile_benefit` says the weaker thing both support; any other disagreement is `unclear`."""
    if second is None or first["label"] == second["label"]:
        return first["label"]
    if {first["label"], second["label"]} == {"hurts", "no_worthwhile_benefit"}:
        return "no_worthwhile_benefit"
    return "unclear"


def lean(first, second):
    """Which way a benefit points that the labels leave `unclear`: "up", "down" or None."""
    if "error" not in first:
        return None                                        # fewer than two pairs
    for way, sign in (("up", 1), ("down", -1)):
        same_side = sum(sign * x > 0 for x in first["per_pair"])
        if (sign * first["benefit"] >= LEAN_ERRORS * first["error"] and same_side >= LEAN_SHARE * first["pairs"] - 1e-9
                and (second is None or sign * second["benefit"] > 0)):
            return way
    return None


def weigh(main, other, *, batch, error_days=0.0, delta=DELTA):
    """(verdict of the as-run sets, verdict under the other selection rule or None, the label both support, the lean of an
    `unclear` label) from the per-pair benefits. Real scores and simulated windows both go through here."""
    first = verdict(main, batch=batch, error_days=error_days, delta=delta)
    second = None if other is None else verdict(other, batch=batch, error_days=error_days, delta=delta)
    label = combine(first, second)
    return first, second, label, lean(first, second) if label == "unclear" else None


def judge(records, contrast, score="cv", other="other", daily=None, signal=True):
    """`score` is the as-run set's score, `other` the same cell under the other selection rule (None if it has none).
    `daily`: {cell id: {date: pnl}} for sealed or forward days, then the day-to-day error enters the bound and the
    threshold is the one for held-out days; `signal` says whether that window holds any signal at all."""
    matched = pairs(records, contrast)
    result = {"id": contrast["id"], "belief_zh": contrast["belief_zh"], "belief_en": contrast["belief_en"],
              "seen_on_development": contrast["seen"], "kind": contrast.get("kind", "belief")}
    if len(matched) < 2:
        return {**result, "pairs": len(matched), "label": "unclear", "lean": None, "reason": "cells missing"}
    error_days = 0.0
    if daily is not None:
        dates = sorted(set.intersection(*(set(daily[cell["id"]]) for pair in matched for cell in pair)))
        series = np.array([[daily[a["id"]][d] - daily[b["id"]][d] for d in dates] for a, b in matched])
        error_days = day_error(series.mean(axis=0))
        result["days"] = len(dates)
    both = all(cell.get(other) is not None for pair in matched for cell in pair)
    main, extra, label, way = weigh([a[score] - b[score] for a, b in matched],
                                    [a[other] - b[other] for a, b in matched] if both else None, batch=contrast["batch"],
                                    error_days=error_days, delta=DELTA if daily is None else DELTA_HELD_OUT)
    control_level = float(np.mean([b[score] for _, b in matched]))
    result.update(main, control_level=control_level, under_other_selection=extra, label=label, lean=way)
    if not signal and (way or label == "no_worthwhile_benefit"):
        result.update(label="unclear", lean=None, reason="no signal survived on this window, so designs cannot be told apart")
    if "note" in contrast:
        result["note"] = contrast["note"]
    if "expect" in contrast:
        result["check_passes"] = result["label"] in contrast["expect"]
    return result


def judge_all(records, contrasts=None, **options):
    contrasts = contrasts if contrasts is not None else json.loads(BELIEFS.read_text())["contrasts"]
    return [judge(records, contrast, **options) for contrast in contrasts]


def chances(count, *, batch, sd=SD_PAIR, rules=1, benefits=(0.0, 0.5, 1.0), samples=6000, seed=20261202):
    """Before an arm is paid for, how often it would end in each label on development days: {benefit: {label: percent}}
    for `count` pairs whose differences scatter by `sd` around the true benefit. `batch` is 0 when both arms take turns in
    one sweep and 1 when the control is an earlier sweep. `rules` is 1 for cells of the first protocol (one way to choose a
    set) and 2 for all others, whose second set has its own error; a label needs both to agree. `leans_up` and
    `leans_down` are the parts of `unclear` that lean, `unclear_without_lean` the rest. Every benefit meets the same
    draws, so a row does not depend on which others are asked for."""
    table = {}
    for benefit in benefits:
        rng, tally = np.random.default_rng(seed), dict.fromkeys((*LABELS, "leans_up", "leans_down"), 0)
        for _ in range(samples):
            level = benefit + batch * rng.normal(0, SD_SHARED)
            main, *other = [level + rng.normal(0, sd, count) for _ in range(rules)]
            _, _, label, way = weigh(main, other[0] if other else None, batch=batch)
            tally[label] += 1
            if way:
                tally["leans_" + way] += 1
        tally["unclear_without_lean"] = tally["unclear"] - tally["leans_up"] - tally["leans_down"]
        table[benefit] = {label: round(100 * number / samples) for label, number in tally.items()}
    return table


# --- records -----------------------------------------------------------------------------------

def development_records(runs):
    """Finished formal cells as records; `cv` is the as-run set, `other` the nomination-greedy set (None if unknown)."""
    from analysis.cells import cells
    records, skipped = [], []
    for cell in cells(runs):
        name = family(cell["experiment"])
        summary = cell["summary"]
        if name is None or not isinstance(summary.get("cv"), dict):
            skipped.append(cell["id"])
            continue
        design = cell["design"] or ("L0" if name in FIRST_PROTOCOL else None)
        nomination = (summary.get("selection") or {}).get("nomination_greedy") or {}
        records.append({"id": cell["id"], "family": name, "model": cell["model"], "n": cell["n"], "seed": cell["seed"],
                        "design": design, "cv": summary["cv"]["pnl_bps"],
                        # In the first protocol the as-run set already is nominations then greedy.
                        "other": summary["cv"]["pnl_bps"] if name in FIRST_PROTOCOL else nomination.get("cv_pnl_bps")})
    return records, skipped


def said(label, way):
    """A verdict as tables show it: a lean in place of the `unclear` it belongs to (the records keep both)."""
    return f"leans {way}" if way else label


def markdown(results):
    lines = ["| belief | pairs | benefit | at most | label |", "|---|---:|---:|---:|---|"]
    for r in results:
        if "benefit" not in r:
            lines.append(f"| {r['belief_en']} | {r.get('pairs', 0)} | | | {r['label']} ({r.get('reason', '')}) |")
        else:
            lines.append(f"| {r['belief_en']} | {r['pairs']} | {r['benefit']:+.2f} | {r['at_most']:+.2f} | {said(r['label'], r['lean'])}"
                         + (" (seen on development)" if r["seen_on_development"] else "") + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m analysis.verdicts")
    parser.add_argument("--runs", type=Path, help="Runs folder: development scores of every finished formal cell")
    parser.add_argument("--records", type=Path, help="Records JSON written by an earlier run, instead of --runs")
    parser.add_argument("--output", type=Path, help="Where the verdicts of --runs or --records go")
    parser.add_argument("--plan", type=int, metavar="PAIRS", help="No scores: how often an arm with this many pairs would end in each label")
    parser.add_argument("--batch", type=float, default=0.0, help="With --plan: 0 if both arms take turns in one sweep, 1 if the control is an earlier sweep")
    parser.add_argument("--pair-sd", type=float, default=SD_PAIR, help="With --plan: the scatter of one pair's difference")
    parser.add_argument("--rules", type=int, choices=(1, 2), default=1, help="With --plan: 1 for the first protocol (E1, E2), 2 for every later design")
    args = parser.parse_args(argv)
    if args.plan is not None:
        for benefit, odds in chances(args.plan, batch=args.batch, sd=args.pair_sd, rules=args.rules).items():
            print(f"true benefit {benefit:+.1f}: " + ", ".join(f"{name} {odds[key]}%" for name, key in TIERS))
        return
    if (args.runs is None) == (args.records is None) or args.output is None:
        parser.error("Give --runs or --records, and --output")
    if args.runs is not None:
        records, skipped = development_records(args.runs)
    else:
        records, skipped = json.loads(args.records.read_text()), []
    results = judge_all(records)
    args.output.write_text(json.dumps({"settings": settings(), "results": results, "cells": len(records),
                                       "skipped": len(skipped)}, indent=1) + "\n")
    args.output.with_suffix(".md").write_text(markdown(results))
    print(markdown(results))


def settings():
    return {"version": 4,       # 1: 2d1cc2e. 2: 7241c9c (the pairs' own scatter, the held-out threshold, the signal gate). 3: leans, on top of `unclear`. 4: SD_PAIR 0.87 and SD_SHARED 0.39 from step 6d's second rerun
            "lean_errors": LEAN_ERRORS, "lean_share": LEAN_SHARE, "sd_pair": SD_PAIR, "sd_shared": SD_SHARED, "sd_cell": SD_CELL, "delta": DELTA,
            "delta_held_out": DELTA_HELD_OUT, "level": LEVEL, "block": BLOCK}


if __name__ == "__main__":
    main()
