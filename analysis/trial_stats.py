"""Group sealed runs and evaluate the pre-registered paired contrasts."""
from collections import defaultdict

import numpy as np

from qrbase.stats import mean_ci, paired_difference


def group_runs(runs):
    groups = defaultdict(list)
    for run in runs.values():
        name = "matched" if run["matched_n"] else "fix" if run["fix"] else run["structure"]
        groups[name, run["matched_n"] or run["n"]].append(run)
    return dict(groups)


def paired_panel(runs):
    first = [day["date"] for day in runs[0]["score"]["daily"]]
    if any([day["date"] for day in run["score"]["daily"]] != first for run in runs):
        raise ValueError("Replicates must be paired on identical trading dates")
    return first, np.array([[day["pnl_bps"] for day in run["score"]["daily"]] for run in runs]).mean(axis=0)


def analyze(runs):
    groups = group_runs(runs)
    panels = {key: paired_panel(replicates) for key, replicates in groups.items()}
    estimates = {f"{name}/{n}": mean_ci(daily) for (name, n), (_, daily) in sorted(panels.items())}
    contrasts = [(("lead", 8), ("lead", 4))]
    contrasts.extend((("lead", n), ("matched", n)) for n in (2, 4, 8, 16))
    contrasts.extend((("fix", n), ("lead", n)) for n in (4, 8))
    contrasts.extend([(("lead", 4), ("independent", 4)), (("lead", 4), ("shared", 4)),
                      (("shared", 4), ("independent", 4))])
    comparisons = {}
    for left, right in contrasts:
        if left in panels and right in panels:
            dates, left_daily = panels[left]
            if dates != panels[right][0]:
                raise ValueError("Compared arms must cover the same trading dates")
            comparisons[f"{left[0]}/{left[1]} − {right[0]}/{right[1]}"] = paired_difference(left_daily, panels[right][1])
    main = sorted(n for label, n in panels if label == "lead")
    bend = {}
    if main:
        dates = panels["lead", main[0]][0]
        if any(panels["lead", n][0] != dates for n in main):
            raise ValueError("Main curve must cover the same trading dates")
        values = np.stack([panels["lead", n][1] for n in main])
        choice = np.random.default_rng(0).integers(len(dates), size=(10_000, len(dates)))
        winners = values[:, choice].mean(axis=-1).argmax(axis=0)
        bend = {"n": main[values.mean(axis=1).argmax()], "bootstrap_argmax": {
            n: float(np.mean(winners == i)) for i, n in enumerate(main)
        }}
    return {"estimates": estimates, "paired": comparisons, "bend": bend}
