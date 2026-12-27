"""The 28 organization runs: the numbers, tables and figures of the study, from the result tables in this folder.

    runs.csv              one row a run
    scores.csv            the three scores of the 23 runs with a final set, and of the baseline factors
    curves.csv            the score a run would have had at each checkpoint, one selection rule
    held-out-no-gate.csv  the held-out score with the gate left out
    repeated-work.csv     candidates another seat had already made (without the flat run)

    python org-results/figures.py     # prints the numbers and tables and writes the nine figures to org-results/build/

Two things the figures show are not in those files. They are typed in below, as read from the runs' records:
submissions by round, and what three committee runs score with every reviewed candidate let in.

Three scores, all in bps/day for the same final set or the same selection rule. Development: five-fold
cross-validation on 311 days. One fold held out: the set is chosen on four folds and scored on the fifth.
Sealed days: the final set fitted on all development days and scored once on the 64 days from 2026-08-03
to 2026-10-30. Seed 1605851573, each configuration run once. Tokens are charged tokens (cached input at
0.1). A standard error is over days, for a fixed final set.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
OUT = HERE / "build"
ALL, SCORES, CURVES, REPEATED, NO_GATE = (
    HERE / f"{name}.csv" for name in ("runs", "scores", "curves", "repeated-work", "held-out-no-gate"))
BASELINE = "baseline"     # the row of the ten baseline factors in scores.csv
BUDGET = 12_000_000       # what every team was told; the charter runs' `allocated` is the program's higher cap
TAG = "Each configuration run once."

# run in the result files: (name in the paper, organization, level), in the order of the table of every run.
RUNS = {
    "flat": ("Flat", "Flat", "hard"),
    "committee-v2": ("Committee V2", "Committee", "hard"),
    "committee-v1": ("Committee V1", "Committee", "hard"),
    "matrix-v2": ("Matrix V2", "Matrix", "hard"),
    "matrix-v1": ("Matrix V1", "Matrix", "hard"),
    "pods-hard-gpt": ("Pods, hard (GPT)", "Pods", "hard"),
    "pods-hard-opus": ("Pods, hard (Opus)", "Pods", "hard"),
    "lab-hands-off-pi": ("Lab, hands-off PI", "Lab", "hard"),
    "lab-v1": ("Lab V1", "Lab", "hard"),
    "lab-v2": ("Lab V2", "Lab", "hard"),
    "functional-v2": ("Functional V2", "Functional", "hard"),
    "functional-rolling": ("Functional, rolling", "Functional", "hard"),
    "functional-v4": ("Functional V4", "Functional", "hard"),
    "functional-fixed": ("Functional, fixed", "Functional", "hard"),
    "functional-v3": ("Functional V3", "Functional", "hard"),
    "pods-verified-opus": ("Pods, verified (Opus)", "Pods", "verified"),
    "pods-soft-opus": ("Pods, soft (Opus)", "Pods", "soft"),
    "committee-soft-opus": ("Committee, soft (Opus)", "Committee", "soft"),
    "committee-soft-haiku": ("Committee, soft (Haiku)", "Committee", "soft"),
    "committee-verified-haiku": ("Committee, verified (Haiku)", "Committee", "verified"),
    "swarm-opus": ("Swarm (Opus)", "Swarm", "none"),
    "swarm-recall-gpt": ("Swarm, recall (GPT)", "Swarm", "none"),
    "swarm-gpt": ("Swarm (GPT)", "Swarm", "none"),
    "committee-v2-first-run": ("Committee V2, first run", "Committee", "hard"),
    "lab-v2-first-run": ("Lab V2, first run", "Lab", "hard"),
    "pods-first-run": ("Pods, first run", "Pods", "hard"),
    "functional-v2-first-run": ("Functional V2, first run", "Functional", "hard"),
    "swarm-budget-note-opus": ("Swarm, budget note (Opus)", "Swarm", "none"),
}
MODEL = {"gpt-6.2-sol": "GPT-6.2-sol", "claude-opus-5-5": "Opus 5.5", "claude-haiku-5-5": "Haiku 5.5"}
LEVEL = {"none": "no organization", "soft": "soft", "verified": "verified", "hard": "hard"}

# Submissions in round 1 and round 2, read from the runs' records.
SUBMITTED = {
    "swarm-opus": (19, 7), "pods-soft-opus": (40, 7), "pods-verified-opus": (42, 9),
    "pods-hard-opus": (67, 33), "committee-soft-opus": (23, 0),
    "committee-soft-haiku": (4, 4), "committee-verified-haiku": (7, 1),
    "swarm-gpt": (18, 0), "swarm-recall-gpt": (14, 0),
}
# The same selection with every reviewed candidate let in, read from the runs' records.
LET_ALL_IN = {"committee-soft-opus": 3.305, "committee-soft-haiku": 3.98, "committee-verified-haiku": 2.93}

INK, MUTED, GRID, REF = "#191919", "#666666", "#e7e7e7", "#878787"
COLOR = {"none": REF, "soft": "#f47230", "verified": "#f47230", "hard": "#257de0"}
LIGHT = {"none": "#cfcfcf", "soft": "#fbcbb2", "verified": "#fbcbb2", "hard": "#b3d3f6"}
MARKER = {"GPT-6.2-sol": "o", "Opus 5.5": "s", "Haiku 5.5": "D"}


def number(text):
    return float(text) if text not in ("", None) else None


def evidence(row):
    if row["review"] == "no_final":
        return "no final set"
    if row["review"] == "legacy":
        return "earlier checks"
    if row["review"] == "flagged":
        return "held" if row["run"] == "functional-v4" else "diagnostic only"
    return {"native": "passed", "manual": "passed by a person", "checks": "checks clean"}[row["review_method"]]


def load():
    with open(ALL, newline="") as stream:
        rows = {row["run"]: row for row in csv.DictReader(stream)}
    with open(SCORES, newline="") as stream:
        scores = {row["run"]: row for row in csv.DictReader(stream)}
    if set(rows) != set(RUNS):
        raise SystemExit(f"runs without a name in RUNS, or the reverse: {sorted(set(rows) ^ set(RUNS))}")
    runs = []
    for key, (name, organization, level) in RUNS.items():
        row = rows[key]
        gate, three = number(row["without_gate_bps"]), scores.get(key, {})
        runs.append({
            "key": key, "name": name, "organization": organization, "level": level, "model": MODEL[row["model"]],
            "evidence": evidence(row), "raw": number(row["raw"]), "charged": number(row["folded"]),
            "submitted": number(row["submitted"]), "pool": number(row["candidate_pool"]),
            "selected": number(row["selected"]), "later": number(row["selected_after_r1"]),
            "cv": number(row["cv_bps"]), "se": number(row["se_bps"]), "baseline": number(row["baseline_bps"]),
            "without_gate": LET_ALL_IN.get(key) if gate is None else gate,
            **{name: number(three.get(f"{name}_bps")) for name in ("heldout", "oos")},
            **{f"{name}_se": number(three.get(f"{name}_se_bps")) for name in ("heldout", "oos")},
        })
    base = scores[BASELINE]
    runs[0]["base"] = {name: number(base[name]) for name in ("dev_bps", "dev_se_bps", "oos_bps", "oos_se_bps")}
    paths = {}
    with open(CURVES, newline="") as stream:
        for mark in csv.DictReader(stream):
            if mark["checkpoint"] in ("round 1", "end") and mark["cv_bps"]:
                paths.setdefault(mark["run"], []).append((mark["checkpoint"], float(mark["charged"]), float(mark["cv_bps"])))
    with open(REPEATED, newline="") as stream:
        repeated = list(csv.DictReader(stream))
    return runs, paths, repeated


def million(tokens):
    return tokens / 1e6


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def signed_plain(value):
    return f"{value:.2f}".replace("-", "−")


def used(run):
    return f"{run['charged'] / BUDGET:.0%}"


def plus(value, error):
    return "" if value is None else f"{signed_plain(value)} ± {error:.2f}"


def table_runs(runs):
    """Table 4: every run."""
    base = runs[0]["base"]
    out = ["| Run | Level | Model | Development | One fold held out | Sealed days | Tokens, millions | Submitted → pool → final set | Review |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run in runs:
        chain = (f"{run['submitted']:.0f} submitted" if run["cv"] is None
                 else f"{run['submitted']:.0f} → {run['pool']:.0f} → {run['selected']:.0f}")
        out.append(f"| {run['name']} | {LEVEL[run['level']]} | {run['model'].split('-')[0].split()[0]} | {plus(run['cv'], run['se'])} | "
                   f"{plus(run['heldout'], run['heldout_se'])} | {plus(run['oos'], run['oos_se'])} | {million(run['charged']):.2f} ({used(run)}) | "
                   f"{chain} | {run['evidence']} |")
    out.append(f"| Baseline factors alone |  |  | {plus(base['dev_bps'], base['dev_se_bps'])} |  | {plus(base['oos_bps'], base['oos_se_bps'])} |  |  |  |")
    return "\n".join(out)


# Why a run ended without a final set, and why the scored runs whose final set took nothing from after round 1
# did not, read from the runs' records.
NOTHING = {
    "A gate that did not vote, or let nothing through": ("committee-v1", "matrix-v1", "functional-v3"),
    "Seats that stopped, with little or nothing submitted after round 1": (
        "lab-v2", "swarm-gpt", "swarm-recall-gpt", "committee-soft-opus", "committee-soft-haiku"),
    "No final set: a seat did not hand in what it owed": ("committee-v2-first-run", "lab-v2-first-run"),
    "No final set: a session or a process failed": ("pods-first-run", "functional-v2-first-run", "swarm-budget-note-opus"),
}


def nothing(runs, paths):
    """{run: tokens} that put no factor in a delivered set: everything a run without a final set spent, and what a
    scored run spent after round 1 if no factor of its final set came from after round 1."""
    lost = {run["key"]: run["charged"] for run in runs if run["cv"] is None}
    lost.update({run["key"]: run["charged"] - paths[run["key"]][0][1] for run in runs if run["cv"] is not None and run["later"] == 0})
    if set(lost) != {key for keys in NOTHING.values() for key in keys}:
        raise SystemExit("NOTHING does not cover the runs whose tokens put nothing in a delivered set")
    return lost


def table_nothing(runs, paths):
    """Table 7: tokens that put no factor in a delivered set."""
    lost, names, total = nothing(runs, paths), {run["key"]: run["name"] for run in runs}, sum(run["charged"] for run in runs)
    out = ["| What happened | Runs | Tokens, millions |", "| --- | --- | --- |"]
    for reason, keys in NOTHING.items():
        spent = sum(lost[key] for key in keys)
        out.append(f"| {reason} | {'; '.join(names[key] for key in keys)} | {million(spent):.2f} |")
    out.append(f"| Together, of {million(total):.2f} spent by all runs |  | {million(sum(lost.values())):.2f} ({sum(lost.values()) / total:.0%}) |")
    return "\n".join(out)


def table_gate(runs):
    """Table 8: runs in which seats decide what joins the library, on both development scores."""
    held = held_without_gate()
    out = ["| Run | With the gate | Everything let in | Difference | Held out, with the gate | Held out, everything let in | Difference |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    rows = [run for run in runs if run["without_gate"] is not None]
    for run in sorted(rows, key=lambda r: round(r["cv"] - r["without_gate"], 4)):
        other = held.get(run["key"])
        tail = "|  |  |" if other is None else f"| {run['heldout']:.2f} | {signed_plain(other)} | {signed(run['heldout'] - other)} |"
        tail = f"| {run['heldout']:.2f} |  |  |" if other is None else tail
        out.append(f"| {run['name']} | {run['cv']:.2f} | {run['without_gate']:.2f} | {signed(run['cv'] - run['without_gate'])} {tail}")
    return "\n".join(out), rows


def table_repeated(repeated):
    """Table 9: candidates another seat had already made, by model."""
    out = ["| Model | Runs | Candidates | Already made by another seat | Share |", "| --- | --- | --- | --- | --- |"]
    for model, name in MODEL.items():
        rows = [row for row in repeated if row["model"] == model]
        copies, measured = (sum(int(row[column]) for row in rows) for column in ("copies", "measured"))
        out.append(f"| {name} | {len(rows)} | {measured:,} | {copies} | {copies / measured:.0%} |")
    return "\n".join(out)


def held_without_gate():
    """{run: held-out score with every reviewed candidate let in}, for the gates the template program ran."""
    with open(NO_GATE, newline="") as stream:
        return {row["run"]: float(row["heldout_bps"]) for row in csv.DictReader(stream)}


def curves():
    """{run: [(charged tokens, development score)]} at every checkpoint that has a score, in the order of spending."""
    out = {}
    with open(CURVES, newline="") as stream:
        for mark in csv.DictReader(stream):
            if mark["cv_bps"]:
                out.setdefault(mark["run"], set()).add((float(mark["charged"]), float(mark["cv_bps"])))
    return {key: sorted(points) for key, points in out.items()}


def tables(runs, paths, repeated):
    """The paper's tables that come straight from the files, by name."""
    return {"Table 4": table_runs(runs), "Table 7": table_nothing(runs, paths), "Table 8": table_gate(runs)[0],
            "Table 9": table_repeated(repeated)}


def rho(runs, one, other):
    return f"{spearmanr([run[one] for run in runs], [run[other] for run in runs]).statistic:.2f}"


def by_organization(runs, paths):
    """The teams with GPT-6.2-sol in every seat, a row an organization: its scored versions in the order in which
    they were run, and how much of what all its runs spent put no factor in a delivered set. Organizations in the
    order of their average development score, the teams with none last."""
    by_key, lost = {run["key"]: run for run in runs}, nothing(runs, paths)
    groups = {name: [key for key, _ in versions] for name, versions in VERSIONS.items()}
    groups["No organization"] = ["swarm-gpt", "swarm-recall-gpt"]
    rows = []
    for name, keys in groups.items():
        every = [run for run in runs if run["organization"] == ("Swarm" if name == "No organization" else name)
                 and run["model"] == "GPT-6.2-sol" and run["level"] in ("hard", "none")]
        if {run["key"] for run in every if run["cv"] is not None} != set(keys):
            raise SystemExit(f"the scored GPT runs of {name} are not the versions listed for it")
        rows.append({"name": name, "runs": [by_key[key] for key in keys], "spent": sum(run["charged"] for run in every),
                     "lost": sum(lost.get(run["key"], 0) for run in every), "all": len(every),
                     **{column: float(np.mean([by_key[key][column] for key in keys])) for column in ("cv", "oos")}})
    return sorted(rows[:-1], key=lambda row: -row["cv"]) + rows[-1:]


def round_changes(runs, paths):
    """(change after round 1, run, path) for the runs with a score at the end of round 1 and a final set."""
    by_key = {run["key"]: run for run in runs}
    rows = [(path[-1][2] - path[0][2], by_key[key], path) for key, path in paths.items()
            if by_key[key]["cv"] is not None]
    return sorted(rows, key=lambda row: row[1]["cv"])


def numbers(runs, paths, repeated):
    scored = [run for run in runs if run["cv"] is not None]
    lines = [f"runs {len(runs)}, with a final set {len(scored)}; baseline {scored[0]['baseline']:.4f}"]
    for model in MODEL.values():
        chosen = [run for run in runs if run["model"] == model]
        lines.append(f"  {model}: {len(chosen)} runs, {sum(r['cv'] is not None for r in chosen)} with a final set, "
                     f"raw {sum(r['raw'] for r in chosen):,.0f}, charged {sum(r['charged'] for r in chosen):,.0f}")
    for column in ("charged", "submitted", "pool", "selected"):
        lines.append(f"  rank correlation with {column}: development {rho(scored, 'cv', column)}, held out {rho(scored, 'heldout', column)}, "
                     f"sealed {rho(scored, 'oos', column)}")
    for level in LEVEL:
        scores = sorted(r["cv"] for r in scored if r["level"] == level)
        lines.append(f"  {level}: {len(scores)} runs, {scores[0]:.2f} to {scores[-1]:.2f}")
    changes = round_changes(runs, paths)
    lines.append(f"after round 1, {len(changes)} runs: rose {sum(c > 1e-9 for c, *_ in changes)}, "
                 f"unchanged {sum(abs(c) <= 1e-9 for c, *_ in changes)}, fell {sum(c < -1e-9 for c, *_ in changes)}")
    for change, run, path in changes:
        lines.append(f"  {run['name']:<28} {path[0][2]:.2f} -> {run['cv']:.2f}  {change:+.2f}  "
                     f"tokens {million(path[0][1]):.2f} -> {million(path[-1][1]):.2f}")
    with open(CURVES, newline="") as stream:
        marks = [mark for mark in csv.DictReader(stream) if mark["cv_bps"]]
    final, names = {run["key"]: run["cv"] for run in scored}, {run["key"]: run["name"] for run in runs}
    for checkpoint in ("2M", "4M", "round 1"):
        early = {mark["run"]: float(mark["cv_bps"]) for mark in marks if mark["checkpoint"] == checkpoint}
        both = spearmanr(list(early.values()), [final[key] for key in early]).statistic
        lines.append(f"at {checkpoint}: {len(early)} runs have a score, rank correlation with the final score {both:.2f}")
    low = lambda score: {key for key in sorted(score, key=score.get)[:8]}
    lines.append(f"  lowest eight at the end of round 1 and at the end, in both: {len(low(early) & low(final))}; "
                 f"not in both: {sorted(names[key] for key in low(early) ^ low(final))}")
    lines.append("  at 2M: " + ", ".join(f"{names[mark['run']]} {float(mark['cv_bps']):.2f}" for mark in
                                         sorted(marks, key=lambda m: -float(m["cv_bps"])) if mark["checkpoint"] == "2M"))
    lines.append("by organization, GPT seats: average development score, average sealed score, tokens with no factor delivered")
    for row in by_organization(runs, paths):
        lines.append(f"  {row['name']:<16} {len(row['runs'])} scored of {row['all']} runs  {row['cv']:.2f}  {row['oos']:.2f}  "
                     f"{million(row['lost']):.2f} of {million(row['spent']):.2f} ({row['lost'] / row['spent']:.0%})")
    gated = table_gate(runs)[1]
    lines.append(f"gated runs {len(gated)}, lower with the gate {sum(r['cv'] < r['without_gate'] - 0.02 for r in gated)}")
    return "\n".join(lines)


def _bare(ax, grid):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(axis="both", length=0, labelsize=9, labelcolor=MUTED)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, name, tag=TAG, bottom=0.045, top=1.0):
    fig.text(0.012, 0.012, tag, fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, bottom, 1, top))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)


def fig_lead(runs, paths):
    """The figure under the abstract: the organizations with GPT seats on two scores, and what they spent for nothing."""
    rows = by_organization(runs, paths)
    heights = [*range(len(rows) - 1), len(rows) - 0.65]            # the teams with no organization stand a little apart
    base, scored = runs[0]["base"], [run for row in rows for run in row["runs"]]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 4.05), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    for ax, title in zip(axes, ("Development score, bps/day", "Score on the sealed days, bps/day", "Spending that delivered no factor")):
        _bare(ax, "x")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.axhline(heights[-1] - 0.68, color="#c2c2c2", lw=0.8, zorder=1)
    for ax, column, error, line in ((axes[0], "cv", "se", base["dev_bps"]), (axes[1], "oos", "oos_se", base["oos_bps"])):
        ax.axvline(line, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(line, heights[-1] + 0.52, "baseline", fontsize=8, color=MUTED, va="center", ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        typical = float(np.median([run[error] for run in scored]))
        ax.plot([-1.25, -1.25 + 2 * typical], [-0.82, -0.82], color="#b9b9b9", lw=4, solid_capstyle="butt", zorder=2)
        ax.text(7.75, -0.82, "average", fontsize=8, color=MUTED, va="center", ha="right")
        for y, row in zip(heights, rows):
            color = COLOR[row["runs"][0]["level"]]
            values = sorted((run[column], run is row["runs"][-1]) for run in row["runs"])
            groups = [[values[0]]]
            for value in values[1:]:                               # dots that would overlap are set a little apart
                groups[-1].append(value) if value[0] - groups[-1][-1][0] < 0.45 else groups.append([value])
            for group in groups:
                for (x, last), shift in zip(group, np.linspace(-0.19, 0.19, len(group)) if len(group) > 1 else [0]):
                    ax.plot(x, y + shift, "o", ms=8, color=color if last else "white", mec="white" if last else color,
                            mew=1 if last else 1.6, zorder=4 if last else 3)
            if len(values) > 1:
                ax.plot([row[column]] * 2, [y - 0.43, y + 0.43], color=INK, lw=1.3, zorder=2)
            ax.text(7.75, y, signed_plain(row[column]), fontsize=9, color=INK, va="center", ha="right")
        ax.set_xlim(-1.7, 7.8)
        ax.set_xticks([0, 2, 4, 6])
    for y, row in zip(heights, rows):
        share, color = row["lost"] / row["spent"], COLOR[row["runs"][0]["level"]]
        if share:
            axes[2].barh(y, share, height=0.5, facecolor="white", edgecolor=color, hatch="/////", lw=0.9, zorder=2)
        axes[2].text(share + 0.02, y, f"{share:.0%}", fontsize=9, color=INK, va="center", ha="left")
    axes[2].text(0, -0.82, "share of all the tokens its runs spent", fontsize=8, color=MUTED, va="center", ha="left")
    axes[2].set_xlim(0, 0.66)
    axes[2].set_xticks([0, 0.25, 0.5], ["0", "25%", "50%"])
    axes[0].set_ylim(heights[-1] + 0.85, -1.3)
    axes[0].set_yticks(heights, [row["name"] for row in rows], fontsize=9.5, color=INK)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=INK, label="Last version"),
               plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK, mew=1.5, label="Earlier version"),
               plt.Line2D([], [], marker="|", ls="", ms=11, mew=1.3, color=INK, label="Average of the row"),
               plt.Line2D([], [], lw=4, color="#b9b9b9", label="One standard error of a typical run, each way")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=4, frameon=False, fontsize=8.5,
               handletextpad=0.6, handlelength=1.5, columnspacing=1.6)
    _save(fig, "lead.png", "GPT-6.2-sol in every seat. " + TAG + " The third panel also counts an organization's runs that "
          "ended without a final set.", top=0.93)


def fig_levels(runs):
    """The Opus runs by level: score, budget used and submissions by round, on shared rows."""
    rows = [("swarm-opus", "No organization", 5.3), ("pods-soft-opus", "Pods, soft", 4),
            ("pods-verified-opus", "Pods, verified", 3), ("pods-hard-opus", "Pods, hard", 2),
            ("committee-soft-opus", "Committee, soft", 0.7)]
    by_key = {run["key"]: run for run in runs}
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 3.6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.8, 0.95]})
    for ax, title in zip(axes, ("Development, bps/day", "Sealed days, bps/day", "Budget used", "Factors submitted")):
        _bare(ax, "x")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
    score, sealed, budget, submitted = axes
    base = runs[0]["base"]
    for key, name, y in rows:
        run = by_key[key]
        color, light = COLOR[run["level"]], LIGHT[run["level"]]
        for ax, value, error in ((score, run["cv"], run["se"]), (sealed, run["oos"], run["oos_se"])):
            ax.plot([value - error, value + error], [y, y], color=light, lw=3, solid_capstyle="round", zorder=2)
            ax.plot(value, y, "o", ms=9, color=color, mec="white", mew=1.2, zorder=3)
            ax.text(value, y + 0.27, f"{value:.2f}", fontsize=9, color=INK, ha="center", va="bottom", zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        share = run["charged"] / BUDGET
        budget.barh(y, share, height=0.46, color=color, zorder=2)
        budget.text(share + 0.02, y, f"{share:.0%}", fontsize=9, color=INK, va="center")
        first, second = SUBMITTED[key]
        submitted.barh(y, first, height=0.46, color=color, zorder=2)
        submitted.barh(y, second, left=first + 0.8, height=0.46, color=light, zorder=2)
        submitted.text(first + second + 3, y, f"{first} + {second}", fontsize=9, color=INK, va="center")
    for ax, value in ((score, base["dev_bps"]), (sealed, base["oos_bps"])):
        ax.axvline(value, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-1.2, 6.6)
        ax.set_xticks([0, 2, 4, 6])
    score.text(base["dev_bps"] - 0.12, 0.02, "baseline", fontsize=8, color=MUTED, va="bottom", ha="right")
    score.set_ylim(0, 6.1)
    score.set_yticks([y for *_, y in rows], [name for _, name, _ in rows], fontsize=9.5, color=INK)
    budget.set_xlim(0, 1.2)
    budget.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    submitted.set_xlim(0, 150)
    submitted.set_xticks([0, 50, 100])
    _save(fig, "levels.png", "Claude Opus 5.5 in every seat. " + TAG + " The bar around a score is one standard error\nover "
          "days (311 development, 64 sealed). Submissions are round 1 (dark) + round 2 (light).", bottom=0.085)


def fig_sealed(runs):
    """Every run with a final set on the three scores, in the order of the development score."""
    rows = sorted((run for run in runs if run["cv"] is not None), key=lambda run: run["cv"])
    base = runs[0]["base"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 6.9), sharey=True)
    for ax, title in zip(axes, ("Development, 311 days", "One fold held out, 311 days", "Sealed days, 64 days")):
        _bare(ax, "x")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.set_xlim(-3.2, 7.2)
        ax.set_xticks([-2, 0, 2, 4, 6], ["−2", "0", "2", "4", "6"])
        ax.set_xlabel("bps/day", fontsize=9, color=MUTED)
        ax.axhline(7.5, color="#c2c2c2", lw=0.8, zorder=1)
    for y, run in enumerate(rows):
        for ax, value, error in zip(axes, (run["cv"], run["heldout"], run["oos"]), (run["se"], run["heldout_se"], run["oos_se"])):
            ax.plot([value - error, value + error], [y, y], color=LIGHT[run["level"]], lw=3, solid_capstyle="round", zorder=2)
            ax.plot(value, y, MARKER[run["model"]], ms=7.5 if run["model"] == "GPT-6.2-sol" else 6.5, color=COLOR[run["level"]],
                    mec="white", mew=1, zorder=3)
    for ax, value in ((axes[0], base["dev_bps"]), (axes[2], base["oos_bps"])):
        ax.axvline(value, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(value, len(rows) - 0.35, "baseline", fontsize=8, color=MUTED, va="bottom", ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    axes[0].set_yticks(range(len(rows)), [run["name"] for run in rows], fontsize=9, color=INK)
    axes[0].set_ylim(-0.7, len(rows) + 0.35)
    _legend(fig)
    _save(fig, "sealed.png", TAG + " Rows are in the order of the development score, and the thin line marks off the lowest eight."
          "\nThe bar around a score is one standard error over days.", bottom=0.05, top=0.94)


def _legend(fig):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=COLOR[level], label=label) for level, label in
               (("hard", "Carried out by the program (hard)"), ("soft", "Written in the prompt (soft, verified)"),
                ("none", "No organization"))]
    handles += [plt.Line2D([], [], marker=MARKER[model], ls="", ms=7, mfc="white", mec=INK, label=model) for model in MARKER]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.6)


VERSIONS = {
    "Flat": [("flat", "only\nversion")], "Pods": [("pods-hard-gpt", "only\nversion")],
    "Committee": [("committee-v1", "V1"), ("committee-v2", "V2")], "Matrix": [("matrix-v1", "V1"), ("matrix-v2", "V2")],
    "Lab": [("lab-v1", "V1"), ("lab-v2", "V2"), ("lab-hands-off-pi", "hands-\noff")],
    "Functional": [("functional-fixed", "fixed"), ("functional-rolling", "rolling"), ("functional-v2", "V2"), ("functional-v3", "V3"),
                   ("functional-v4", "V4")],
}


def fig_versions(runs):
    """Hard organizations with GPT seats: each version in the order it was run, on the three scores."""
    by_key = {run["key"]: run for run in runs}
    fig, axes = plt.subplots(3, len(VERSIONS), figsize=(8.6, 6.2), sharey="row", sharex="col",
                             gridspec_kw={"width_ratios": [max(1.25, len(v)) for v in VERSIONS.values()]})
    for row, (column, error, title) in enumerate((("cv", "se", "Development"), ("heldout", "heldout_se", "One fold held out"),
                                                  ("oos", "oos_se", "Sealed days"))):
        line = axes[row]
        for ax, (organization, versions) in zip(line, VERSIONS.items()):
            _bare(ax, "y")
            values = [by_key[key][column] for key, _ in versions]
            ax.plot(range(len(values)), values, color=LIGHT["hard"], lw=2, zorder=2)
            for x, ((key, _), value) in enumerate(zip(versions, values)):
                spread = by_key[key][error]
                ax.plot([x, x], [value - spread, value + spread], color=LIGHT["hard"], lw=5, solid_capstyle="round", zorder=1)
                ax.plot(x, value, "o", ms=7.5, color=COLOR["hard"], mec="white", mew=1, zorder=3)
                ax.text(x + 0.13, value, signed_plain(value), fontsize=8.2, color=INK, va="center", ha="left", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.8})
            ax.set_xlim(-0.55, len(values) - 0.2)
            ax.set_ylim(-3.2, 7)
            ax.set_yticks([-2, 0, 2, 4, 6], ["−2", "0", "2", "4", "6"])
            ax.set_xticks(range(len(versions)), [short for _, short in versions], fontsize=8.5)
            if row == 0:
                ax.set_title(organization, fontsize=10, color=INK, loc="left", pad=8)
        line[0].set_ylabel(f"{title}\nbps/day", fontsize=9, color=MUTED)
    _save(fig, "versions.png", "GPT-6.2-sol in every seat, hard organizations. " + TAG
          + " The bar around a score is one standard error over days.", bottom=0.03)


def fig_spend(runs):
    """Every run with a final set: its development and its sealed score against what it spent."""
    scored = [run for run in runs if run["cv"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    above, below, left, right = (0, 11, "center"), (0, -12, "center"), (-8, 0, "right"), (8, 0, "left")
    marked = {"cv": {"Flat": above, "Functional V3": below, "Swarm (GPT)": above, "Functional V4": below, "Swarm (Opus)": above},
              "oos": {"Flat": above, "Functional V3": left, "Swarm (GPT)": above, "Functional V4": right, "Swarm (Opus)": right}}
    base = runs[0]["base"]
    for ax, column, title, line in zip(axes, ("cv", "oos"), ("Development score, bps/day", "Score on the sealed days, bps/day"),
                                       (base["dev_bps"], base["oos_bps"])):
        _bare(ax, "y")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.set_xlim(0, 12.6)
        ax.set_ylim(-1.7, 6.7)
        ax.set_yticks([0, 2, 4, 6])
        ax.set_xticks(range(0, 13, 2))
        ax.set_xlabel("Charged tokens spent by the team, millions", fontsize=9, color=MUTED)
        ax.axhline(line, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(0.1, line + 0.1, "baseline", fontsize=8, color=MUTED, va="bottom", ha="left")
        ax.axvline(12, color=REF, lw=1, ls=(0, (1, 3)), zorder=1)
        for run in scored:
            x = million(run["charged"])
            ax.plot(x, run[column], MARKER[run["model"]], ms=8.5 if run["model"] == "GPT-6.2-sol" else 7.5,
                    color=COLOR[run["level"]], mec="white", mew=1.1, zorder=4)
            if run["name"] in marked[column]:
                dx, dy, side = marked[column][run["name"]]
                ax.annotate(run["name"], (x, run[column]), xytext=(dx, dy), textcoords="offset points", fontsize=8.3,
                            color=INK, ha=side, va="center", zorder=5)
    _legend(fig)
    _save(fig, "spend.png", TAG + " The dotted line is the team budget.", top=0.89)


def fig_rounds(runs, paths):
    """From the end of round 1 to the end of the run, one row a run."""
    rows = round_changes(runs, paths)
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    _bare(ax, "x")
    for y, (change, run, path) in enumerate(rows):
        color = COLOR[run["level"]]
        first, last = path[0][2], run["cv"]
        if abs(change) > 1e-9:
            ax.plot([first, last], [y, y], color=LIGHT[run["level"]], lw=4, solid_capstyle="round", zorder=2)
        ax.plot(first, y, "o", ms=10 if abs(change) <= 1e-9 else 7.5, color="white",
                mec=color, mew=1.6, zorder=3)
        ax.plot(last, y, "o", ms=6 if abs(change) <= 1e-9 else 8.5, color=color, mec="white", mew=1, zorder=4)
        ax.text(6.75, y, signed(change) if abs(change) > 1e-9 else "0", fontsize=9, color=INK, va="center", ha="right")
    ax.text(6.75, len(rows) - 0.2, "change", fontsize=8.5, color=MUTED, va="center", ha="right")
    ax.set_xlim(0, 6.8)
    ax.set_xticks(range(7))
    ax.set_ylim(-0.7, len(rows) + 0.2)
    ax.set_yticks(range(len(rows)), [run["name"] for _, run, _ in rows], fontsize=9, color=INK)
    ax.set_xlabel("Development score, bps/day", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK, mew=1.5, label="End of round 1"),
               plt.Line2D([], [], marker="o", ls="", ms=8, color=INK, label="End of the run")]
    handles += [plt.Line2D([], [], marker="s", ls="", ms=7, color=COLOR[level], label=label) for level, label in
                (("hard", "Hard"), ("soft", "Soft, verified"), ("none", "No organization"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=5, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.4)
    _save(fig, "rounds.png", "Development data, 311 days. " + TAG + " Both scores come from the final selection rule: "
          "what the team would have\ndelivered had it stopped after round 1, and what it delivered.", bottom=0.05, top=0.95)


def _levels():
    return [plt.Line2D([], [], marker="s", ls="", ms=7, color=COLOR[level], label=label) for level, label in
            (("hard", "Hard"), ("soft", "Soft, verified"), ("none", "No organization"))]


def fig_budget(runs, paths):
    """Where each run's 12 million tokens went, one bar a run."""
    from matplotlib.patches import Patch
    plt.rcParams["hatch.linewidth"] = 1.0
    lost = nothing(runs, paths)
    rows = [run for run in runs if run["cv"] is None][::-1] + sorted((run for run in runs if run["cv"] is not None), key=lambda r: r["cv"])
    fig, ax = plt.subplots(figsize=(8.6, 7.9))
    _bare(ax, "x")
    for y, run in enumerate(rows):
        color, gone = COLOR[run["level"]], million(lost.get(run["key"], 0))
        first = million(paths[run["key"]][0][1]) if run["cv"] is not None else 0
        later = million(run["charged"]) - first - gone
        ax.barh(y, first, height=0.64, color=color, zorder=2)
        ax.barh(y, later, left=first, height=0.64, color=LIGHT[run["level"]], zorder=2)
        if gone:
            ax.barh(y, gone, left=first + later, height=0.64, facecolor="white", edgecolor=color, hatch="/////", lw=0.9, zorder=2)
            ax.text(13.55, y, f"{gone:.2f}", fontsize=9, color=INK, va="center", ha="right")
    ax.axhline(4.5, color="#c2c2c2", lw=0.8, zorder=1)
    ax.axvline(12, color=REF, lw=1, ls=(0, (1, 3)), zorder=1)
    ax.text(11.9, len(rows) - 0.25, "budget", fontsize=8, color=MUTED, va="bottom", ha="right")
    ax.text(13.55, len(rows) - 0.25, "no factor\ndelivered", fontsize=8, color=MUTED, va="bottom", ha="right", linespacing=1.1)
    ax.set_xlim(0, 13.6)
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylim(-0.7, len(rows) + 0.9)
    ax.set_yticks(range(len(rows)), [run["name"] for run in rows], fontsize=9, color=INK)
    ax.set_xlabel("Charged tokens, millions", fontsize=9, color=MUTED)
    grey = "#6f6f6f"
    handles = [Patch(facecolor=grey, label="Spent through round 1"),
               Patch(facecolor="#cfcfcf", label="Spent after round 1, with a factor from then in the final set"),
               Patch(facecolor="white", edgecolor=grey, hatch="/////", label="Spent, and no factor from it in a delivered set")]
    fig.legend(handles=handles + _levels(), loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, frameon=False, fontsize=8.5,
               handletextpad=0.5, columnspacing=1.6)
    _save(fig, "budget.png", TAG + " Runs with a final set are in the order of the development score; the five below the line "
          "ended without one.\nThe space up to the dotted line was not spent.", bottom=0.05, top=0.93)


# One panel an organization: (title, {run: its label in the panel})
CURVE_PANELS = (
    ("Flat and matrix", {"flat": "Flat", "matrix-v2": "Matrix V2", "matrix-v1": "Matrix V1"}),
    ("Committee", {"committee-v2": "V2", "committee-v1": "V1", "committee-soft-opus": "soft (Opus)",
                   "committee-soft-haiku": "soft (Haiku)", "committee-verified-haiku": "verified (Haiku)"}),
    ("Pods", {"pods-hard-gpt": "hard (GPT)", "pods-hard-opus": "hard (Opus)", "pods-verified-opus": "verified (Opus)",
              "pods-soft-opus": "soft (Opus)"}),
    ("Lab", {"lab-hands-off-pi": "hands-off PI", "lab-v1": "V1", "lab-v2": "V2"}),
    ("Functional", {"functional-v2": "V2", "functional-rolling": "rolling", "functional-v4": "V4", "functional-fixed": "fixed",
                    "functional-v3": "V3"}),
    ("No organization", {"swarm-opus": "Swarm (Opus)", "swarm-recall-gpt": "Swarm, recall (GPT)", "swarm-gpt": "Swarm (GPT)"}),
)


def fig_curves(runs):
    """What each run would have delivered had it stopped at the tokens shown, one panel an organization."""
    by_key, lines = {run["key"]: run for run in runs}, curves()
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.3), sharex=True, sharey=True)
    for ax, (title, labels) in zip(axes.flat, CURVE_PANELS):
        _bare(ax, "y")
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
        for key, points in lines.items():
            if key not in labels:
                ax.plot([million(x) for x, _ in points], [y for _, y in points], color="#dedede", lw=0.9, zorder=1)
        ax.plot([0, 12], [by_key["flat"]["baseline"]] * 2, color=REF, lw=1, ls=(0, (4, 3)), zorder=2)
        ends = []
        for key in labels:
            run, points = by_key[key], lines[key]
            xs, ys = [million(x) for x, _ in points], [y for _, y in points]
            ax.plot(xs, ys, color=COLOR[run["level"]], lw=2, solid_capstyle="round", zorder=3)
            ax.plot(xs[-1], ys[-1], MARKER[run["model"]], ms=7 if run["model"] == "GPT-6.2-sol" else 6, color=COLOR[run["level"]],
                    mec="white", mew=1, zorder=4)
            ends.append([ys[-1], xs[-1], f"{labels[key]}  {ys[-1]:.2f}"])
        ends.sort()
        heights = [end[0] for end in ends]
        for i in range(1, len(heights)):                       # labels at least 0.44 apart, pushed upward
            heights[i] = max(heights[i], heights[i - 1] + 0.44)
        shift = max(0, heights[-1] - 6.2) if heights else 0
        for (y, x, text), height in zip(ends, heights):
            ax.plot([x + 0.3, 12.7], [y, height - shift], color="#b9b9b9", lw=0.7, zorder=2)
            ax.text(12.9, height - shift, text, fontsize=8.2, color=INK, va="center", ha="left")
        ax.set_xlim(0, 19.8)
        ax.set_ylim(0, 6.5)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_yticks(range(0, 7, 2))
    axes[0][0].text(0.15, by_key["flat"]["baseline"] - 0.12, "baseline", fontsize=8, color=MUTED, va="top", ha="left")
    for ax in axes[1]:
        ax.set_xlabel("Charged tokens spent, millions", fontsize=9, color=MUTED, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Development score, bps/day", fontsize=9, color=MUTED)
    _legend(fig)
    _save(fig, "curves.png", "Development data, 311 days. " + TAG + " The final selection rule applied to what a team had "
          "scored by each checkpoint,\nand for a team with a gate to what had been approved by then. Grey lines are the other runs.",
          bottom=0.05, top=0.92)


def fig_gates(runs):
    """The runs with a gate: the set they delivered against the set chosen with every reviewed candidate let in."""
    held = held_without_gate()
    rows = sorted(table_gate(runs)[1], key=lambda r: -round(r["cv"] - r["without_gate"], 4))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True)
    for ax, title in zip(axes, ("Development score, bps/day", "One fold held out, bps/day")):
        _bare(ax, "x")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.set_xlim(-3, 8.3)
        ax.set_xticks([-2, 0, 2, 4, 6], ["−2", "0", "2", "4", "6"])
        ax.text(8.25, len(rows) - 0.3, "gate − no gate", fontsize=8, color=MUTED, va="center", ha="right")
    for y, run in enumerate(rows):
        for ax, kept, opened in ((axes[0], run["cv"], run["without_gate"]), (axes[1], run["heldout"], held.get(run["key"]))):
            color = COLOR[run["level"]]
            if opened is not None:
                ax.plot([kept, opened], [y, y], color=LIGHT[run["level"]], lw=4, solid_capstyle="round", zorder=2)
                ax.plot(opened, y, "o", ms=7.5, color="white", mec=color, mew=1.6, zorder=3)
                ax.text(8.25, y, signed(kept - opened), fontsize=9, color=INK, va="center", ha="right")
            ax.plot(kept, y, "o", ms=8, color=color, mec="white", mew=1, zorder=4)
    axes[0].set_ylim(-0.7, len(rows) + 0.2)
    axes[0].set_yticks(range(len(rows)), [run["name"] for run in rows], fontsize=9, color=INK)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=INK, label="With the gate, as delivered"),
               plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK, mew=1.5, label="Every reviewed candidate let in")]
    fig.legend(handles=handles + _levels()[:2], loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=4, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.4)
    _save(fig, "gates.png", TAG + " For the three charter runs the set with everything let in was scored on the development "
          "data only.", top=0.92)


if __name__ == "__main__":
    runs, paths, repeated = load()
    printed = tables(runs, paths, repeated)
    print(numbers(runs, paths, repeated))
    for name, table in printed.items():
        print(f"\n{name}\n{table}")
    fig_lead(runs, paths)
    fig_sealed(runs)
    fig_versions(runs)
    fig_levels(runs)
    fig_spend(runs)
    fig_budget(runs, paths)
    fig_curves(runs)
    fig_rounds(runs, paths)
    fig_gates(runs)
    print(f"\nwrote the nine figures to {OUT}")
