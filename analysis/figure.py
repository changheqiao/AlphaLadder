"""The four-panel result figure, drawn from program outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.trial_stats import group_runs


def figure(results, path, noise=None):
    groups = group_runs(results["runs"])
    n_values = sorted(n for name, n in groups if name == "lead")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.ravel()
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.set_xlabel("Researchers (N)")
    a.set(title="A  Sealed performance", ylabel="PnL bps/day (before costs)")
    b.set(title="B  Development and sealed performance", ylabel="PnL bps/day (before costs)")
    c.set(title="C  Search volume", ylabel="Count / trial")
    d.set(title="D  Multiple-testing adjustment", ylabel="PnL bps/day (before costs)")

    def line(axis, values, label, **kwargs):
        if values:
            x, y = zip(*values)
            axis.plot(x, y, marker="o", label=label, **kwargs)

    for label, text, color in (("lead", "Team", "#24679c"), ("matched", "Compute-matched", "#d26b2a")):
        points = sorted((n, runs) for (name, n), runs in groups.items() if name == label)
        line(a, [(n, np.mean([run["score"]["pnl_bps"] for run in runs])) for n, runs in points], text, color=color)
        for n, runs in points:
            scores = [run["score"]["pnl_bps"] for run in runs]
            a.scatter([n] * len(scores), scores, color=color, alpha=0.45, s=24)
    for name, result in results["baselines"].items():
        a.axhline(result["pnl_bps"], linewidth=0.9, linestyle=":", label=name.replace("_", " "))
    for key, label in [("cv", "Development CV"), ("score", "Sealed"), ("pool_score", "Pool diagnostic")]:
        line(b, [(n, np.mean([run[key]["pnl_bps"] for run in groups["lead", n]])) for n in n_values], label)
    if noise:
        by_k = {row["attempts"]: row["pnl_bps"] for row in noise}
        noise_points = []
        for n in n_values:
            counts = [run["evaluate_calls"] + run["submissions"] for run in groups["lead", n]]
            sampled = [by_k[k] for k in counts if k in by_k]
            if sampled:
                noise_points.append((n, np.mean(sampled)))
        line(b, noise_points, "Best of K noise draws", linestyle=":")
    for key, label in (("evaluate_calls", "Evaluate calls"), ("distinct_factors", "Distinct factors")):
        line(c, [(n, np.mean([run[key] for run in groups["lead", n]])) for n in n_values], label)
    duplicates = [(n, np.mean([entry["max_abs_corr"] for run in groups["lead", n]
                                for entry in run["factors"].values()])) for n in n_values
                  if any(run["factors"] for run in groups["lead", n])]
    if duplicates:
        right = c.twinx()
        right.set(ylabel="Mean max |correlation|", ylim=(0, 1))
        line(right, duplicates, "Factor correlation", color="#575757", linestyle=":")
    fixed = sorted(n for name, n in groups if name == "fix" and ("lead", n) in groups)
    if fixed:
        x = np.arange(len(fixed))
        for i, (name, label) in enumerate((("lead", "Original"), ("fix", "Adjusted"))):
            d.bar(x + (i - 0.5) * 0.36,
                  [np.mean([run["score"]["pnl_bps"] for run in groups[name, n]]) for n in fixed],
                  width=0.36, label=label)
        d.set_xticks(x, fixed)
    else:
        d.text(0.5, 0.5, "Awaiting paired trials", transform=d.transAxes, ha="center")
    for axis in (a, b, c):
        ticks = sorted({n for _, n in groups})
        if ticks:
            axis.set_xscale("log", base=2)
            axis.set_xticks(ticks, ticks)
    for axis in axes.ravel():
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=8, loc="best")
    if results["rehearsal"]:
        fig.suptitle("Scoring rehearsal")
    fig.savefig(path, dpi=150)
    plt.close(fig)
