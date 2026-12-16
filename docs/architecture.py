"""Architecture diagram for DESIGN.md. Run: python docs/architecture.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SURF, INK, INK2, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#b9b8b3"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9.5})

fig, ax = plt.subplots(figsize=(13, 7.4), facecolor=SURF)
ax.set_xlim(0, 130); ax.set_ylim(0, 74); ax.axis("off")


def zone(x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=color + "10", ec=color, lw=1.4))
    ax.text(x + 1.5, y + h - 2.2, title, fontweight="bold", color=color, fontsize=10.5, va="top")
    ax.text(x + 1.5, y + h - 5.0, sub, color=INK2, fontsize=8.5, va="top")


def box(x, y, w, h, title, lines=(), color=INK2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=color, lw=1.1))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontweight="bold", color=INK)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.4 - 2.5 * k, s, ha="center", va="top", color=INK2, fontsize=8.3)


def arrow(x0, y0, x1, y1, label="", color=INK2, dy=1.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", fontsize=8, color=color)


# zones = OS accounts
zone(2, 8, 38, 60, "agent host: agents", "own workdir each; per-session token", ORANGE)
zone(46, 8, 54, 60, "agent host: harness", "the program: only writer of shared state", BLUE)
zone(106, 8, 22, 60, "scoring host", "no agents ever run here", RED)

# agents
box(6, 46, 30, 11, "Lead  (Opus)", ["plan -> review -> select <= 32", "budget L, same for every N"], ORANGE)
for k in range(4):
    box(6 + k * 7.6, 30, 6.6, 9, f"R{k + 1}", ["Sonnet"], ORANGE)
ax.text(21, 27.5, "N researchers, budget B each (N = 1, 2, 4, 8)", ha="center", fontsize=8.3, color=INK2)
box(6, 12, 30, 10, "CLI tools on PATH", ["qr-evaluate  qr-submit  qr-library", "qr-post  qr-assign  qr-select"])
arrow(21, 46, 21, 39.2, "", ORANGE)
ax.text(22.2, 42, "assignments (JSON)", fontsize=8, color=ORANGE)
arrow(21, 30, 21, 22.2)

# harness
box(50, 45, 22, 12, "Scheduler", ["rounds + barrier", "snapshot at round start", "budgets, safety stop"], BLUE)
box(75, 45, 22, 12, "Agent adapter", ["claude -p | codex exec | fake", "meters cost, kills at budget"], BLUE)
box(50, 26, 22, 14, "Broker", ["job queue, fair share", "library + board", "trial ledger (K tries)", "events.jsonl"], BLUE)
box(75, 26, 22, 14, "qrbase", ["DayView (bars to 14:59)", "perturbation check +", "static scan on submit", "evaluate: fixed LightGBM CV"], BLUE)
box(50, 10, 47, 11, "Development store (copy)  2025-01-02 to 2026-07-31", ["memory-mapped minute bars, universe, sector, shares, target", "read-only to agents; the only market data here"], AQUA)
arrow(72, 51, 75, 51)
arrow(50, 51.5, 36, 51.5)
ax.text(43, 47, "sessions\n+ brief", ha="center", fontsize=8, color=BLUE)
arrow(36, 17, 50, 30)
ax.text(43, 12.5, "tool calls\n(localhost)", ha="center", fontsize=8, color=INK2)
arrow(72, 33, 75, 33)
arrow(86, 26, 86, 21.2)
arrow(61, 40, 61, 45, "", BLUE)

# scorer
box(108, 45, 18, 13, "Sealed scoring", ["once, after all trials", "every arm, baseline,", "diagnostic"], RED)
box(108, 27, 18, 12, "Out-of-sample", ["Aug-Oct 2026", "stays on this host"], RED)
box(108, 10, 18, 11, "Data lake", ["build_data.py", "builds both stores"], RED)
arrow(117, 21, 117, 27)
arrow(117, 39, 117, 45)
arrow(108, 15.5, 97, 15.5)
ax.text(102.5, 17, "dev copy", ha="center", fontsize=8, color=INK2)
ax.text(102.5, 12.4, "one way", ha="center", fontsize=8, color=INK2)
arrow(97, 37, 108, 51)
ax.text(102, 36, "final sets\n(git)", ha="center", fontsize=8, color=INK2)

ax.text(2, 71.5, "AlphaLadder: who runs what", fontsize=13, fontweight="bold", color=INK)
ax.text(2, 3.5, "Two machines, one user account each. Agents change shared state only through the broker; "
        "out-of-sample data exists only on the scoring host, where no agent ever runs.", fontsize=8.8, color=INK2)
fig.savefig(__file__.replace(".py", ".png"), dpi=150, facecolor=SURF, bbox_inches="tight")
