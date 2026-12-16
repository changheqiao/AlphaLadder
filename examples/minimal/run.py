"""The whole pipeline on synthetic data, with a scripted researcher in place of the model: no API key, no cost.

    python examples/minimal/run.py [--output runs/minimal]

1. Write a synthetic store: minute bars for 30 made-up tickers over 16 sessions, with a signal planted in the
   15:00-to-close return.
2. Climb the first four rungs of the collaboration ladder. The same two-agent team runs each design for two
   rounds, with the same seed and the same token budget; only what an agent sees and how its work counts
   change, as in the real experiments:
       L0 isolated         its own work only
       L1 shared_library   + the team's library at each round's start (best set, strongest, most distinct)
       L2 shared_board     + a board of findings, dead ends and ideas from earlier rounds
       L3 shared_ledger    + a ledger of every submission, written by the harness, and a novelty gate
3. Seal the four trials into one manifest: the exact factor code and final sets, hashed.
4. Score the manifest once on sessions the trials never saw (a rehearsal: the last sessions of the store).
5. Write the results page.

Each round the scripted researcher submits a known idea (one of the ten baseline factors) and an idea of its own
(the baseline's momentum plus a fixed per-stock perturbation, so it carries the same signal more noisily). Where it
can see the team's library, it also submits a rescaled copy of a teammate's factor that builds on it. Where there
is a board, it posts a finding. It nominates whatever was accepted. The L3 novelty gate refuses the known idea and
the copy (|corr| > 0.7 with the baseline or the library), so on this one-signal store L3 keeps only the noisier
idea. The numbers say nothing about real agents: they show what each rung adds. L4 (a reviewer seat) and L5 (a lead with engineers) need scripts for those roles, which
tests/test_review_team.py and tests/test_lead_team_v2.py have. To run real agents, see examples/minimal/README.md.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.factors import TEN_FACTORS  # noqa: E402
from orchestrator.adapter import FakeAdapter, SessionResult  # noqa: E402
from orchestrator.scheduler import Scheduler, Trial  # noqa: E402
from orchestrator.token_sweep import PROTOCOL_SEEDS  # noqa: E402
from qrbase import pipeline  # noqa: E402
from qrbase.cv import Evaluator  # noqa: E402
from qrbase.fixture import create_fixture  # noqa: E402
from qrbase.model import FixedModel  # noqa: E402

DESIGNS = (("L0", "isolated"), ("L1", "shared_library"), ("L2", "shared_board"), ("L3", "shared_ledger"))
NAMES = sorted(TEN_FACTORS)
FAMILY = {"open_to_1500": "momentum", "first_30m": "momentum", "return_30m": "reversal",
          "overnight_gap": "gap_overnight", "prior_return_1d": "reversal", "seasonal_last_hour": "time_of_day",
          "sector_relative": "sector_relative", "volatility": "volatility", "relative_volume": "volume_liquidity",
          "size": "size_value"}
SESSIONS, HELD_OUT = 16, 4          # synthetic sessions, and how many of the last ones the scorer holds out
ROUNDS, AGENTS = 2, 2
RESCALED = "\n\n_base = factor\n\n\ndef factor(day):\n    return {k: 2.0 * v for k, v in _base(day).items()}\n"
OWN_IDEA = """

_momentum = factor


def factor(day):
    \"\"\"Momentum to 15:00 plus a fixed pseudo-random perturbation per stock and day (salt SALT).\"\"\"
    out = {}
    for ticker, value in _momentum(day).items():
        h = SALT
        for c in day.date + ticker:
            h = (h * h + ord(c) * 7919 + SALT) % 1000003
        out[ticker] = value + 0.05 * (h % 1000 / 1000 - 0.5)
    return out
"""


class ScriptedResearcher(FakeAdapter):
    """Stands in for the model in every researcher session and spends its whole session budget."""
    paid = True

    def __init__(self, visibility):
        super().__init__(self._script)
        self.visibility = visibility

    def _submit(self, session, tool, name, source, builds_on=()):
        path = session.workdir / f"{name}.py"
        path.write_text(source)
        extra = ["--builds-on", *builds_on] if builds_on else []
        if self.visibility == "shared_ledger":         # the ledger asks every submission what it expects and why
            family = "momentum" if name.startswith("own_idea") else FAMILY.get(name.removesuffix("_x2"), "other")
            extra += ["--hypothesis", f"{name} ranks stocks on the 15:00-to-close return", "--family", family]
        return tool("submit", str(path), "--name", name, "--why", "Scripted example.", *extra, "--wait")

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        number = session.brief.get("round", {}).get("number", 1)
        agent = int(session.agent[1:])
        known = NAMES[(agent * 3 + number) % len(NAMES)]
        ideas = [(known, TEN_FACTORS[known] + f"\n# {session.agent}, round {number}\n", ()),
                 (f"own_idea_{agent}_{number}", TEN_FACTORS["open_to_1500"] + OWN_IDEA.replace("SALT", str(10 * agent + number)), ())]
        visible = [row for row in (session.brief.get("team") or {}).get("factors", []) if "source" in row]
        if visible:                                     # L1 and up: build on a factor from the team's library
            ideas.append((f"{visible[0]['name']}_x2", visible[0]["source"] + RESCALED, (visible[0]["id"],)))
        accepted = []
        for name, source, builds_on in ideas:
            response = self._submit(session, tool, name, source, builds_on)
            if response.get("status") == "failed":      # the L3 novelty gate, for example
                print(f"    {session.agent}, round {number}, {name}: {response.get('error')}")
            else:
                accepted.append(response["factor_id"])
        if self.visibility in ("shared_board", "shared_ledger"):
            tool("post", f"{known} looks stable across folds.", "--kind", "finding")
        if self.visibility == "shared_ledger":
            tool("ledger")
        if accepted:
            tool("select", *accepted)

    def run(self, session, request):
        super().run(session, request)
        used = session.soft_budget or session.token_budget
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "token_budget", True)


def command(*argv):
    """Run one of the harness's command-line tools, as you would from the shell."""
    print("$ python -m " + " ".join(str(a) for a in argv))
    subprocess.run([sys.executable, "-m", *map(str, argv)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "minimal")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists():
        shutil.rmtree(out)                              # the example always starts fresh
    out.mkdir(parents=True)

    print("1. Synthetic store")
    store = create_fixture(out / "store", days=SESSIONS)
    engine = Evaluator(pipeline.load_data("dev", root=store, verify=True), FixedModel(), out / "cache")

    print(f"2. The ladder, L0 to L3: {AGENTS} agents, {ROUNDS} rounds, seed {PROTOCOL_SEEDS[0]}")
    trials = {}
    for level, visibility in DESIGNS:
        print(f"  {level} {visibility}")
        scheduler = Scheduler(Trial(structure="token_team", n=AGENTS, rounds=ROUNDS, seed=PROTOCOL_SEEDS[0]), engine,
                              FakeAdapter(), out / "trials" / level, jobs=1, token_budget=ROUNDS * 300_000,
                              visibility=visibility)
        scheduler.adapter = ScriptedResearcher(visibility)
        trials[level] = (scheduler.directory, scheduler.run())

    print("3. Seal the four trials into one manifest")
    manifest = out / "manifest.json"
    command("score.manifest", *(directory for directory, _ in trials.values()), "--output", manifest)
    sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()

    print(f"4. Score it once on the last {HELD_OUT} sessions, which the trials never saw")
    first = json.loads((store / "store.json").read_text())["dates"][-HELD_OUT]
    scores = out / "scores.json"
    command("score.score_oos", "--manifest", manifest, "--sha256", sha256, "--development", store,
            "--rehearse-from", first, "--output", scores)

    print("5. Results page")
    command("analysis.results_page", scores, "--output", out / "report")

    held_out = json.loads(scores.read_text())["runs"]
    print(f"\n{'design':<20} {'accepted':>8} {'refused':>7} {'builds on':>9} {'posts':>5} {'final set':>9} "
          f"{'dev CV':>8} {'held out':>8}")
    for level, visibility in DESIGNS:
        directory, result = trials[level]
        stats = result["collaboration"]
        refused = (stats.get("ledger") or {}).get("refused_near_copy", 0)
        oos = held_out[directory.name]["score"]["pnl_bps"]
        print(f"{level + ' ' + visibility:<20} {stats['accepted_factors']:>8} {refused:>7} {stats['builds_on_teammate']:>9} "
              f"{sum(stats['board_posts'].values()):>5} {len(result['final_set']):>9} {result['cv']['pnl_bps']:>8.2f} "
              f"{oos:>8.2f}")
    print("\nbps a day before costs. accepted: factors in the team library; refused: near-copies the L3 gate "
          "turned away;\nbuilds on: submissions that develop a teammate's factor; posts: board posts.")
    print(f"Everything is in {out}; open {out / 'report' / 'index.html'} for the results page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
