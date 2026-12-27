"""The pods organization at two levels, bound for one sweep process on top of the Swarm program.

    hard       the program carries the organization out. That is the pods cell of 2026-12-21
               (`review_teams`), and it is not this package.
    soft       the organization is a section of every member's prompt, the charter, and the
               program does nothing about it. The program is the Swarm's: one shared budget,
               the same tools for every member, no seat that the program knows of.
    verified   as soft, with one check that is not left to the members: a submitted factor and
               the CIO's budget decision count only if they pass the charter's rules.

What differs from the Swarm cell (`swarm`), and nothing else:
- nine members in place of eight, so that the team has the pods team's nine seats;
- in the prompt, the paragraph that tells the members to organize themselves is replaced by the
  charter (`charter.rules.text`);
- at the verified level the broker runs the check (`charter.rules.Record`) before it admits a
  submission or delivers an ALLOCATION message, and the charter has one more paragraph saying so.

Scheduler, pool, seat commands and, at the soft level, the broker are the Swarm's own. The check
adds no seat command and nothing to a brief.

With `--rehearse` the scripted team acts as the charter says, and with `--rehearse probe` some
seats also try what the charter rules out (`team.rehearsal_class`).

    python -m charter soft     --templates swarm --bindings hard --division open --rounds 2 --token-budget 1455000 ...
    python -m charter verified --templates swarm --bindings hard --division open --rounds 2 --token-budget 1455000 ...

A launcher of its own installs the layer with `charter.host.installed(level)`; the template and
the prompt it then loads are the ones the cell runs with.
"""
from contextlib import contextmanager
from functools import partial
import sys
from types import SimpleNamespace

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, scheduler, sweep, template
from swarm import host as swarm
from charter import rules
from .team import broker_class, rehearsal_class

ORGANIZE = "## Organize yourselves\n"
LAST = "There are no assigned jobs, reporting lines or approval steps.\n"
NEEDS = "--templates swarm --rounds 2 --division open"


def design(level, token_budget=rules.SEAT, name="swarm"):
    """The Swarm's design at nine seats. The knob records the charter, its level and the
    allocation the charter states, so the template and the prompt are whole as soon as the layer
    is installed, before any plan is read."""
    if name != "swarm" or level not in rules.LEVELS:
        raise ValueError("Expected swarm at the soft or the verified level")
    text, seats = template.load("flat").text, len(rules.MEMBERS)
    for old, new in (('name = "flat"', 'name = "swarm"'), ("workers = 8", f"workers = {seats}"),
                     ("count = 8", f"count = {seats}")):
        if text.count(old) != 1:
            raise ValueError("The flat template changed; review the charter's team")
        text = text.replace(old, new)
    knob = ["self_organized = true", "initial_seats = 1", "shared_pool = true", 'charter = "pods"',
            f'charter_level = "{level}"', f"charter_allocation = {rules.allocation(token_budget * seats)}"]
    return template.parse(text + "\n[knob]\n" + "\n".join(knob) + "\n")


def prompt(base, level, org, agent, budget_policy="fixed", shared_runtime=False):
    text = base(org, agent, budget_policy, shared_runtime)
    start, end = text.find(ORGANIZE), text.find(LAST)
    if text.count(ORGANIZE) != 1 or text.count(LAST) != 1 or end < start:
        raise ValueError("The Swarm prompt changed; review where the charter goes")
    tokens = org.template.knob.get("charter_allocation")
    if org.template.knob.get("charter_level") != level or type(tokens) is not int:
        raise ValueError("Not this layer's design: the charter needs its level and allocation")
    return text[:start] + rules.text(agent, tokens, level) + text[end + len(LAST):]


def run(base, token_budget, args):
    if (args.templates != ["swarm"] or args.rounds != rules.ROUNDS or args.division != "open"
            or args.token_budget != token_budget):
        raise ValueError(f"Use {NEEDS} --token-budget {token_budget}, as the layer was installed")
    return base(args)


def report(base, directory, notes, **kwargs):
    """After a cell: the Swarm's own reports, then this package's record of the organization."""
    result = base(directory, notes, **kwargs)
    if (directory / "summary.json").is_file():
        try:
            from .audit import report as record
            outcome = record(directory, directory / "behavior/charter")
            if not outcome["consistent"]:
                raise ValueError("; ".join(outcome["problems"][:3]))
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Charter audit: {type(exc).__name__}: {exc}"[:300])
    return result


@contextmanager
def installed(level, token_budget=rules.SEAT):
    """One sweep owns this interpreter. Every binding is restored on exit. `token_budget` is the
    sweep's --token-budget; the charter states its allocations from it."""
    if level not in rules.LEVELS:
        raise ValueError(f"Unknown level {level!r}; choose from {rules.LEVELS}")
    with swarm.installed():
        bindings = (
            (sweep, "run", partial(run, sweep.run, token_budget)),
            (sweep, "templates", SimpleNamespace(NAMES=("swarm",), load=partial(design, level, token_budget))),
            (prompts, "prompt", partial(prompt, prompts.prompt, level)),
            (sweep, "PipedScriptedOrg", rehearsal_class(sweep.PipedScriptedOrg)),
            (sweep, "behavior_result", partial(report, sweep.behavior_result)),
            *([(scheduler, "OrgBroker", broker_class(scheduler.OrgBroker))] if level == "verified" else []),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "charter")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "charter")),
            (adaptive, "RUNTIME", None),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = f"charter-{level}-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in rules.LEVELS:
        print(f"python -m charter LEVEL [sweep options], LEVEL one of {', '.join(rules.LEVELS)}", file=sys.stderr)
        return 2
    words = [word.split("=", 1)[1] if "=" in word else following
             for word, following in zip(argv, [*argv[1:], None]) if word.split("=")[0] == "--token-budget"]
    with installed(argv[0], *([int(words[-1])] if words and words[-1] and words[-1].isdigit() else [])):
        return sweep.main(argv[1:])
