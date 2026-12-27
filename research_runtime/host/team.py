"""Seat-private work hints and aggregate developer demand on the existing channel."""
from collections import Counter
from pathlib import Path
import re
import shlex
import sys

from orchestrator.org import prompts
from orchestrator.org.scheduler import OrgScheduler
from research_runtime.private_reuse import History, private_hint, scan_work

BASE_PROMPT = prompts.prompt
SUPPORT_PROMPT = prompts.support_prompt
PROJECT = Path(__file__).resolve().parents[2]

WORKER = """## Research support

Check research_tools in your brief before writing another utility. Use qr-python and inspect
the docstrings in research_runtime.stats. Verify missing values, labels and timing on a small case.
Extract recurring logic into your own importable module when useful. Keep one-off scripts separate
and submitted factors standalone. Never import an unreviewed script. Helper names used successfully
may be reported at interpreter exit, with no inputs or outputs.

A research_checkpoint in a command result is advisory. A careful negative result matters. Save
the reason, next discriminating test and stopping rule privately. You may include
'qr-research checkpoint EVIDENCE DECISION' in your next command. Choose negative, inconclusive,
promising or blocked, and continue, pivot or stop. This cannot extend your budget or count as work."""
OPTIONAL = """Review research_tools.suggested first. These are optional matches. For a repeated
generic gap, request a JSON-only function early even if you must keep working independently.
If a suggested tool would not help, you can include 'qr-research skip NAME REASON' with your next
command. Choose already_local, poor_fit, setup_cost or unsafe. Report an actual attempt via
qr-toolbox feedback instead. No extra calls just to fill in reports."""
DIRECTOR = """Use toolbox.demand to distinguish existing support, missing utilities and setup costs.
Repeated definitions may reflect different requirements. Built-in array math stays local. Ask for
a shared pure function only with a specific reusable need and intended users. Name the applicable
helper in their directions. Each support dispatch needs at least 50000 charged tokens left.
If funding initial work and later requests, plan for the first cost PLUS that floor, within
toolbox.maximum. Zero is valid. Silence alone is inconclusive."""
SUPPORT = """The anonymous aggregate in org.toolbox.demand describes possible duplication.
Check existing built-ins first. Prioritize pending requests with multiple users and specify
the target roles in your usage text. Keep the existing publication limits."""

MATH = {
    "residual(y,*xs,min_obs=30)": "OLS with intercept on aligned finite Series, original y index",
    "weighted_mean(x,weights)": "row means of aligned frames with a positive usable weight sum",
    "rank(x)": "percentile rank minus 0.5, across columns per row for frames",
    "trailing_mean(x,window,min_periods)": "ordered rows, excludes the current row",
}


def prompt(rules, agent, budget_policy="fixed", shared_runtime=False):
    text = BASE_PROMPT(rules, agent, budget_policy, shared_runtime)
    desk = rules.template.knob.get("developer_tools")
    if agent in rules.workers:
        return text + "\n\n" + WORKER + ("\n" + OPTIONAL if desk else "")
    if desk:
        # Drop the old experiment's specific suggestion to build a formatting tool.
        text = text.replace("Two testers previously built separate utilities to fit result\n"
                            "notes into the same character limit. Decide whether a common utility for this "
                            "or another recurring need\nis worthwhile. ", "")
        return text + "\n\n" + DIRECTOR
    return text


def support_prompt():
    return SUPPORT_PROMPT() + "\n\n" + SUPPORT


def match_tools(org, agent, catalog):
    directives = org.get("directive") or []
    if isinstance(directives, dict):
        directives = [directives]
    mentions = {word for d in directives for word in re.findall(r"\w+", d["text"])}
    ranked = []
    for tool in org["toolbox"]["tools"]:
        name = tool["name"]
        users = catalog["tickets"][name]["requesters"]
        if name in mentions:
            ranked.append((0, name, "directive"))
        elif agent in users:
            ranked.append((1, name, "your request"))
        elif re.search(r"\b" + re.escape(org["seat"]) + r"s?\b", tool["text"], re.I):
            ranked.append((2, name, "role in usage"))
    return [{"name": name, "match": reason} for _, name, reason in sorted(ranked)[:4]]


def install_client(directory):
    tool = directory / "qr-research"
    tool.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(PROJECT))} exec '
                    f'{shlex.quote(sys.executable)} -m research_runtime.client "$@"\n')
    tool.chmod(0o700)


class ResearchScheduler(OrgScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = {a: History() for a in self.researchers}
        self.copies = {a: Counter() for a in self.researchers}

    def _make_broker(self):
        if self.tools_dir:
            install_client(self.tools_dir)
        return super()._make_broker()

    def _brief_extra(self, broker, agent):
        extra = super()._brief_extra(broker, agent)
        hints = {"from research_runtime import stats": MATH}
        previous = private_hint(scan_work(self.workdirs[agent]))
        if previous:
            hints["private"] = previous
        if self.developer_tools:
            hints["suggested"] = match_tools(extra["org"], agent, broker.toolbox.export())
            broker.log("research_suggestions", agent=agent, round=broker.round, suggested=hints["suggested"])
        extra["research_tools"] = hints
        return extra

    def _session(self, broker, endpoint, phase, agent, *args, **kwargs):
        result = super()._session(broker, endpoint, phase, agent, *args, **kwargs)
        if self.developer_tools and phase == "research":
            # One writer per seat. Read only closed snapshots, never another live workdir.
            summary = scan_work(result.transcript.parent / "work", seen=self.history[agent])
            for row in summary["duplicates"]:
                self.copies[agent][row["kind"]] += row["new_copies"]
        return result

    def _seat_brief(self, broker, agent, phase):
        brief = super()._seat_brief(broker, agent, phase)
        if self.developer_tools and phase in {"support", "direct"}:
            # Only at phase boundaries. Never forward a path, function name, code or result.
            box = brief["org"]["toolbox"] if phase == "support" else brief["toolbox"]
            catalog = broker.toolbox.export()
            box["demand"] = {
                "cumulative_extra_definitions_by_kind": dict(sum(self.copies.values(), Counter())),
                "builtins": list(MATH), "process_reports": dict(broker.calls),
                "unique_fetchers": {k: len(v["fetches"]) for k, v in catalog["tools"].items()},
                "skips": {k: dict(v) for k, v in broker.skips.items()},
                "minimum_service_tokens": self.manager_min_tokens,
            }
        return brief
