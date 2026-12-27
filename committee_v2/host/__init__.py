"""Committee V2 bindings, local to a dedicated sweep process."""
from contextlib import contextmanager
from types import SimpleNamespace

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, scheduler, sweep, template
from review_teams import host
from review_teams.host import audit as legacy_audit
from . import audit as stage_audit
from .team import CommitteeBroker, CommitteeScheduler, ScriptedCommittee, prompt


def design(name="committee"):
    if name != "committee":
        raise ValueError("This profile is for Committee only")
    text = template.load(name).text
    # 3 reviewers x 2 rounds x 150,000 = 900,000 out of 12,000,000.
    for old, new in (("0.94", "0.925"), ("0.06", "0.075")):
        key = f"budget_share = {old}\n"
        if text.count(key) != 1:
            raise ValueError("Committee budget shares changed. Recheck the V2 allocation.")
        text = text.replace(key, f"budget_share = {new}\n")
    return template.parse(text)


def run(args):
    if args.templates != ["committee"] or len(args.seeds) != 1 or args.spend_cap != 12_000_000:
        raise ValueError("Use one Committee seed with --spend-cap 12000000")
    return host.run(args)


@contextmanager
def installed():
    """Use the same pinned design for the scheduler and the independent decision audit."""
    with host.installed():
        source = SimpleNamespace(NAMES=("committee",), load=design)
        bindings = [
            (sweep, "run", run),
            (sweep, "templates", source),
            (sweep, "OrgScheduler", CommitteeScheduler),
            (scheduler, "OrgBroker", CommitteeBroker),
            (sweep, "PipedScriptedOrg", ScriptedCommittee),
            (legacy_audit, "template", source),
            (legacy_audit, "report", stage_audit.report),
            (prompts, "prompt", prompt),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "committee_v2/host")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "committee_v2")),
            (adaptive, "RUNTIME", None),
        ]
        previous = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in bindings]
        try:
            for obj, attr, value in bindings:
                setattr(obj, attr, value)
            adaptive.RUNTIME = "committee-v2-vote-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, attr, value in reversed(previous):
                setattr(obj, attr, value)


def main(argv=None):
    with installed():
        return sweep.main(argv)
