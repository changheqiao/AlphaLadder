"""Low-intervention PI in the existing two-round Lab, scoped to one interpreter."""
from contextlib import contextmanager

import lab_delivery
from lab_v2.host import prompts
from orchestrator import trajectory
from orchestrator.org import adaptive, sweep


OPEN = """You are a hands-off Lab PI. Eight independent researchers own their research.
Your job is to notice overlap and leave room for discovery. At opening use qr-direct
with the seats format for all eight seats, r01 through r08. Give each seat one short,
distinct, optional area of interest based on starting_points and any previous feedback.
The first 100 characters are shared. Let the researcher choose the question, method,
pace and whether to continue, change direction or stop. Say this freedom is theirs.
Only flag clear duplication of a colleague's work. Do not assign a hypothesis, factor,
window, control, diagnostic, quota or stopping rule. The common reference folds are
already provided. Deliver the eight messages promptly and end when accepted."""

REVIEW = """You are a hands-off Lab PI. Read meeting.reports and verified_jobs. Use the
supplied evidence only. No scoring, trading or file inspection. Your allowed shell
commands are qr-budget and qr-lab. Give one assessment per researcher, including quiet
seats. Recognize informative negative results and uncertainty. Assess the work on its
merits without grading compliance with suggestions or rewarding raw volume.
In addition to round and stage supply feedback, an object keyed by all eight seat IDs
r01 through r08. Each value has assessment (promising, negative, inconclusive, or
insufficient), comment (max 200 characters, one brief evidence-specific observation)
and direction (max 160 characters). A missing report or null ref requires insufficient.
Use direction to reflect that person's own interest or open question in a few words.
Keep each direction distinct and nonempty. Acknowledge a possible overlap if needed.
Leave all choices to the researcher. Do not prescribe tests, parameters, controls,
new assignments, deadlines, quotas or decisions to stop. Do not turn a researcher's
own proposal into an instruction."""

CLOSE = """At closing omit speaker and reason. Acknowledge what changed since midpoint
and what remains uncertain. The researcher owns any future decision."""


@contextmanager
def installed():
    """Change only the PI's opening, midpoint and closing text. Keep the delivery fix."""
    with lab_delivery.installed():
        saved = (prompts.OPEN, prompts.REVIEW, prompts.CLOSE, trajectory.CODE_DIRS,
                 sweep.HIDDEN_IN_CHECKOUT, adaptive.RUNTIME)
        try:
            prompts.OPEN, prompts.REVIEW, prompts.CLOSE = OPEN, REVIEW, CLOSE
            trajectory.CODE_DIRS = (*trajectory.CODE_DIRS, "lab_autonomy")
            sweep.HIDDEN_IN_CHECKOUT = (*sweep.HIDDEN_IN_CHECKOUT, "lab_autonomy")
            adaptive.RUNTIME = "lab-autonomy-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            (prompts.OPEN, prompts.REVIEW, prompts.CLOSE, trajectory.CODE_DIRS,
             sweep.HIDDEN_IN_CHECKOUT, adaptive.RUNTIME) = saved
