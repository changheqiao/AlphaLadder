"""Versioned submission instructions for future Lab trials, preserving V2 for replay."""
from contextlib import contextmanager

from lab_v2 import host
from lab_v2.host import prompts
from orchestrator import trajectory
from orchestrator.org import adaptive, sweep


COMMAND = "qr-lab - <<'LAB_MESSAGE'"
CHANNEL = f"""Submit through the foreground command tool. First use tool search with the
exact query "run shell command terminal exec" to find qr_foreground.run
(mcp__qr_foreground, function run). If necessary search "qr_foreground run".
qr-lab and qr-budget are shell commands available inside run. Searching for them
as standalone tools will not locate the command channel.
Call run once with timeout_seconds=60 and this multiline command. Replace the
middle line with your complete JSON object. Keep the quoted delimiter.
{COMMAND}
<one JSON object>
LAB_MESSAGE
Confirm exit_code=0 and the JSON receipt with accepted=true and matching round
and stage. A JSON object in the final reply does not submit anything. If rejected,
correct the error and resubmit through run. End immediately after acceptance."""


def phase_prompt(phase):
    instructions = {"midpoint": prompts.REVIEW + "\n" + prompts.MID,
                    "seminar": prompts.TALK, "closing": prompts.REVIEW + "\n" + prompts.CLOSE}
    body = instructions[phase].replace("Your tools are", "Your allowed shell commands are")
    common = prompts.COMMON.replace("via qr-lab note.json", "via qr-lab -")
    return "\n\n".join([CHANNEL, body, common])


@contextmanager
def installed():
    """Use V2's original versioned prompt hash, broker, budgets and meeting audit."""
    with host.installed():
        original = prompts.phase_prompt, trajectory.CODE_DIRS, sweep.HIDDEN_IN_CHECKOUT, adaptive.RUNTIME
        try:
            prompts.phase_prompt = phase_prompt
            trajectory.CODE_DIRS = (*trajectory.CODE_DIRS, "lab_delivery")
            sweep.HIDDEN_IN_CHECKOUT = (*sweep.HIDDEN_IN_CHECKOUT, "lab_delivery")
            adaptive.RUNTIME = "lab-delivery-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            prompts.phase_prompt, trajectory.CODE_DIRS, sweep.HIDDEN_IN_CHECKOUT, adaptive.RUNTIME = original
