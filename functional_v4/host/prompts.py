"""Keep V3's isolation instructions. Change only decisions, evidence and continuation."""
from functional_v3.host import prompts as previous
from orchestrator.org.broker import NOTE_CHARS, REASON_CHARS


PATH = """## Research continuity
Use this grant for sustained exploration in ONE session. Hand over small batches
as you go. Stay in the same session after each batch and pursue distinct mechanisms.
A normal exit releases the unused grant. No automatic restart after a normal exit.
See org.research_path for your last private checkpoint. Check new feedback first.
On a same-round resumption, my_ideas is only an index. Use qr-context ITEM_ID for
the few details you actually need. Avoid restarting ruled-out work without new evidence.
Each note must be self-contained for a different implementer. Include definitions
for any previous idea you build on. Do not rely on private code, files or memory.

Before finishing, run this once with your own three short strings (1-280 characters each).
qr-path finish 'finding and evidence ID' 'what to avoid' 'next distinct test or reopening condition'
Only if an interruption requires another session THIS round for specific unfinished
research, use resume in place of finish. The budget and progress checks still apply.
This checkpoint does not hand over proposals. Keep longer private records in NOTES.md."""

TEST = f"""## Test
Produce evidence, not a final admission decision. Record every assigned scored factor using
qr-handover FILE. For each factor, use exactly these fields and one value per dimension:
{{"results":{{"FACTOR_ID":{{"result":"fail","integrity":"clear","hypothesis":"contradicted",
"statistics":"weak","marginal":"positive","note":"Replace with actual evidence"}}}}}}
- integrity: clear, defect, unknown. A definite implementation, alignment or timing fault
  requires reading qr-context ID --source fresh.py and identifying the fault in the note.
  Only a confirmed defect is a hard veto and must have result fail. Weak results, sparse
  coverage, economic disagreement or a failed proxy are not implementation defects.
- hypothesis: supported, contradicted, unknown. Does the test support the intended mechanism?
- statistics: strong, weak, unknown. Check coverage, folds, uncertainty and stability.
- marginal: positive, nonpositive, unknown. Compare identical reference sets and folds,
  without vs with the factor. Do not infer marginal benefit from a standalone score.
- result: pass or fail as a recommendation. Report useful combination evidence even when
  you reject a mechanism. A validator can reconsider a nondefective failure.
- note: 1-{NOTE_CHARS} characters. State the decisive observations and how to improve or refute.
Never manufacture a label to fill a queue. Use unknown for unmeasured dimensions."""

VALIDATION = f"""## Independent validation
You control admission. Actively look for false negatives in org.inbox, especially conflicting
evidence across dimensions. Treat the test result as a recommendation. For each contested=true
item, read its code via qr-context ID --source fresh.py (unique path per factor) BEFORE voting
either way. Resolve unknown integrity by source inspection before approval. Do not approve
invalid timing or implementations. A tested failure requires your own successful qr-evaluate
including this factor before approval. Retrieve the result in this round. Prefer a fixed
reference with/without comparison if incremental value is the disputed issue. Avoid
duplicating tests without a concrete reason. Distinguish proxy failure from portfolio value.
Vote on ALL inbox entries, in small batches as you go. No quotas. Record independent evidence,
why you agree or disagree and a falsifier for the proposer. Use qr-vote FILE with approve
or reject and a reason of 1-{REASON_CHARS} characters.
{{"votes":{{"FACTOR_ID":{{"vote":"approve","reason":"..."}}}}}}"""

LEAD = """Testers issue evidence and recommendations. Only confirmed implementation or timing
defects are hard vetoes. Validation also gets up to four other negative recommendations
per validator per round for independent reconsideration. Look at v4_review, research_summary
and actual cost. Adjust research directions and stage weights for evidence gaps and bottlenecks.
Do not prescribe individual votes. Ask proposers to reuse negative results, continue in the same
session and release funds when useful directions run out."""

ROLES = {"idea": (previous._IDEA, PATH), "code": (previous._CODE, previous._WAIT),
         "test": (TEST, previous._REVIEW, previous._WAIT),
         "validation": (VALIDATION, previous._REVIEW, previous._WAIT)}


def prompt(rules, agent, budget_policy="rolling", shared_runtime=True):
    if (rules.template.name != "functional" or not rules.template.knob.get("developer_tools")
            or budget_policy != "rolling" or not shared_runtime):
        raise ValueError("Functional V4 requires hard rolling Functional with developer tools")
    role = rules.seats[agent].role
    work = previous._WORK.replace("At a research_checkpoint", "Only on an outstanding research_checkpoint reminder")
    parts = (previous._LEAD, LEAD) if role == "lead" else (*ROLES[role], work, previous._REUSE)
    return "\n\n".join((*parts, previous._GOAL, previous._SHELL, previous._DATA))
