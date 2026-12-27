"""Short, researcher-authored handoffs. The host broker separately verifies every cited result."""
import re


LIMITS = {"headline": 100, "finding": 220, "next": 140, "ask": 100}
DECISIONS = ("continue", "pivot", "stop", "blocked")
INSUFFICIENT = "Insufficient evidence"
WORKER = """

Each round, write your own short report for BOTH your function and division leads.
In your work directory save REPORT-1.json or REPORT-2.json for the current round and run
qr-report REPORT-1.json (use REPORT-2.json in round 2). Saving alone does not deliver it.
File an early version after your first meaningful check or blocker. Before your budget runs
low, overwrite the same file and submit it again if the conclusion or next step changes.
Check qr-budget and leave room to deliver. A useful negative result is worth reporting.

Use exactly these JSON fields. Give one nonempty line per text field.
{"round":1,"headline":"Test delayed by missing observations","finding":"Insufficient evidence",
"decision":"blocked","next":"Check sample coverage before rerunning","ask":"None","ref":null}
Use up to 100 characters for headline (main result, visible at a glance), 220 for finding (main limitation and detail),
140 for next (next distinct test or reason to stop), 100 for ask (decision needed or None).
Choose continue, pivot, stop or blocked for decision. For ref use your own completed job ID
(job-000001 format) or your own scored factor's full 64-character ID from this round.
Without evidence use null and set finding to exactly "Insufficient evidence". Explain the gap in
next or ask. Share only your own work. Omit code, raw data, other seats' details and private files."""


def index(packet):
    """Show actionable content inline. The complete claims, IDs and exact scores stay in the file."""
    result = {}
    for agent, record in packet.items():
        payload, proof = record["payload"], record["proof"]
        evidence = INSUFFICIENT
        if proof:
            metrics = proof["metrics"]
            fields = ("pnl_bps", "se_bps") if "pnl_bps" in metrics else ("ic", "rank_ic")
            evidence = " ".join([proof["action"], *(f"{k}={metrics[k]:.4g}" for k in fields if k in metrics)])
        item = {k: payload[k] for k in ("decision", "headline", "next")}
        if payload["ask"] != "None":
            item["ask"] = payload["ask"]
        result[agent] = dict(item, evidence=evidence, revision=record["revision"])
    return result


def validate(data, number):
    """Return a normalized copy suitable for compact manager briefs and replay."""
    if not isinstance(data, dict) or data.keys() != {"round", *LIMITS, "decision", "ref"}:
        raise ValueError("Expected exactly round, headline, finding, decision, next, ask and ref")
    if type(number) is not int or number not in (1, 2) or type(data["round"]) is not int or data["round"] != number:
        raise ValueError("Report must be for the current research round")
    clean = {"round": number}
    for key, limit in LIMITS.items():
        text = data[key]
        if not isinstance(text, str) or not text.isprintable() or not text.strip() or len(text) > limit:
            raise ValueError(f"{key} must be one nonempty printable line of at most {limit} characters")
        clean[key] = text.strip()
    if data["decision"] not in DECISIONS:
        raise ValueError("decision must be continue, pivot, stop or blocked")
    ref = data["ref"]
    if ref is None:
        if clean["finding"] != INSUFFICIENT:
            raise ValueError(f'With null ref use finding "{INSUFFICIENT}"')
    elif not isinstance(ref, str) or not re.fullmatch(r"job-[0-9]{6}|[0-9a-f]{64}", ref):
        raise ValueError("ref must be a job ID, full lowercase factor ID or null")
    return {**clean, "decision": data["decision"], "ref": ref}
