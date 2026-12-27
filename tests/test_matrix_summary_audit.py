"""Replay two crossed reporting lines, a corrected report and a manager session retry."""
import json

import pytest

from matrix_v2.host import design
from matrix_v2.host.audit import report
from matrix_v2.host.budget import ManagerPool
from matrix_v2.host.reports import INSUFFICIENT, index
from orchestrator.events import Events
from orchestrator.org.rules import Rules
from orchestrator.token_sweep import reserve
from qrbase.artifacts import write_json


def write_brief(folder, brief):
    write_json(folder / "brief.json", brief)
    (folder / "prompt.txt").write_text("instructions\n\n" + json.dumps(brief))


@pytest.fixture
def receipts(tmp_path):
    root = tmp_path / "trial"
    root.mkdir()
    log = Events(root).log
    rules = Rules(design())
    org = dict(template=rules.template.as_dict(), binding="hard", budget_policy="adaptive",
               team_token_budget=12_000_000)
    meta = dict(org=org, rounds=2, adapter="MatrixScripted", cached_input_weight=.1)
    write_json(root / "trial.json", meta)
    log("watchdog_started")
    log("trial_started", **meta)
    pool = ManagerPool(rules, rules.budgets(org["team_token_budget"]), dict.fromkeys(rules.managers, 2),
                       2, reserve(.1))
    seats = {a: dict(tokens=dict(total_tokens=0, charged_tokens=0, sessions=0), round_charged_tokens=[0, 0])
             for a in rules.seats}
    packets = {}

    def session(actor, cost):
        log("session_ended", **actor, tokens=dict(total_tokens=cost * 3, charged_tokens=cost))
        seat = seats[actor["agent"]]
        seat["round_charged_tokens"][n - 1] += cost
        seat["tokens"]["sessions"] += 1
        seat["tokens"]["total_tokens"] += cost * 3
        seat["tokens"]["charged_tokens"] += cost

    def release(before):
        pending = dict.fromkeys(rules.managers, 2 - n)
        returned, credits = pool.release({m: seats[m]["tokens"]["charged_tokens"] for m in rules.managers}, pending)
        log("adaptive_release", round=n, before_work=before, pending=pending, returned=returned, credits=credits)

    for n in (1, 2):
        for lead in rules.managers:
            attempts = 2 if n == 2 and lead == "function_lead1" else 1
            for i in range(attempts):
                actor = dict(agent=lead, round=n - 1, session=f"{n}-{lead}-{i}", phase="direct")
                log("session_started", **actor)
                budget = pool.view(lead, used=seats[lead]["tokens"]["charged_tokens"])
                brief = dict(workers=list(rules.directs(lead)), for_round=n, previous_reports=index(packets.get(lead, {})),
                             management_budget=budget, token_budget=budget["current_work"])
                if n == 2:
                    brief["report_file"] = "reports-abc/details.json"
                    write_json(root / "sessions" / actor["session"] / "work" / brief["report_file"], packets[lead])
                write_brief(root / "sessions" / actor["session"], brief)
                session(actor, 30_000)
            log("org_phase", round=n, agent=lead, phase="direct", output=True, sessions=attempts,
                charged=30_000 * attempts, target=pool.targets[lead], hard_limit=pool.targets[lead] + pool.reserve)
        log("round_opened", round=n)
        release(True)
        folder = root / "reports" / f"round-{n}"
        reports = {}
        for i, worker in enumerate(rules.workers, 1):
            actor = dict(agent=worker, round=n, session=f"{n}-{worker}", phase="research")
            log("session_started", **actor)
            key = n * 10 + i
            job, fid = f"job-{key:06d}", f"{key:064x}"
            for event in ("job_queued", "job_started", "job_finished"):
                log(event, **actor, job=job, action="submit")
            log("submit", **actor, job=job, factor_id=fid)
            proof = dict(job=job, action="submit", metrics=dict(ic=.1)) if worker != "r08" else None
            for revision in ([1, 2] if n == 1 and worker == "r01" else [1]):
                payload = dict(round=n, headline=f"Test {revision}", finding="Weak" if proof else INSUFFICIENT,
                               decision="pivot", next="Check trend", ask="None", ref=(fid if i % 2 else job)
                               if proof else None)
                data = dict(payload=payload, proof=proof, revision=revision)
                log("research_report", **actor, **data)
                reports[worker] = dict(agent=worker, **data)
            write_json(folder / f"{worker}.json", reports[worker])
            session(actor, 90_000)
        log("round_closed", round=n)
        for lead in rules.managers:
            packets[lead] = {a: reports[a] for a in rules.directs(lead)}
            write_json(folder / f"{lead}.json", packets[lead])
            log("reports_compiled", round=n, lead=lead, authors=sorted(packets[lead]), missing=[])
        release(False)
    log("trial_finished")
    charged = sum(s["tokens"]["charged_tokens"] for s in seats.values())
    write_json(root / "agent_ledger.json", seats)
    write_json(root / "summary.json", dict(**meta, agents=seats, total_tokens=charged * 3, charged_tokens=charged))
    return root, tmp_path / "out"


def test_latest_revision_delivered_once_per_lead_and_whole_session_costs(receipts):
    root, out = receipts
    result = report(root, out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["verified"] and result["simulated"]
    assert result["reports"] == result["deliveries"] == 16
    assert result["revisions"] == 1 and result["missing_refs"] == 2
    assert result["sessions"] == 25 and result["charged_tokens"] == 1_710_000
    assert result["raw_tokens"] == result["charged_tokens"] * 3
    assert result["management_charged_tokens"] == 270_000
    assert result["by_round"]["2"]["leads"]["function_lead1"]["charged_tokens"] == 60_000
    delivered = json.loads((out / "deliveries.json").read_text())
    first = [row for row in delivered if row["worker"] == "r01"]
    assert len(first) == 2 and all(row["revision"] == 2 for row in first)
    assert sorted(len(row["sessions"]) for row in first) == [1, 2]
    reports = json.loads((out / "reports.json").read_text())
    assert all(r["text_chars"] > 0 and r["missing_ref"] == (r["worker"] == "r08") for r in reports)
    assert len(json.loads((out / "sessions.json").read_text())) == 25


@pytest.mark.parametrize("problem", [
    "missing_report", "wrong_owner", "wrong_round", "failed_job", "invalid_factor", "unexpected_metrics",
    "revision_gap", "scope", "stale", "prompt", "budget", "archive", "missing_packet", "gate",
    "charge", "total", "released", "phase", "unsettled", "premature_session", "path", "file",
])
def test_bad_receipts_rejected_before_publication(receipts, problem):
    root, out = receipts
    path = root / "events.jsonl"
    events = list(map(json.loads, path.read_text().splitlines()))

    def by(kind):
        return [e for e in events if e["type"] == kind]

    reports = by("research_report")
    if problem == "premature_session":
        events[0]["type"] = "session_started"
    elif problem == "missing_report":
        reports[-1]["type"] = "ignored"
    elif problem in ("wrong_owner", "wrong_round"):
        other = reports[2 if problem == "wrong_owner" else 9]
        other["proof"], other["payload"]["ref"] = reports[0]["proof"], reports[0]["payload"]["ref"]
    elif problem == "failed_job":
        by("job_finished")[0]["type"] = "job_failed"
    elif problem == "invalid_factor":
        reports[0]["payload"]["ref"] = "a" * 64
    elif problem == "unexpected_metrics":
        reports[0]["proof"]["metrics"]["source"] = "private"
    elif problem == "revision_gap":
        reports[1]["revision"] += 1
    elif problem == "archive":
        write_json(root / "reports/round-2/division_lead2.json", {})
    elif problem == "missing_packet":
        by("reports_compiled")[-1]["type"] = "ignored"
    elif problem == "gate":
        by("submit")[-1]["type"] = "gate_vote"
    elif problem == "charge":
        by("session_ended")[2]["tokens"]["charged_tokens"] -= 1
    elif problem == "total":
        summary = json.loads((root / "summary.json").read_text())
        summary["total_tokens"] += 1
        write_json(root / "summary.json", summary)
    elif problem == "released":
        by("adaptive_release")[0]["credits"]["r01"] += 1
    elif problem == "unsettled":
        by("adaptive_release")[-1]["type"] = "ignored"
    elif problem == "phase":
        by("org_phase")[0]["round"] -= 1
    else:
        folder = root / "sessions/2-function_lead1-1"
        brief = json.loads((folder / "brief.json").read_text())
        if problem == "scope":
            brief["previous_reports"]["r08"] = json.loads((root / "reports/round-1/r08.json").read_text())
        elif problem == "stale":
            brief["previous_reports"]["r01"]["revision"] = 1
        elif problem == "budget":
            brief["management_budget"]["charged_so_far"] -= 30_000
        elif problem == "path":
            brief["report_file"] = "../details.json"
        elif problem == "file":
            write_json(folder / "work" / brief["report_file"], {})
        if problem == "prompt":
            (folder / "prompt.txt").write_text("instructions\n\n{}")
        else:
            write_brief(folder, brief)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises((ValueError, KeyError)):
        report(root, out)
    assert not (out / "summary.json").exists()
