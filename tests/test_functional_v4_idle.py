"""A real native receipt check with a sparse validation queue. No model or external archive."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from functional_v4.host import idle
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler
from qrbase.artifacts import file_hash, write_json
from tests.test_v3_review import read, trial as rolling_trial, write_events  # noqa: F401


class DummyScheduler(idle.IdleLedgerMixin, Scheduler):
    def _role(self, agent):
        return "validation"

    def _budget(self, agent):
        return 0


def test_writer_emits_idle_status_with_explicit_zeros_before_file_creation(tmp_path):
    scheduler = DummyScheduler.__new__(DummyScheduler)
    scheduler.config = SimpleNamespace(seed=123)
    scheduler.watchdog, scheduler.directory = None, tmp_path
    log = []
    broker = SimpleNamespace(library={}, nominations={}, log=lambda kind, **e: log.append(dict(e, type=kind)))
    state = {"r08": dict(sessions=0, last=None, cost=0.0, error=None, totals={}, round_charged=[0, 0])}
    original = deepcopy(state)
    team = scheduler._finish_token_team(broker, state, {"r08": None}, idle=("r08",))
    assert team == read(tmp_path / "agent_ledger.json")
    assert team["r08"]["tokens"] == idle.ZERO and team["r08"]["status"] == "idle"
    assert {k: log[0][k] for k in idle.ZERO} == idle.ZERO and state == original


@pytest.fixture
def sparse(rolling_trial):  # noqa: F811
    # Reuse the fixed synthetic rolling gate inputs and give the second worker
    # a validation peer. No paid receipts or claims are used in the tests.
    trial = rolling_trial
    root = trial.parent.parent
    plan = read(root / "plan.json")
    spend = read(root / "ledger.json")["this_experiment"]
    ledger = read(trial / "agent_ledger.json")
    ledger["r07"] = dict(ledger.pop("r01"), role="validation")
    ledger["r08"] = dict(role="validation", status="idle", tokens=idle.ZERO.copy(), factor_ids=[],
                         unspent_charged_tokens=0, accepted_factors=0, estimated_usd=0, round_charged_tokens=[0]*3)
    plan["rounds"] = 3
    plan["templates"]["functional"].update(team_token_budget=6000, seat_token_budgets=dict.fromkeys(ledger, 2000))
    org = dict(binding="hard", budget_policy="rolling", seats={a: dict(role=r["role"]) for a, r in ledger.items()})
    write_json(trial / "summary.json", dict(read(trial / "summary.json"), agents=ledger, org=org))
    write_json(trial / "agent_ledger.json", ledger)
    (trial / "behavior/seats.csv").write_text(
        "agent,role,status,sessions,requests,raw_tokens,charged_tokens,votes,final_budget,unspent\n"
        "r08,validation,idle,0,0,0,0,0,0,0\n")
    events = []
    for r in range(1, 4):
        def add(kind, **fields):
            events.append(dict(type=kind, round=r, **fields))

        key = f"factor-{r}"
        add("org_step_closed", stage="code", scored=[key, "excluded"])
        add("v4_review_queue", passed=[] if r == 1 else [key], reconsider=[key] if r == 1 else [],
            excluded=["excluded"], deferred=[], missing=[])
        add("org_step", stage="validation", inbox={"r07": [key], "r08": []},
            returned={"r07": [], "r08": []}, beyond_cap=[])
        add("rolling_grant", stage="validation", grants={"r07": 1000}, inbox={"r07": 1})
        add("gate_vote", agent="r07", votes={key: "approve"}, reasons={key: "independent check"})
        add("rolling_settle", stage="validation", charged={"r07": 1000}, returned={"r07": 0}, overrun={})
        add("org_step_closed", stage="validation", scored=[])
        add("gate_queue", factor_ids=[key], judges={key: ["r07"]}, sent_past_the_gate=[], beyond_cap=[])
        add("round_budgets", targets={"r07": 1000, "r08": 0}, charged={"r07": 1000, "r08": 0})
        add("gate_result", approved=[key], rejected=[], never_reviewed=[], sent_past_the_gate=[],
            results={key: dict(approvals=1, rejections=0, reviewed=True, result="approved")})
    events.append(dict(type="agent_done", agent="r08", status="idle", token_budget=0,
                       round_charged_tokens=[0]*3, **idle.ZERO))
    write_events(trial, events)

    def verify():
        return idle.review_cell(trial, plan, spend, [], final=True, digest=file_hash(root / "oos-manifest.json"))

    return trial, verify


def test_verified_idle_keeps_the_original_verdict_and_does_not_swallow_other_flags(sparse):
    directory, verify = sparse
    paths = {f: file_hash(f) for f in directory.rglob("*") if f.is_file()}
    result = verify()
    assert result["checks_passed"] is True and result["attention"] == []
    assert result["native_attention"] == [idle.SEAT_WARNING] and result["idle_seats"] == ["r08"]
    assert {f: file_hash(f) for f in directory.rglob("*") if f.is_file()} == paths
    write_json(directory / "leak-screen.json", dict(network=["test"], later_data_paths=[], factors=[]))
    result = verify()
    assert not result["checks_passed"] and result["attention"] == ["leak screen"]
    assert result["native_attention"] == ["leak screen", idle.SEAT_WARNING]


@pytest.mark.parametrize("kind,fields", [
    ("agent_done", {"sessions": 1}),
    ("agent_done", {"charged_tokens": 1}),
    ("agent_done", {"token_budget": 1}),
    ("agent_done", None),
    ("org_step", None),
    ("org_step", {"inbox": {"r07": ["factor-1"], "r08": ["another"]}}),
    ("v4_review_queue", {"reconsider": []}),
    ("v4_review_queue", {"missing": ["missing"]}),
    ("v4_review_queue", None),
    ("rolling_grant", {"grants": {"r07": 1000, "r08": 1}}),
    ("rolling_grant", None),
    ("rolling_settle", None),
    ("rolling_settle", {"charged": {"r07": 999}}),
    ("rolling_settle", {"overrun": {"r07": 1}}),
    ("gate_vote", {"agent": "r08"}),
    ("gate_vote", {"votes": {"factor-1": "reject"}}),
    ("gate_vote", None),
    ("gate_queue", {"beyond_cap": ["another"]}),
    ("gate_queue", {"judges": {"factor-1": ["r08"]}}),
    ("round_budgets", {"targets": {"r08": 1}}),
    ("gate_result", {"never_reviewed": ["another"]}),
    ("gate_result", None),
])
def test_cannot_excuse_a_lost_vote_dropped_candidate_or_spend(sparse, kind, fields):
    directory, verify = sparse
    events = list(read_events(directory / "events.jsonl"))
    event = next(e for e in events if e["type"] == kind)
    if fields is None:
        events.remove(event)
    else:
        event.update(fields)
    write_events(directory, events)
    with pytest.raises(ValueError):
        verify()


@pytest.mark.parametrize("case", ["bad_role", "overdraw", "failed", "missing", "sparse", "started", "session"])
def test_classification_cannot_hide_other_ledger_discrepancies(sparse, case):
    directory, verify = sparse
    ledger = read(directory / "agent_ledger.json")
    if case == "bad_role":
        ledger["r08"]["role"] = "idea"
    elif case == "overdraw":
        ledger["r07"]["unspent_charged_tokens"] = -1
    elif case == "failed":
        ledger["r07"]["status"] = "failed"
    elif case == "missing":
        del ledger["lead1"]
    elif case == "sparse":
        del ledger["r08"]["tokens"]["charged_tokens"]
    elif case == "started":
        events = list(read_events(directory / "events.jsonl"))
        events.append(dict(type="session_started", agent="r08"))
        write_events(directory, events)
    elif case == "session":
        (directory / "sessions/01-r08-research-1").mkdir()
    write_json(directory / "agent_ledger.json", ledger)
    write_json(directory / "summary.json", dict(read(directory / "summary.json"), agents=ledger))
    with pytest.raises(ValueError):
        verify()
