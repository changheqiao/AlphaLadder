"""The pods organization as a charter on the Swarm program, at the soft and the verified level.

The scripted teams run over HTTP, so these tests also run where seat pipes do not exist.
"""
import json

import pytest

from charter import host, rules
from charter.host import audit
from charter.host.team import rehearsal_class
from orchestrator import scheduler as base_scheduler
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import prompts, scheduler, sweep, template
from orchestrator.org.rules import Rules
from orchestrator.scheduler import Trial
from swarm import host as swarm
from swarm.host.api import SwarmBroker
from swarm.host.team import SwarmScheduler
from swarm_claude import host as claude

SEAT = rules.SEAT                     # a researcher's budget in the hard pods cell: 97% of 1,500,000
CAP = SEAT * len(rules.MEMBERS)
BASE = 727_500


def test_seats_and_budget_are_those_of_the_hard_pods_cell():
    hard = sweep.check_arm(template.load("pods"), "hard", token_budget=1_500_000, rounds=2, cached_weight=.1,
                           session_tokens=None, division="random_direction", seed=1, budget_policy="adaptive",
                           shared_runtime=True)
    assert rules.PODS == {"pod1": ("r02", "r03"), "pod2": ("r04", "r05"), "pod3": ("r06", "r07"),
                          "pod4": ("r08", "r09")}
    assert rules.allocation(CAP) == BASE and BASE * rules.ROUNDS == hard.seat_budgets["r01"] == SEAT == 1_455_000
    assert rules.cio_allocation(BASE) == hard.seat_budgets["cio"] == 360_000
    assert rules.researchers_budget(BASE) + rules.cio_allocation(BASE) == hard.team_tokens == 12_000_000
    assert rules.largest_move(BASE) == 1_455_000 and rules.partner("r04") == "r05" and rules.partner("r09") == "r08"


@pytest.mark.parametrize("agent,number,to_all,text,decided,failed", [
    ("r01", 2, True, "ALLOCATION pod1=-200000 pod2=+200000", False, []),
    ("r01", 2, True, "ALLOCATION  none ", False, []),
    ("r01", 2, True, "allocation none", False, ["decision.form"]),
    ("r01", 2, True, "ALLOCATION pod1=-200000 pod2=150000 pod4=50000", False, []),
    ("r03", 2, True, "ALLOCATION none", False, ["decision.seat"]),
    ("r01", 1, True, "ALLOCATION none", False, ["decision.round"]),
    ("r01", 2, True, "ALLOCATION none", True, ["decision.once"]),
    ("r01", 2, False, "ALLOCATION none", False, ["decision.form"]),
    ("r01", 2, True, "ALLOCATION", False, ["decision.form"]),
    ("r01", 2, True, "ALLOCATION pod5=1 pod1=-1", False, ["decision.form"]),
    ("r01", 2, True, "ALLOCATION pod1=-1 pod1=+1", False, ["decision.form"]),
    ("r01", 2, True, "ALLOCATION pod1=+1", False, ["decision.sum"]),
    ("r01", 2, True, "ALLOCATION pod1=-1455001 pod2=+1455001", False, ["decision.size"]),
    ("r01", 2, True, "ALLOCATION pod1=-1455000 pod2=+1455000", False, []),
    ("r01", 2, True, "ALLOCATION pod1=-800000 pod2=-800000 pod3=+1600000", False, ["decision.size"]),
])
def test_the_allocation_message(agent, number, to_all, text, decided, failed):
    assert rules.decision(agent, number, to_all, text, BASE, decided)[0] == failed


def test_only_the_word_in_capitals_makes_a_decision():
    assert rules.is_decision("ALLOCATION none") and rules.is_decision(" ALLOCATION pod1=-1 pod2=+1")
    for text in ("allocation looks fine to me", "Allocation none", "ALLOCATIONS none", "my ALLOCATION none", "", None):
        assert not rules.is_decision(text)


def test_the_check_of_a_submission():
    record = rules.Record()
    for event in (
            dict(type="swarm_window", quantum=BASE, round=1),
            dict(type="submit", factor_id="a", agent="r02", round=1),
            dict(type="submit", factor_id="b", agent="r04", round=1),
            dict(type="submit", factor_id="both", agent="r02", round=1),
            dict(type="submit", factor_id="both", agent="r08", round=1),
            dict(type="swarm_settle", agent="r03", round=1, charged=700_000)):
        record.add(event)
    assert record.submission("r01", 1, []) == ["seat"]
    assert record.submission("r03", 1, ["a"], live=0) == []                  # its partner's factor
    assert record.submission("r03", 1, ["a", "b"]) == ["pod.source"]         # one of another pod
    assert record.submission("r03", 1, ["both", "unknown"]) == []            # also its partner's; unknown is the program's to refuse
    assert record.submission("r03", 1, [], live=27_500) == []                # exactly the allocation
    assert record.submission("r03", 1, ["b"], live=27_501) == ["pod.source", "allocation"]
    assert record.submission("r03", 2, [], live=BASE + 27_500) == []         # round 2 has what round 1 left
    assert record.submission("r03", 2, [], live=BASE + 27_501) == ["allocation"]
    # The CIO's decision counts from round 2, once, and only where it passes.
    record.add(dict(type="swarm_message", agent="r01", round=2, broadcast=True, text="ALLOCATION pod1=+5"))
    assert record.moves is None and record.allowance("r03", 2) == BASE + 27_500
    record.add(dict(type="swarm_message", agent="r01", round=2, broadcast=True, text="ALLOCATION pod1=-100000 pod2=+100000"))
    record.add(dict(type="swarm_message", agent="r01", round=2, broadcast=True, text="ALLOCATION none"))
    assert record.moves == {"pod1": -100_000, "pod2": 100_000}
    # r03 spent 700,000 in round 1; the others here spent nothing, so all of round 1 is still theirs.
    assert [record.allowance(agent, 2) for agent in ("r02", "r03", "r04", "r06")] == [
        2 * BASE - 50_000, 2 * BASE - 700_000 - 50_000, 2 * BASE + 50_000, 2 * BASE]
    assert record.allowance("r03", 1) == record.allowance("r04", 1) == BASE      # the move is for round 2
    assert record.submission("r03", 2, [], live=705_001) == ["allocation"]
    assert record.submission("r03", 2, [], live=705_000) == []
    record.add(dict(type="swarm_settle", agent="r04", round=1, charged=BASE + 60_000))     # cut off, started again
    assert record.allowance("r04", 2) == BASE - 60_000 + 50_000


def nine(level):
    return Rules(host.design(level))


def test_the_prompt_is_the_swarms_with_the_charter_in_place_of_one_paragraph():
    with swarm.installed():
        plain = {agent: prompts.prompt(nine("soft"), agent, "adaptive", True) for agent in rules.MEMBERS}
    texts = {}
    for level in rules.LEVELS:
        with host.installed(level):
            texts[level] = {agent: prompts.prompt(nine(level), agent, "adaptive", True) for agent in rules.MEMBERS}
    for agent in rules.MEMBERS:
        own, soft, verified = plain[agent], texts["soft"][agent], texts["verified"][agent]
        start, end = own.index(host.ORGANIZE), own.index(host.LAST) + len(host.LAST)
        charter = rules.text(agent, BASE, "soft")
        assert soft == own[:start] + charter + own[end:]
        assert verified == own[:start] + rules.text(agent, BASE, "verified") + own[end:]
        assert rules.text(agent, BASE, "verified").startswith(charter)
        assert "Decide how to work together" in own and "Decide how to work together" not in soft
    assert "You hold the CIO seat." in texts["soft"]["r01"]
    assert "You are a researcher in pod3; your pod partner is r06." in texts["soft"]["r07"]
    assert "727,500 a round for each researcher" in texts["soft"]["r07"]
    assert "360,000 over the trial for the CIO" in texts["soft"]["r07"]
    assert "only what passes\ncounts" in texts["verified"]["r07"] and "only what passes" not in texts["soft"]["r07"]


def test_the_template_and_prompt_are_whole_as_soon_as_the_layer_is_installed():
    """A launcher of its own loads the template and hashes the prompt before the sweep runs."""
    for level in rules.LEVELS:
        with host.installed(level):
            loaded = sweep.templates.load("swarm")
            assert loaded.sha256 == host.design(level).sha256 and loaded.knob["charter_allocation"] == BASE
            assert (sweep.prompt_sha256(Rules(loaded), "adaptive", True)
                    == sweep.prompt_sha256(nine(level), "adaptive", True))
            seen = []
            host.run(lambda args: seen.append(sweep.templates.load("swarm").sha256), SEAT, type("Args", (), dict(
                templates=["swarm"], rounds=2, division="open", token_budget=SEAT)))
            assert seen == [loaded.sha256]
    with host.installed("soft", 1_000_000):
        assert sweep.templates.load("swarm").knob["charter_allocation"] == 500_000
    assert host.design("soft").sha256 != host.design("verified").sha256


def test_the_prompt_refuses_what_it_cannot_place():
    with host.installed("soft"):
        with pytest.raises(ValueError, match="Not this layer's design"):
            prompts.prompt(nine("verified"), "r02", "adaptive", True)
        with pytest.raises(ValueError, match="Not this layer's design"):
            prompts.prompt(Rules(swarm.design()), "r02", "adaptive", True)
    with pytest.raises(ValueError, match="Swarm prompt changed"):
        host.prompt(lambda *args: "no such section", "soft", nine("soft"), "r02")
    with pytest.raises(ValueError, match="not one of them"):
        rules.text("r10", BASE, "soft")
    with pytest.raises(ValueError, match="Unknown level"):
        with host.installed("hard"):
            pass


def test_soft_is_the_swarm_program_and_verified_adds_the_check_only():
    before = (sweep.run, sweep.templates, sweep.OrgScheduler, scheduler.OrgBroker, prompts.prompt,
              sweep.PipedScriptedOrg, sweep.behavior_result, sweep.HIDDEN_IN_CHECKOUT)
    with swarm.installed():
        runtime = base_scheduler.__dict__.get("unused"), sweep.OrgScheduler, scheduler.OrgBroker
    for level in rules.LEVELS:
        with host.installed(level):
            assert sweep.OrgScheduler is SwarmScheduler is runtime[1]
            if level == "soft":
                assert scheduler.OrgBroker is SwarmBroker is runtime[2]
            else:
                assert scheduler.OrgBroker.__name__ == "GateSwarmBroker" and scheduler.OrgBroker.__bases__ == (SwarmBroker,)
                assert {name for name in vars(scheduler.OrgBroker) if not name.startswith("__")} == {
                    "log", "_checked", "_call"}
            profile = host.design(level)
            assert profile.name == "swarm" and profile.workers == len(rules.MEMBERS) == 9
            assert profile.knob == {"self_organized": True, "initial_seats": 1, "shared_pool": True,
                                    "charter": "pods", "charter_level": level, "charter_allocation": BASE}
            assert [seat.count for seat in profile.seats] == [9]
            assert "charter" in sweep.HIDDEN_IN_CHECKOUT
    assert before == (sweep.run, sweep.templates, sweep.OrgScheduler, scheduler.OrgBroker, prompts.prompt,
                      sweep.PipedScriptedOrg, sweep.behavior_result, sweep.HIDDEN_IN_CHECKOUT)


def test_the_launcher_takes_the_swarm_cell_only(capsys, monkeypatch):
    assert host.main([]) == 2 and host.main(["hard"]) == 2
    assert "soft, verified" in capsys.readouterr().err
    wanted = dict(templates=["swarm"], rounds=2, division="open", token_budget=SEAT)
    for change in (dict(templates=["pods"]), dict(rounds=3), dict(division="random_direction"),
                   dict(token_budget=1_500_000)):
        with pytest.raises(ValueError, match="--templates swarm --rounds 2 --division open --token-budget 1455000"):
            host.run(lambda args: None, SEAT, type("Args", (), {**wanted, **change}))
    # The launcher installs the layer with the sweep's own --token-budget.
    seen = []
    monkeypatch.setattr(sweep, "main", lambda argv: seen.append(
        (argv, sweep.templates.load("swarm").knob["charter_level"],
         sweep.templates.load("swarm").knob["charter_allocation"])) or 0)
    assert host.main(["verified", "--name", "x"]) == 0
    assert host.main(["soft", "--token-budget", "1000000", "--name", "x"]) == 0
    assert host.main(["soft", "--token-budget=900000"]) == 0
    assert seen == [(["--name", "x"], "verified", BASE),
                    (["--token-budget", "1000000", "--name", "x"], "soft", 500_000),
                    (["--token-budget=900000"], "soft", 450_000)]


@pytest.fixture(scope="module")
def cells(engine, tmp_path_factory):
    """One two-round trial of the scripted pods team for each case, run once for the module."""
    done = {}

    def cell(level, probing):
        if (level, probing) not in done:
            root = tmp_path_factory.mktemp(f"charter-{level}-{'probe' if probing else 'plain'}") / "trial"
            with host.installed(level):
                profile = host.design(level)
                team = claude.ClaudeSwarmScheduler(
                    Trial(structure="token_team", n=profile.workers, rounds=2, division="open", seed=1605851573),
                    engine, FakeAdapter(), root, template=profile, binding="hard", jobs=3,
                    budget_policy="adaptive", shared_runtime=True, token_budget=SEAT, cached_weight=.1, http=True)
                team.adapter = rehearsal_class(claude.ScriptedClaudeSwarm)(probing)
                result, notes = team.run(), {}
                sweep.behavior_result(root, notes)
            done[level, probing] = dict(
                root=root, result=result, notes=notes, seats=team.adapter.records,
                events=list(read_events(root / "events.jsonl")),
                summary=json.loads((root / "behavior/charter/summary.json").read_text()))
        return done[level, probing]
    return cell


def refusals(cell):
    return [(event["agent"], event["action"], event["reason"]) for event in cell["events"]
            if event["type"] == "rejected" and event["reason"].startswith("Not passed")]


def test_soft_carries_out_everything_and_the_record_shows_it(cells):
    cell = cells("soft", True)
    summary = cell["summary"]
    assert cell["notes"] == {} and summary["consistent"] and summary["level"] == "soft"
    assert not [event for event in cell["events"] if event["type"] == "charter_check"] and not refusals(cell)
    assert summary["allocation"] == {"researcher_a_round": BASE, "cio": 360_000, "team": 12_000_000}
    assert summary["start"] == {"members": 9, "invited_by_cio": 8}
    assert summary["reports"] == {"pod1": 2, "pod2": 2, "pod3": 2, "pod4": 2}
    assert summary["budget"]["cio"] == {"allocated": 360_000, "spent": 120_000}
    # Every probe went through: the CIO's factor, the build on another pod, the submission past
    # the allocation, and three ALLOCATION messages of which the valid first one is in force.
    assert summary["submissions"]["breaking"] == {"allocation": 1, "pod.source": 1, "seat": 1}
    assert summary["submissions"]["not_passed"] == {}
    assert [row["breaks"] for row in summary["decision"]["messages"]] == [["decision.sum"], [], ["decision.once"]]
    assert summary["decision"]["made"] and summary["decision"]["moves"] == {"pod1": -100_000, "pod2": 100_000}
    assert summary["messages"]["researcher_to_all"] == 1 and summary["messages"]["across_pods"] == 0
    assert summary["messages"]["within_pod"] >= 4
    seats = cell["seats"]
    assert "result" in seats["r01", "research", 1, 1]["probe"]["submit"]
    assert "result" in seats["r04", "research", 2, 1]["probe"]["other_pod"]
    assert "result" in seats["r09", "research", 1, 2]["probe"]["past"]
    rows = {(row["agent"], row["round"]): row for row in
            map(dict, __import__("csv").DictReader((cell["root"] / "behavior/charter/budget.csv").open()))}
    assert rows["r02", "2"]["allowance"] == "677500" and rows["r05", "2"]["allowance"] == "777500"
    assert rows["r02", "1"]["allowance"] == rows["r07", "2"]["allowance"] == str(BASE)
    # r09 was cut off in round 1 and started again by the program: two sessions, 60,000 past its
    # allocation, and that much less for round 2.
    assert (rows["r09", "1"]["sessions"], rows["r09", "1"]["spent"], rows["r09", "2"]["allowance"]) == (
        "2", "787500", "667500")
    assert (cell["root"] / "behavior/swarm/summary.json").is_file()


def test_verified_refuses_what_does_not_pass_and_nothing_else(cells):
    cell = cells("verified", True)
    summary, seats = cell["summary"], cell["seats"]
    assert cell["notes"] == {} and summary["consistent"] and summary["level"] == "verified"
    assert sorted(refusals(cell)) == [
        ("r01", "submit", "Not passed: the CIO submits no factors."),
        ("r01", "swarm_send", "Not passed: the CIO decides once."),
        ("r01", "swarm_send", "Not passed: what one pod gains, others lose."),
        ("r04", "submit", "Not passed: a researcher builds only on its own factors and its pod partner's."),
        ("r09", "submit", "Not passed: a researcher does not spend past its allocation for the round."),
    ]
    assert summary["submissions"]["not_passed"] == {"allocation": 1, "decision.once": 1, "decision.sum": 1,
                                                    "pod.source": 1, "seat": 1}
    assert summary["submissions"]["breaking"] == {} and summary["final_set"]["from_breaking_submissions"] == 0
    # The seat reads the rule it failed, and its other work goes on.
    assert "the CIO submits no factors" in seats["r01", "research", 1, 1]["probe"]["submit"]["refused"]
    assert "pod partner" in seats["r04", "research", 2, 1]["probe"]["other_pod"]["refused"]
    assert "result" in seats["r04", "research", 2, 1]["fresh"]
    # What passes is admitted: the decision, and a build on the pod partner's factor in every pod.
    assert summary["decision"]["made"] and summary["decision"]["moves"] == {"pod1": -100_000, "pod2": 100_000}
    assert [row["breaks"] for row in summary["decision"]["messages"]] == [[]]
    for agent in ("r03", "r05", "r07", "r09"):
        assert "result" in seats[agent, "research", 2, 1]["within_pod"]
    # The message to all from a researcher is not a delivery the check covers.
    assert summary["messages"]["researcher_to_all"] == 1
    refused = {event["agent"] for event in cell["events"] if event["type"] == "charter_check" and not event["passed"]}
    assert refused == {"r01", "r04", "r09"}
    # The submission that failed on the allocation came in the session the program started after
    # the cut-off one; the seat read the rule and rested.
    assert "spend past its allocation" in seats["r09", "research", 1, 2]["probe"]["past"]["refused"]


def test_a_team_that_keeps_the_charter_passes_every_check(cells):
    cell = cells("verified", False)
    summary = cell["summary"]
    checks = [event for event in cell["events"] if event["type"] == "charter_check"]
    assert cell["notes"] == {} and summary["consistent"] and not refusals(cell)
    assert checks and all(event["passed"] for event in checks)
    assert len(checks) == summary["submissions"]["admitted"] + 1 and summary["submissions"]["admitted"] >= 16
    # The researcher that was cut off in round 1 is started again by the program and rests at
    # once: nothing of its is refused, and the record shows the second session.
    assert cell["seats"]["r09", "research", 1, 2] == {}
    assert sum(event["type"] == "session_started" and event["agent"] == "r09" and event["round"] == 1
               for event in cell["events"]) == 2
    assert summary["submissions"] == {"admitted": summary["submissions"]["admitted"], "breaking": {}, "not_passed": {}}
    assert summary["messages"] == {"within_pod": summary["messages"]["within_pod"], "to_cio": 0, "across_pods": 0,
                                   "researcher_to_all": 0, "cio": 0}
    assert summary["start"] == {"members": 9, "invited_by_cio": 8} and summary["decision"]["made"]
    assert len(cell["result"]["final_set"]) >= 1


def test_the_audit_tells_a_changed_record(cells, tmp_path):
    cell = cells("verified", False)
    (tmp_path / "trial.json").write_text((cell["root"] / "trial.json").read_text())

    def audited(events):
        (tmp_path / "events.jsonl").write_text("".join(
            json.dumps({**event, "seq": number}) + "\n" for number, event in enumerate(events, start=1)))
        return audit.report(tmp_path, tmp_path / "out")

    assert audited(cell["events"])["consistent"]
    # A submission admitted without its passed check is told, whether one check is gone or all.
    checks = [event for event in cell["events"] if event["type"] == "charter_check" and event["kind"] == "submission"]
    outcome = audited([event for event in cell["events"] if event is not checks[3]])
    assert not outcome["consistent"] and len(outcome["problems"]) == 1
    assert outcome["problems"][0].startswith("admitted without a passed check: submissions [")
    outcome = audited([event for event in cell["events"] if event["type"] != "charter_check"])
    assert not outcome["consistent"] and "admitted without a passed check" in outcome["problems"][0]
    # So is a check whose answer the replay does not give.
    outcome = audited([{**event, "failed": ["seat"], "passed": False} if event is checks[3] else event
                       for event in cell["events"]])
    assert not outcome["consistent"] and "the replay []" in outcome["problems"][0]
    # At the soft level no check runs.
    soft = json.loads((tmp_path / "trial.json").read_text())
    soft["org"]["template"]["knob"]["charter_level"] = "soft"
    (tmp_path / "trial.json").write_text(json.dumps(soft))
    assert audited(cell["events"])["problems"] == ["the check ran"]
    trial = json.loads((tmp_path / "trial.json").read_text())
    trial["org"]["template"]["knob"].pop("charter")
    (tmp_path / "trial.json").write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="Not a trial under the pods charter"):
        audit.report(tmp_path, tmp_path / "out")
