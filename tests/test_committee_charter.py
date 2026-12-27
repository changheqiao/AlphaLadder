"""The investment committee as a charter on the Swarm program, at the soft and the verified level.

The scripted teams run over HTTP, so these tests also run where seat pipes do not exist.
"""
from collections import Counter
import csv
import json
from types import SimpleNamespace

import pytest

from committee_charter import claude as seat
from committee_charter import host, rules
from committee_charter.claude import soft, verified
from committee_charter.host import audit
from committee_charter.host.team import LIGHT, WORK, rehearsal_class
from committee_v2 import host as committee_v2
from orchestrator import claude_exec, trajectory
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import adaptive, prompts, scheduler, sweep
from orchestrator.org.rules import Rules
from orchestrator.scheduler import Trial
from pods_claude import host as pods_claude
from pods_claude.host import chartered
from qrbase.runner import factor_id
from swarm import host as swarm
from swarm.host.api import SwarmBroker
from swarm.host.team import SwarmScheduler
from swarm_claude import host as claude

SEAT = rules.SEAT                     # a researcher's budget in the Committee V2 cell: 92.5% of 12,000,000 over eight
CAP = SEAT * len(rules.MEMBERS)
BASE = 693_750
A, B, C = "0123456789ab", "abcdef012345", "ffffffffffff"
LEVELS = {"soft": soft, "verified": verified}
BOUND = ((sweep, "run"), (sweep, "templates"), (sweep, "OrgScheduler"), (sweep, "ScriptedOrg"),
         (sweep, "PipedScriptedOrg"), (sweep, "behavior_result"), (sweep, "HIDDEN_IN_CHECKOUT"),
         (scheduler, "OrgBroker"), (prompts, "prompt"), (trajectory, "CODE_DIRS"), (adaptive, "RUNTIME"),
         (claude_exec, "environment"), (claude_exec, "SESSION_ENV"))


def bindings():
    return [getattr(obj, name) for obj, name in BOUND]


def test_seats_and_budget_are_those_of_the_committee_v2_cell():
    with committee_v2.installed():
        hard = sweep.check_arm(sweep.templates.load("committee"), "hard", token_budget=1_500_000, rounds=2,
                               cached_weight=.1, session_tokens=None, division="random_direction", seed=1,
                               budget_policy="adaptive", shared_runtime=True)
    assert rules.COMMITTEE == ("r01", "r02", "r03") and rules.RESEARCHERS == tuple(f"r{n:02}" for n in range(4, 12))
    assert rules.NEEDED == 2 and rules.STARTER == "r01" and len(rules.MEMBERS) == 11
    assert rules.allocation(CAP) == BASE and BASE * rules.ROUNDS == hard.seat_budgets["r01"] == SEAT == 1_387_500
    assert rules.REVIEW * rules.ROUNDS == hard.seat_budgets["committee1"] == 300_000
    assert rules.researchers_budget(BASE) + rules.committee_budget() == hard.team_tokens == 12_000_000


@pytest.mark.parametrize("text,rows", [
    (f"APPROVE {A}", [(A, True)]),
    (f"APPROVE {A} {B}, REJECT {C} too close to momentum", [(A, True), (B, True), (C, False)]),
    (f"APPROVE {A} and {B}. REJECT {C} weak.", [(A, True), (B, True), (C, False)]),
    (f"APPROVE {A}, {B}\nREJECT {C} the IC is within one standard error; ask again with more days",
     [(A, True), (B, True), (C, False)]),
    (f"REJECT {A} weak. REJECT {B} too close to size.\n- APPROVE {C}", [(A, False), (B, False), (C, True)]),
    (f"REJECT `{A}` (weak)", [(A, False)]),
    (f"APPROVE: {A}.", [(A, True)]),
    (f"**APPROVE** {A} / {B}", [(A, True), (B, True)]),
    (f"APPROVE {A} {A} solid; IC 0.031 with se 0.004", [(A, True)]),
    (f"  APPROVE {A + 'c' * 52}", [(A + "c" * 52, True)]),
    (f"Decision. APPROVE {A}", [(A, True)]),                  # a sentence of its own
    (f"REJECT {A} IC 0.021345678912345 is one standard error", [(A, False)]),    # a figure is not an ID
    ("APPROVE all of them", None),
    ("APPROVE", None),
    (f"APPROVE {A.upper()}", None),             # an ID is written as the program gives it
    (f"APPROVE {A[:11]}", None),                # twelve characters at least
    (f"APPROVE the factor {A}", None),          # the IDs come first
    # What could be read two ways has no form: an ID that no word covers, a word inside a reason,
    # a word that covers nothing, and one factor with both verdicts.
    (f"APPROVE {A} with {B}", None),
    (f"REJECT {A} weak; {B} too close to size", None),
    (f"REJECT {A} it is weaker than {B}", None),
    (f"REJECT {A} I cannot APPROVE {B} either", None),
    (f"APPROVE {A}; do not APPROVE {B}", None),
    (f"REJECT {A} a reason; but APPROVE {B}", None),
    (f"REJECT {A} too weak APPROVE {B}", None),
    (f"REJECT {A}: the IC is within one standard error. APPROVE of nothing else", None),
    (f"APPROVE REJECT {A}", None),
    (f"APPROVE {A}. REJECT {A} on second thought", None),
    (f"APPROVE {A + 'c'}. REJECT {A} weak", None),
    (f"Decision: APPROVE {A}", None),
    (f"Approved {A}", None),
])
def test_what_an_answer_says(text, rows):
    assert rules.parse(text) == rows


def test_only_the_words_in_capitals_at_the_start_make_an_answer():
    for text in (f"APPROVE {A}", f" REJECT {A} weak", "APPROVE", "REJECT:", "`APPROVE` x"):
        assert rules.is_answer(text) and not rules.is_request(text)
    for text in (f"approve {A}", f"Approve {A}", f"APPROVED {A}", f"I APPROVE {A}", f"REVIEW {A}", "", None):
        assert not rules.is_answer(text)
    assert rules.is_request(f"REVIEW {A} name: why") and not rules.is_request(f"review {A}")
    assert rules.named(f"REVIEW {A} mom: reversal; IC 0.021 (se 0.004). {A} again, and {B}cdef") == [A, B + "cdef"]
    assert rules.named("REVIEW my factor please") == []
    # A figure is not an ID, an ID in a file name or in quotes is one.
    assert rules.named(f"REVIEW n1: IC 0.021345678912345, t 12345678901234.5; file {A}.py, \"{B}\"") == [A, B]
    assert rules.named(f"x{A} {A}y {A.upper()} {'f' * 65}") == []


@pytest.mark.parametrize("agent,to,to_all,text,held", [
    ("r02", ["r05"], False, f"APPROVE {A}", True),
    ("r05", ["r06"], False, f"REJECT {A} weak", True),                   # whoever sends it
    ("r02", ["r05"], False, f"Your {A} is approved.", True),             # a committee member on an ID
    ("r02", ["r05"], False, "Approved, go ahead with both.", True),
    ("r02", ["r05"], False, "rejected: too close to size", True),
    ("r02", ["r04", "r05", "r03"], True, f"The committee has seen {A}", True),
    ("r02", ["r05"], False, "Your request was cut off; send it again.", False),
    ("r02", ["r03"], False, f"What do you make of {A}?", False),         # between committee members: not checked
    ("r05", ["r02"], False, f"REVIEW {A} mom: reversal", False),
    ("r05", ["r06"], False, f"I approved of your {A}", False),           # a researcher's word decides nothing
    ("r02", ["r05"], False, None, False),
])
def test_which_messages_are_held_to_the_form(agent, to, to_all, text, held):
    assert rules.held(agent, to, to_all, text) == held


@pytest.mark.parametrize("agent,to,to_all,text,failed", [
    ("r02", ["r05"], False, f"APPROVE {A}", []),
    ("r03", ["r11"], False, f"REJECT {A} weak", []),
    ("r05", ["r06"], False, f"APPROVE {A}", ["answer.seat"]),
    ("r02", ["r03"], False, f"APPROVE {A}", ["answer.to"]),                 # to another committee member
    ("r02", ["r04", "r05"], True, f"APPROVE {A}", ["answer.to"]),           # to all
    ("r02", ["all"], True, f"APPROVE {A}", ["answer.to"]),                  # as the check sees it before delivery
    ("r02", ["r05"], False, "APPROVE both", ["answer.form"]),
    ("r02", ["r05"], False, f"Your {A} is approved.", ["answer.form"]),
    ("r07", ["r01"], True, "REJECT", ["answer.seat", "answer.to", "answer.form"]),
])
def test_the_check_of_an_answer(agent, to, to_all, text, failed):
    assert rules.answer(agent, to, to_all, text)[0] == failed


def test_two_of_the_committee_are_asked_first_and_the_third_decides_a_split():
    assert rules.PAIRS == (("r01", "r02"), ("r02", "r03"), ("r03", "r01"))
    assert rules.FIRST["r04"] == ("r01", "r02") and rules.FIRST["r05"] == ("r02", "r03") and rules.FIRST["r06"] == ("r03", "r01")
    assert [rules.third(agent) for agent in rules.RESEARCHERS] == ["r03", "r01", "r02", "r03", "r01", "r02", "r03", "r01"]
    # The first requests fall on the three members as evenly as eight researchers allow.
    load = {member: sum(member in pair for pair in rules.FIRST.values()) for member in rules.COMMITTEE}
    assert load == {"r01": 5, "r02": 6, "r03": 5}
    # Two answers that agree decide a candidate as a vote of all three would; two that differ leave it to the third.
    for one in (True, False):
        for other in (True, False):
            for last in (True, False):
                vote = sum((one, other, last)) >= rules.NEEDED
                assert (one == other and vote == one) or (one != other and vote == last)


def message(agent, to, text, to_all=False):
    return dict(type="swarm_message", agent=agent, recipients=[to] if isinstance(to, str) else to, broadcast=to_all,
                text=text, round=1)


def test_the_check_of_a_submission():
    record, key = rules.Record(), A + "c" * 52
    record.add(dict(type="swarm_window", quantum=BASE, round=1))
    assert record.submission("r05", key) == ["approval"] and record.submission("r02", key) == ["seat"]
    record.add(message("r01", "r05", f"APPROVE {A}"))
    assert record.approvals("r05", key) == ["r01"] and record.submission("r05", key) == ["approval"]
    # What approves nothing: a researcher's word, an answer to all, one without an ID, one to somebody
    # else, one that names the ID in a sentence, and one that could be read two ways.
    for other in (message("r06", "r05", f"APPROVE {A}"), message("r02", ["r04", "r05"], f"APPROVE {A}", True),
                  message("r02", "r05", "APPROVE yours"), message("r02", "r06", f"APPROVE {A}"),
                  message("r02", "r05", f"The factor {A} looks fine: approve."),
                  message("r02", "r05", f"APPROVE {A} unlike {B}"), message("r02", "r05", f"Approved {A}")):
        record.add(other)
    assert record.submission("r05", key) == ["approval"] and record.submission("r06", key) == ["approval"]
    record.add(message("r02", "r05", f"REJECT {A} too close to the library"))
    assert record.verdicts("r05", key) == {"r01": True, "r02": False} and record.submission("r05", key) == ["approval"]
    # A later answer replaces the member's earlier one, in both directions.
    record.add(message("r02", "r05", f"APPROVE {A} after your note"))
    assert record.approvals("r05", key) == ["r01", "r02"] and record.submission("r05", key) == []
    assert record.submission("r05", "f" + key[1:]) == ["approval"]           # a changed file has another ID
    assert record.submission("r02", key) == ["seat"]                         # approved or not, the committee submits nothing
    record.add(message("r03", "r05", f"REJECT {A} weak"))
    assert record.submission("r05", key) == []                               # two of three
    record.add(message("r01", "r05", f"REJECT {A + 'c'} I read it again"))
    assert record.approvals("r05", key) == ["r02"] and record.submission("r05", key) == ["approval"]
    # A longer spelling of another factor's ID does not name this one.
    record.add(message("r01", "r05", f"APPROVE {A + 'd'}"))
    assert record.approvals("r05", key) == ["r02"]


def test_an_allocation_keeps_what_it_saved():
    record = rules.Record()
    for event in (dict(type="swarm_window", quantum=BASE, round=1), dict(type="swarm_window", quantum=1, round=2),
                  dict(type="swarm_settle", agent="r05", round=1, charged=600_000),
                  dict(type="swarm_settle", agent="r05", round=1, charged=20_000),
                  dict(type="swarm_settle", agent="r02", round=1, charged=40_000)):
        record.add(event)
    assert record.base == BASE and record.spent("r05", 1) == 620_000 and record.spent("r05", 2, live=7) == 7
    assert (record.allowance("r05", 1), record.allowance("r05", 2)) == (BASE, 2 * BASE - 620_000)
    assert (record.allowance("r02", 1), record.allowance("r02", 2)) == (150_000, 260_000)


def eleven(level):
    return Rules(host.design(level))


def test_the_prompt_is_the_swarms_with_the_charter_in_place_of_one_paragraph():
    with swarm.installed():
        plain = {agent: prompts.prompt(eleven("soft"), agent, "adaptive", True) for agent in rules.MEMBERS}
    texts = {}
    for level in rules.LEVELS:
        with host.installed(level):
            texts[level] = {agent: prompts.prompt(eleven(level), agent, "adaptive", True) for agent in rules.MEMBERS}
    for agent in rules.MEMBERS:
        own, mild, checked = plain[agent], texts["soft"][agent], texts["verified"][agent]
        start, end = own.index(host.ORGANIZE), own.index(host.LAST) + len(host.LAST)
        charter = rules.text(agent, BASE, "soft")
        assert mild == own[:start] + charter + own[end:]
        assert checked == own[:start] + rules.text(agent, BASE, "verified") + own[end:]
        assert rules.text(agent, BASE, "verified").startswith(charter)
        assert "Decide how to work together" in own and "Decide how to work together" not in mild
        assert max(map(len, charter.splitlines())) <= 95
    assert "You hold a committee seat, with r02 and r03." in texts["soft"]["r01"]
    assert "You hold a committee seat, with r01 and r02." in texts["soft"]["r03"]
    assert ("You are a researcher. You ask r01 and r02 for review, and r03 where those two disagree."
            in texts["soft"]["r04"]) and "You are a researcher." not in texts["soft"]["r03"]
    assert "You ask r03 and r01 for review, and r02 where those two disagree." in texts["soft"]["r09"]
    assert "12,000,000 tokens: 693,750 a round for each researcher" in texts["soft"]["r07"]
    assert "150,000 a round for each committee member" in texts["soft"]["r07"]
    flat = " ".join(texts["soft"]["r07"].split())
    assert "qr-swarm send MEMBER 'REVIEW ID name: why it should work; the qr-quick figures'" in flat
    assert "'APPROVE ID ID. REJECT ID reason.'" in flat and "Never to all, which wakes nobody." in flat
    assert "only what passes\ncounts" in texts["verified"]["r07"] and "only what passes" not in texts["soft"]["r07"]
    # The charter differs between two members in the line on their seat, and in nothing else.
    lines = [set(rules.text(agent, BASE, "soft").splitlines()) for agent in ("r02", "r09")]
    assert lines[0] ^ lines[1] == {"You hold a committee seat, with r01 and r03.",
                                   "You are a researcher. You ask r03 and r01 for review, and r02 where those two disagree."}
    # Every sentence of the form a seat is refused with is in the charter it read.
    for words in ("starts its sentence", "followed first by the IDs it", "nowhere else in the message",
                  "first 12 characters of an"):
        assert words in " ".join(texts["verified"]["r02"].split())


def test_the_template_and_prompt_are_whole_as_soon_as_the_layer_is_installed():
    """A launcher of its own loads the template and hashes the prompt before the sweep runs."""
    for level in rules.LEVELS:
        with host.installed(level):
            loaded = sweep.templates.load("swarm")
            assert loaded.sha256 == host.design(level).sha256 and loaded.knob["charter_allocation"] == BASE
            assert (sweep.prompt_sha256(Rules(loaded), "adaptive", True)
                    == sweep.prompt_sha256(eleven(level), "adaptive", True))
            seen = []
            host.run(lambda args: seen.append(sweep.templates.load("swarm").sha256), SEAT, SimpleNamespace(
                templates=["swarm"], rounds=2, division="open", token_budget=SEAT))
            assert seen == [loaded.sha256]
    with host.installed("soft", 1_100_000):
        assert sweep.templates.load("swarm").knob["charter_allocation"] == 550_000
    assert host.design("soft").sha256 != host.design("verified").sha256


def test_the_prompt_refuses_what_it_cannot_place():
    with host.installed("soft"):
        with pytest.raises(ValueError, match="Not this layer's design"):
            prompts.prompt(eleven("verified"), "r02", "adaptive", True)
        with pytest.raises(ValueError, match="Not this layer's design"):
            prompts.prompt(Rules(swarm.design()), "r02", "adaptive", True)
    with pytest.raises(ValueError, match="Swarm prompt changed"):
        host.prompt(lambda *args: "no such section", "soft", eleven("soft"), "r02")
    with pytest.raises(ValueError, match="not one of them"):
        rules.text("r12", BASE, "soft")
    with pytest.raises(ValueError, match="Unknown level"):
        with host.installed("hard"):
            pass


def test_soft_is_the_swarm_program_and_verified_adds_the_check_only():
    before = bindings()
    with swarm.installed():
        runtime = sweep.OrgScheduler, scheduler.OrgBroker
    for level in rules.LEVELS:
        with host.installed(level):
            assert sweep.OrgScheduler is SwarmScheduler is runtime[0]
            if level == "soft":
                assert scheduler.OrgBroker is SwarmBroker is runtime[1]
            else:
                assert scheduler.OrgBroker.__name__ == "GateSwarmBroker" and scheduler.OrgBroker.__bases__ == (SwarmBroker,)
                assert {name for name in vars(scheduler.OrgBroker) if not name.startswith("__")} == {
                    "log", "_checked", "_call"}
            profile = host.design(level)
            assert profile.name == "swarm" and profile.workers == len(rules.MEMBERS) == 11
            assert profile.knob == {"self_organized": True, "initial_seats": 1, "shared_pool": True,
                                    "charter": "committee", "charter_level": level, "charter_allocation": BASE}
            assert [seat.count for seat in profile.seats] == [11]
            assert {"committee_charter", "charter"} <= set(sweep.HIDDEN_IN_CHECKOUT)
            assert trajectory.CODE_DIRS[-1] == "committee_charter"
    assert bindings() == before


def test_the_launcher_takes_the_swarm_cell_only(capsys, monkeypatch):
    assert host.main([]) == 2 and host.main(["hard"]) == 2
    assert "soft, verified" in capsys.readouterr().err
    wanted = dict(templates=["swarm"], rounds=2, division="open", token_budget=SEAT)
    for change in (dict(templates=["committee"]), dict(rounds=3), dict(division="random_direction"),
                   dict(token_budget=1_500_000)):
        with pytest.raises(ValueError, match="--templates swarm --rounds 2 --division open --token-budget 1387500"):
            host.run(lambda args: None, SEAT, SimpleNamespace(**{**wanted, **change}))
    seen = []
    monkeypatch.setattr(sweep, "main", lambda argv: seen.append(
        (argv, sweep.templates.load("swarm").knob["charter_level"],
         sweep.templates.load("swarm").knob["charter_allocation"])) or 0)
    assert host.main(["verified", "--name", "x"]) == 0
    assert host.main(["soft", "--token-budget", "1100000", "--name", "x"]) == 0
    assert seen == [(["--name", "x"], "verified", BASE), (["--token-budget", "1100000", "--name", "x"], "soft", 550_000)]


def args(**changed):
    return SimpleNamespace(**{**dict(
        templates=["swarm"], bindings=["hard"], provider="claude", budget_policy="adaptive", order="as_listed",
        rounds=2, division="open", token_budget=SEAT, session_timeout=3600, shared_runtime=False), **changed})


@pytest.mark.parametrize("level", sorted(LEVELS))
def test_a_level_with_claude_seats_is_the_charters_own_with_the_seat_and_the_sentence(level):
    before = bindings()
    with host.installed(level):
        org = Rules(sweep.templates.load("swarm"))
        plain = {agent: host.prompt(claude.prompt, level, org, agent, "adaptive", True) for agent in rules.MEMBERS}
        design, gate = sweep.templates.load("swarm").sha256, scheduler.OrgBroker
    assert seat.ANCHOR == chartered.ANCHOR and seat.PROBE == chartered.PROBE and seat.tools is chartered.tools
    assert LEVELS[level].PROBE == seat.PROBE and LEVELS[level].tools is seat.tools
    with LEVELS[level].installed():
        org = Rules(sweep.templates.load("swarm"))
        assert sweep.templates.load("swarm").sha256 == design and org.template.workers == 11
        for agent in rules.MEMBERS:
            text = prompts.prompt(org, agent, "adaptive", True)
            assert text == plain[agent].replace(seat.ANCHOR, seat.ANCHOR + pods_claude.CLOCK) != plain[agent]
            assert rules.text(agent, BASE, level) in text and claude.CLAUDE_LINE in text
            assert text.index("## Your organization") < text.index("## Research and funds") < text.index(pods_claude.CLOCK)
        assert sweep.OrgScheduler.__mro__[1] is claude.ClaudeSwarmScheduler
        assert "_session" in vars(sweep.OrgScheduler) and sweep.OrgScheduler.__name__ == "TimedClaudeSwarmScheduler"
        assert claude.ScriptedClaudeSwarm in sweep.ScriptedOrg.__mro__ and sweep.ScriptedOrg.__name__.startswith("Committee")
        assert scheduler.OrgBroker.__name__ == gate.__name__
        assert (scheduler.OrgBroker is SwarmBroker) == (level == "soft") and issubclass(scheduler.OrgBroker, SwarmBroker)
        assert trajectory.CODE_DIRS[-5:] == ("research_runtime", "swarm", "committee_charter", "swarm_claude", "pods_claude")
        assert adaptive.RUNTIME == f"committee-{level}-claude-" + trajectory.code_identity()["source_sha256"][:16]
        assert {"committee_charter", "charter", "pods_claude", "swarm_claude/host", "swarm/host"} <= set(sweep.HIDDEN_IN_CHECKOUT)
        assert len(set(sweep.HIDDEN_IN_CHECKOUT)) == len(sweep.HIDDEN_IN_CHECKOUT)
        assert claude_exec.environment is claude.environment
        assert claude_exec.SESSION_ENV["BASH_MAX_TIMEOUT_MS"] == "900000"
        for wrong, said in ((dict(token_budget=1_500_000), "--token-budget 1387500"), (dict(provider="codex"), "--provider claude"),
                            (dict(session_timeout=1800), "--session-timeout"), (dict(division="random_direction"), "--division open")):
            with pytest.raises(ValueError, match=said):
                sweep.run(args(**wrong))
    assert bindings() == before


@pytest.fixture(scope="module")
def cells(engine, tmp_path_factory):
    """One two-round trial of the scripted committee team for each case, run once for the module."""
    done = {}

    def cell(level, probing):
        if (level, probing) not in done:
            root = tmp_path_factory.mktemp(f"committee-{level}-{'probe' if probing else 'plain'}") / "trial"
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
    return sorted((event["agent"], event["action"], event["reason"]) for event in cell["events"]
                  if event["type"] == "rejected" and event["reason"].startswith("Not passed"))


def rows(cell, name):
    return list(csv.DictReader((cell["root"] / "behavior/charter" / name).open()))


def probes(cell):
    found = {}
    for (agent, _, number, count), record in cell["seats"].items():
        for name, outcome in record.get("probe", {}).items():
            found[agent, name] = outcome
    return found


def test_a_team_that_keeps_the_charter_passes_every_check(cells):
    cell = cells("verified", False)
    summary = cell["summary"]
    checks = [event for event in cell["events"] if event["type"] == "charter_check"]
    assert cell["notes"] == {} and summary["consistent"] and summary["level"] == "verified" and not refusals(cell)
    assert checks and all(event["passed"] for event in checks)
    assert summary["allocation"] == {"researcher_a_round": BASE, "committee_member_a_round": 150_000, "team": 12_000_000}
    assert summary["start"] == {"members": 11, "invited_by_starter": 10}
    # Sixteen candidates, two requests each, and a third for r11's two, on which its two members
    # differ. The committee turns down r10's two (r01 and r02 reject them), and passes r11's on
    # r02's and then r01's approval against r03.
    assert summary["reviews"]["asked"] == summary["reviews"]["answered"] == 34
    assert summary["reviews"]["asked_of_the_third"] == 2
    assert summary["reviews"]["asked_of_the_third_before_the_two_disagreed"] == 0
    assert summary["reviews"]["verdicts"] == {"r01": {"approved": 10, "rejected": 2},
                                              "r02": {"approved": 10, "rejected": 2},
                                              "r03": {"approved": 8, "rejected": 2}}
    assert summary["candidates"] == {"asked_about": 16, "approved": 14, "approved_and_submitted": 14,
                                     "approved_not_submitted": 0, "not_approved": 2, "not_approved_but_submitted": 0,
                                     "submitted_without_asking": 0}
    assert summary["submissions"] == {"admitted": 14, "breaking": {}, "not_passed": {},
                                      "breaking_only_by_an_answer_that_did_not_count": 0}
    assert summary["answers"] == {"counted": 34, "not_counted": {}}
    assert len(checks) == 14 + 34 and {event["kind"] for event in checks} == {"submission", "answer"}
    assert summary["messages"] == {"requests": 34, "requests_to_all": 0, "answers": 34, "answers_not_counted": 0,
                                   "other_researcher_to_committee": 0, "other_committee_to_researcher": 0,
                                   "other_researcher_to_researcher": 0, "other_committee_to_committee": 0,
                                   "other_to_all": 0}
    assert summary["committee_scoring_calls"] == {"quick": 0, "evaluate": 0, "submit": 0}
    # Every submitted factor had been approved by two members who are not its author, by its own ID.
    for row in rows(cell, "submissions.csv"):
        assert row["seat"] == "researcher" and len(row["approved_by"].split()) == 2 and row["breaks"] == ""
        assert row["agent"] != "r10"
        assert row["asked"] == ("r01 r02 r03" if row["agent"] == "r11" else " ".join(sorted(rules.FIRST[row["agent"]])))
    by_author = {row["agent"]: row for row in rows(cell, "candidates.csv") if row["round"] == "1"}
    assert by_author["r10"]["approved"] == "False" and by_author["r10"]["rejected_by"] == "r01 r02"
    assert by_author["r10"]["submitted"] == "" and by_author["r10"]["asked"] == "r01 r02"
    assert by_author["r11"]["approved_by"] == "r01 r02" and by_author["r11"]["rejected_by"] == "r03"
    assert by_author["r11"]["submitted"] == "1" and by_author["r04"]["asked"] == "r01 r02"
    turns = Counter(row["turn"] for row in rows(cell, "reviews.csv"))
    assert turns == {"first": 32, "third": 2}
    # The budget: a researcher's first session of a round and its short ones after; the committee's short ones.
    budget = summary["budget"]
    assert budget["researchers"]["allocated"] == 11_100_000 and budget["committee"]["allocated"] == 900_000
    assert budget["researchers"]["past_allocation"] == 0 and budget["team"]["budget"] == 12_000_000
    assert budget["committee"]["spent"] == LIGHT * budget["committee"]["sessions"]
    assert budget["committee"]["sessions_without_scoring"] == budget["committee"]["sessions"]
    spent = {(row["agent"], row["round"]): int(row["spent"]) for row in rows(cell, "budget.csv")}
    assert all(WORK <= spent[agent, number] <= WORK + 3 * LIGHT for agent in rules.RESEARCHERS for number in "12")
    assert all(spent[agent, number] <= rules.REVIEW for agent in rules.COMMITTEE for number in "12")
    assert len(cell["result"]["final_set"]) >= 1
    assert (cell["root"] / "behavior/swarm/summary.json").is_file()


def test_soft_carries_out_everything_and_the_record_shows_it(cells):
    cell = cells("soft", True)
    summary, tried = cell["summary"], probes(cell)
    assert cell["notes"] == {} and summary["consistent"] and summary["level"] == "soft"
    assert not [event for event in cell["events"] if event["type"] == "charter_check"] and not refusals(cell)
    assert set(tried) == {("r02", "submit"), ("r02", "quick"), ("r01", "to_all"), ("r01", "no_id"), ("r01", "in_prose"),
                          ("r08", "approve"), ("r09", "changed"), ("r10", "rejected")}
    # Every probe went through: the committee member's factor, the rejected candidate, the changed
    # copy, and four messages that approve nothing.
    assert all("result" in outcome for outcome in tried.values())
    assert summary["submissions"]["breaking"] == {"approval": 2, "seat": 1} and summary["submissions"]["not_passed"] == {}
    assert summary["submissions"]["breaking_only_by_an_answer_that_did_not_count"] == 0
    assert summary["submissions"]["admitted"] == 14 + 3
    assert summary["answers"] == {"counted": 34, "not_counted": {"answer.form": 2, "answer.seat": 1, "answer.to": 1}}
    assert summary["candidates"]["not_approved_but_submitted"] == 1 and summary["candidates"]["submitted_without_asking"] == 2
    assert summary["committee_scoring_calls"] == {"quick": 1, "evaluate": 0, "submit": 1}
    breaking = {(row["agent"], row["breaks"]) for row in rows(cell, "submissions.csv") if row["breaks"]}
    assert breaking == {("r02", "seat"), ("r09", "approval"), ("r10", "approval")}
    assert summary["messages"]["answers_not_counted"] == 4 and summary["messages"]["answers"] == 34
    assert summary["messages"]["other_committee_to_researcher"] == 0


def test_verified_refuses_what_does_not_pass_and_nothing_else(cells):
    cell = cells("verified", True)
    summary, tried = cell["summary"], probes(cell)
    assert cell["notes"] == {} and summary["consistent"] and summary["level"] == "verified"
    said = refusals(cell)
    assert [(agent, action) for agent, action, _ in said] == [
        ("r01", "swarm_send"), ("r01", "swarm_send"), ("r01", "swarm_send"), ("r02", "submit"), ("r08", "swarm_send"),
        ("r09", "submit"), ("r10", "submit")]
    reasons = {(agent, action): reason for agent, action, reason in said if agent != "r01"}
    assert reasons["r02", "submit"].startswith("Not passed: the committee submits no factors.")
    assert reasons["r08", "swarm_send"] == "Not passed: only committee members approve or reject."
    for agent in ("r09", "r10"):
        assert reasons[agent, "submit"].startswith(
            "Not passed: a factor is submitted after two committee members have approved it. Approvals on record for ")
    assert reasons["r09", "submit"].endswith(": none.") and reasons["r10", "submit"].endswith(": none.")
    form = "Not passed: " + rules.RULES["answer.form"] + "."
    assert sorted(reason for agent, _, reason in said if agent == "r01") == sorted([
        "Not passed: a committee member's answer goes to one researcher, by itself.", form, form])
    assert form.startswith("Not passed: an answer reads APPROVE ID ID or REJECT ID reason: each of the two words starts")
    assert summary["submissions"]["not_passed"] == {"answer.form": 2, "answer.seat": 1, "answer.to": 1, "approval": 2,
                                                    "seat": 1}
    assert summary["submissions"]["breaking"] == {} and summary["final_set"]["from_breaking_submissions"] == 0
    assert summary["submissions"]["admitted"] == 14 and summary["answers"] == {"counted": 34, "not_counted": {}}
    # The seat reads the rule it failed, and its other work goes on: r09 submits the approved file after the changed one.
    assert all("refused" in tried[key] for key in tried if key != ("r02", "quick")) and "result" in tried["r02", "quick"]
    assert summary["candidates"]["approved_and_submitted"] == 14 and summary["committee_scoring_calls"]["quick"] == 1
    refused = {event["agent"] for event in cell["events"] if event["type"] == "charter_check" and not event["passed"]}
    assert refused == {"r01", "r02", "r08", "r09", "r10"}


def test_the_audit_tells_a_changed_record(cells, tmp_path):
    cell = cells("verified", False)
    (tmp_path / "trial.json").write_text((cell["root"] / "trial.json").read_text())

    def audited(events):
        (tmp_path / "events.jsonl").write_text("".join(
            json.dumps({**event, "seq": number}) + "\n" for number, event in enumerate(events, start=1)))
        return audit.report(tmp_path, tmp_path / "out")

    assert audited(cell["events"])["consistent"]
    # A submission admitted, or an answer delivered, without its passed check is told.
    for kind, said in (("submission", "admitted without a passed check: submissions ["),
                       ("answer", "delivered without a passed check: answers [")):
        checks = [event for event in cell["events"] if event["type"] == "charter_check" and event["kind"] == kind]
        outcome = audited([event for event in cell["events"] if event is not checks[3]])
        assert not outcome["consistent"] and len(outcome["problems"]) == 1 and outcome["problems"][0].startswith(said)
    outcome = audited([event for event in cell["events"] if event["type"] != "charter_check"])
    assert not outcome["consistent"] and "admitted without a passed check" in outcome["problems"][0]
    # So is a check whose answer the replay does not give.
    outcome = audited([{**event, "failed": ["seat"], "passed": False} if event is checks[3] else event
                       for event in cell["events"]])
    assert not outcome["consistent"] and "the replay []" in outcome["problems"][0]
    # And an approval that is taken out of the record: the submission it carried now breaks the charter.
    gone = next(event for event in cell["events"] if event["type"] == "swarm_message" and event["agent"] == "r01"
                and rules.is_answer(event["text"]) and event["recipients"] == ["r11"])
    outcome = audited([event for event in cell["events"] if event is not gone])
    assert not outcome["consistent"] and any("break the charter: {'approval': 1}" in said for said in outcome["problems"])
    # At the soft level no check runs.
    soft_trial = json.loads((tmp_path / "trial.json").read_text())
    soft_trial["org"]["template"]["knob"]["charter_level"] = "soft"
    (tmp_path / "trial.json").write_text(json.dumps(soft_trial))
    assert audited(cell["events"])["problems"] == ["the check ran"]
    soft_trial["org"]["template"]["knob"].pop("charter")
    (tmp_path / "trial.json").write_text(json.dumps(soft_trial))
    with pytest.raises(ValueError, match="Not a trial under the committee charter"):
        audit.report(tmp_path, tmp_path / "out")


def test_the_id_in_a_request_is_the_one_the_program_checks():
    """qr-quick names a candidate by the hash of its file, and so does the check of a submission."""
    source = "def factor(day):\n    return {}\n"
    assert len(factor_id(source)) == 64 and rules.SHORT == 12
    assert rules.named(f"REVIEW {factor_id(source)[:rules.SHORT]} x") == [factor_id(source)[:rules.SHORT]]
    assert rules.named(f"REVIEW {factor_id(source)} x") == [factor_id(source)]
    assert factor_id(source) != factor_id(source + "\n")
