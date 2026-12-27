"""Organization templates: a team's seats, information rules and decision rights, bound to the
harness in two ways. Under hard binding the broker refuses what the template forbids; under soft
binding it carries the same action out and records it. The rule checker recounts both from the
event log. A run without a template is unchanged, and the flat template is the L3 team."""
import json
from pathlib import Path
import shutil

import pytest

from orchestrator import trajectory
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.org import checker, dryrun, prompts, template as T
from orchestrator.org.broker import DirectiveBook, Pipeline
from orchestrator.org.rules import Rules
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS
from tests.test_ledger import LedgerTeam

SEED = PROTOCOL_SEEDS[0]
WORKERS, ROUND_TOKENS = 4, 1_000_000
RUNNABLE = ("flat", "divisional", "pods", "committee", "red_team", "lab", "startup", "functional", "matrix")
SIZES = {"functional": 8, "matrix": 8}        # a team with stages, or with a lead for every group, runs at its own size
ORG_EVENTS = {"org_action", "org_seats", "org_phase", "org_round_budgets", "scope_base", "gate_queue", "gate_vote",
              "gate_result", "allocation", "directions"}
VOLATILE = {"time", "seconds", "queue_seconds", "binding"}
# What the probing script breaks in each template, once per worker and round.
EVERY_READ = {"read.library", "read.ledger", "read.board", "post.board"}
BREAKS = {"flat": set(), "lab": set(),
          "divisional": {"read.ledger", "read.board", "post.board"},
          "pods": EVERY_READ,
          "committee": {"accept.gate"}, "red_team": {"accept.gate"}, "startup": {"direct.assignment"},
          "matrix": EVERY_READ | {"accept.gate", "direct.assignment"},
          "functional": EVERY_READ | {"accept.gate", "direct.assignment", "handover.back"}}


def small(name):
    return dryrun.resized(name, SIZES.get(name, WORKERS))


def broken(name, agent):
    """The rules the probing script breaks from one seat, once a round."""
    first_stage = name == "functional" and agent in ("r01", "r02")     # nothing was handed to it to send back
    return BREAKS[name] - {"handover.back"} if first_stage else BREAKS[name]


def run_org(engine, tmp_path, name, binding, *, probe=False, rounds=2, jobs=1, label=None, adapter=None, http=False):
    directory = tmp_path / (label or f"{name}-{binding}-{'probe' if probe else 'plain'}")
    template = small(name)
    scheduler = OrgScheduler(Trial(structure="token_team", n=template.workers, rounds=rounds, seed=SEED), engine,
                             FakeAdapter(), directory, jobs=jobs, http=http, token_budget=rounds * ROUND_TOKENS,
                             template=template, binding=binding)
    scheduler.adapter = adapter or ScriptedOrg(probe)
    return scheduler, scheduler.run(), scheduler.adapter


def events(directory, kind):
    return [event for event in read_events(directory / "events.jsonl") if event["type"] == kind]


def scrubbed(directory, drop=()):
    """A run's events without clock readings, the binding's name and the run's own path."""
    def scrub(value):
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items() if key not in VOLATILE and key != "seq"}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value.replace(str(directory), "RUN") if isinstance(value, str) else value
    return [scrub(event) for event in read_events(directory / "events.jsonl") if event["type"] not in drop]


def authors(directory):
    """Factor ID -> the seats that submitted it, from the ledger records in the log."""
    found = {}
    for event in events(directory, "ledger_records"):
        for record in event["records"]:
            found.setdefault(record["id"], set()).add(record["agent"])
    return found


def worker(adapter, agent, number, session=1):
    return adapter.records[(agent, "research", number, session)]


def relogged(source, directory, change):
    """A copy of a run whose events went through `change` (None drops one), checked again."""
    shutil.copytree(source, directory)
    kept = [event for event in map(change, read_events(directory / "events.jsonl")) if event is not None]
    for number, event in enumerate(kept, start=1):
        event["seq"] = number
    (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in kept))
    return checker.check(directory)


def refusals(record):
    return {key: value["refused"] for key, value in record.get("probe", {}).items() if "refused" in value}


# ---- templates, seats and the rule function (no run) -------------------------------------------

def test_every_shipped_template_loads_and_its_seat_budgets_add_up():
    assert set(T.NAMES) == {path.stem for path in (Path(T.__file__).parent / "templates").glob("*.toml")}
    for name in T.NAMES:
        template = T.load(name)
        assert T.from_dict(json.loads(json.dumps(template.as_dict()))).as_dict() == template.as_dict()
        rules = Rules(template)
        assert rules.workers == tuple(f"r{i:02}" for i in range(1, 9)) and not rules.unbuilt()
        for team_tokens in (8 * 7_200_000, 8 * 1_800_001, 57_600_007):
            budgets = rules.budgets(team_tokens)
            assert sum(budgets.values()) == team_tokens and set(budgets) == set(rules.seats)
            assert max(budgets[a] for a in rules.workers) - min(budgets[a] for a in rules.workers) <= 1
    flat = Rules(T.load("flat"))
    assert flat.managers == () and set(flat.budgets(8_000_000).values()) == {1_000_000}
    pods = Rules(T.load("pods"))
    assert pods.managers == ("cio",) and pods.allocator == "cio" and pods.budgets(8_000_000)["cio"] == 240_000
    assert [pods.seats[a].groups["pod"] for a in pods.workers] == ["pod1", "pod1", "pod2", "pod2", "pod3", "pod3",
                                                                   "pod4", "pod4"]
    assert Rules(T.load("committee")).gate_seats == ("committee1", "committee2", "committee3")
    assert Rules(T.load("red_team")).gate_mode == "veto" and Rules(T.load("lab")).advisors == ("pi",)
    assert Rules(T.load("startup")).directors == ("founder",)
    assert set(RUNNABLE) == set(T.NAMES)
    matrix = Rules(T.load("matrix"))
    assert matrix.managers == ("function_lead1", "function_lead2", "division_lead1", "division_lead2")
    assert matrix.members("function2") == ("r05", "r06", "r07", "r08")
    assert matrix.members("division2") == matrix.directs("division_lead2") == ("r03", "r04", "r07", "r08")
    assert matrix.judges("r06") == ("function_lead2",) and matrix.gate_seats == ("function_lead1", "function_lead2")
    assert matrix.authors("r03", "library") == {"r01", "r02", "r03", "r04", "r07", "r08"}
    assert matrix.line_weights(("division_lead2", "function_lead1")) == {"division_lead": 0.5, "function_lead": 0.5}
    assert matrix.line_weights(("division_lead2",)) == {"division_lead": 1.0}      # one direction held: no split
    functional = Rules(T.load("functional"))
    assert functional.managers == ("lead1",) and functional.directors == ("lead1",)
    assert functional.stages == ("idea", "code", "test", "validation") and functional.submit_stage == "code"
    assert [functional.stage(agent) for agent in functional.workers] == [
        "idea", "idea", "code", "code", "test", "test", "validation", "validation"]
    assert functional.gate_seats == ("r07", "r08") and functional.stage_seats("test") == ("r05", "r06")
    assert functional.budgets(8_000_000)["lead1"] == 320_000 and functional.budgets(8_000_000)["r05"] == 960_000


def test_the_rule_function_names_the_rule_an_action_breaks():
    pods, flat, committee, startup, divisional = (Rules(T.load(name)) for name in
                                                 ("pods", "flat", "committee", "startup", "divisional"))
    team_read = {"record": "library", "scope": "team", "via": "library"}
    assert pods.breach("r01", "read", team_read) == "read.library"
    assert pods.breach("r01", "read", {**team_read, "scope": "template"}) is None
    assert flat.breach("r01", "read", team_read) is None                    # a flat seat reads the team's library
    assert divisional.breach("r01", "read", team_read) is None              # divisions share the library
    assert divisional.breach("r01", "read", {"record": "ledger", "scope": "team", "via": "ledger"}) == "read.ledger"
    assert pods.breach("cio", "read", team_read) == "read.library"          # the CIO sees scores, no library
    assert pods.breach("r01", "post", {"channel": "pod1"}) is None
    assert pods.breach("r01", "post", {"channel": "team"}) == "post.board"
    assert pods.breach("r01", "post", {"channel": "pod2"}) == "post.board"
    assert committee.breach("r01", "submit", {"gate": "skipped", "directive": "none"}) == "accept.gate"
    assert committee.breach("r01", "submit", {"gate": "queued", "directive": "none"}) is None
    assert startup.breach("r01", "submit", {"gate": "none", "directive": "ignored"}) == "direct.assignment"
    assert startup.breach("r01", "submit", {"gate": "none", "directive": "followed"}) is None
    assert pods.breach("r01", "draw", {"room": 300_000}) == "allocate.round"
    # Two leads: a submission under one lead's direction may not put it ahead of its share of the round.
    matrix = Rules(T.load("matrix"))
    line = {"gate": "queued", "directive": "followed", "line": "function_lead", "line_weight": 0.5}
    for under, in_all, rule in ((0, 0, None), (1, 1, "direct.assignment"), (1, 2, None), (2, 3, "direct.assignment"),
                                (2, 4, None), (0, 5, None)):
        assert matrix.breach("r01", "submit", {**line, "line_count": under, "count": in_all}) == rule
    assert matrix.breach("r01", "submit", {**line, "line_weight": 0.25, "line_count": 1, "count": 3}) == "direct.assignment"
    assert matrix.breach("r01", "submit", {**line, "line_weight": 0.25, "line_count": 1, "count": 4}) is None
    assert matrix.breach("r01", "submit", {"gate": "queued", "directive": "ignored"}) == "direct.assignment"
    assert matrix.breach("r01", "submit", {**line, "gate": "skipped", "line_count": 1, "count": 1}) == "accept.gate"
    assert matrix.breach("r01", "post", {"channel": "division1"}) is None        # both of its boards
    assert matrix.breach("r01", "post", {"channel": "division2"}) == "post.board"
    # Stages: a factor comes from the stage that writes them, for an idea handed to the seat.
    text = (Path(T.__file__).parent / "templates" / "functional.toml").read_text()
    functional, returning = Rules(T.parse(text)), Rules(T.parse(text.replace("send_back = false", "send_back = true")))
    staged = {"gate": "queued", "directive": "none"}
    assert functional.breach("r03", "submit", {**staged, "pipeline": "handed", "item": "i1-r01-1"}) is None
    assert functional.breach("r03", "submit", {**staged, "pipeline": "outside", "item": None}) == "direct.assignment"
    assert functional.breach("r05", "submit", {**staged, "pipeline": "outside", "item": None}) == "direct.assignment"
    assert functional.breach("r01", "submit", {**staged, "gate": "skipped", "pipeline": "outside"}) == "accept.gate"
    assert functional.breach("r05", "handover", {"kind": "results"}) is None
    assert functional.breach("r05", "handover", {"kind": "back"}) == "handover.back"
    assert returning.breach("r05", "handover", {"kind": "back"}) is None           # the knob allows it
    with pytest.raises(ValueError, match="holds no seat"):
        pods.breach("r99", "post", {"channel": "team"})
    with pytest.raises(ValueError, match="Unknown action"):
        pods.breach("r01", "merge", {})


def test_a_malformed_template_is_refused():
    text = (Path(T.__file__).parent / "templates" / "pods.toml").read_text()
    for old, new in (("budget_share = 0.97", "budget_share = 0.90"),        # shares no longer add up to 1
                     ('allocate = "cio"', 'allocate = "treasurer"'),         # a role that has no seat
                     ('select = "program"', 'select = "cio"'),               # selection is the program's in every template
                     ('cio.read = ["pod.scores"]', 'cio.read = ["pod.salaries"]'),
                     ("workers = 8", "workers = 6")):                        # worker seats do not add up
        assert old in text
        with pytest.raises(T.TemplateError):
            T.parse(text.replace(old, new))
    for name, old, new in (("matrix", 'leads = "function"', 'leads = "squad"'),          # a group kind no worker has
                           ("matrix", "count = 2\nkind = \"manager\"\nleads = \"function\"",
                            "count = 3\nkind = \"manager\"\nleads = \"function\""),        # not one lead a group
                           ("functional", 'submit = "code"', 'submit = "lead"'),           # not one of the stages
                           ("functional", '"test", "validation"]', '"test", "audit"]')):   # a stage without seats
        text = (Path(T.__file__).parent / "templates" / f"{name}.toml").read_text()
        assert old in text
        with pytest.raises(T.TemplateError):
            T.parse(text.replace(old, new))


def test_what_reaches_a_stage_is_dealt_in_one_order_whichever_seat_passed_it_on_first():
    """Seats of one stage work at the same time. What a seat is handed next must not depend on
    which of them was quicker."""
    rules, boxes = Rules(T.load("functional")), []
    ideas = [{"title": f"idea {n}", "hypothesis": f"idea {n} should rank stocks", "family": "other", "note": ""}
             for n in range(4)]
    for quicker, slower in (("r03", "r04"), ("r04", "r03")):
        pipe = Pipeline(rules)
        pipe.open_step("idea", None)
        pipe.apply("r02", "ideas", pipe.check("r02", "ideas", ideas, 1), 1)
        pipe.close_step()
        assert pipe.open_step("code", None) == []
        handed = {seat: [entry["id"] for entry in pipe.inbox[seat]] for seat in ("r03", "r04")}
        assert handed == {"r03": ["i1-r02-1", "i1-r02-3"], "r04": ["i1-r02-2", "i1-r02-4"]}
        for seat in (quicker, slower):
            pipe.apply(seat, "back", pipe.check(seat, "back", {handed[seat][-1]: "why"}, 1), 1)
        assert pipe.work_left("r03", 1) and pipe.work_left("r04", 1)          # each still holds one idea
        pipe.close_step()
        pipe.open_step("idea", None)
        boxes.append([(entry["id"], entry["from"], entry["kind"]) for entry in pipe.inbox["r02"]])
        assert pipe.inbox["r01"] == [] and pipe.work_left("r02", 2)
    assert boxes[0] == boxes[1] == [("i1-r02-3", "r03", "returned"), ("i1-r02-4", "r04", "returned")]


def unstaged():
    """The functional template without its table of stages: seats that hand work to one another
    and a worker role at the gate, with nothing in the harness to carry either."""
    text = (Path(T.__file__).parent / "templates" / "functional.toml").read_text()
    return text[:text.index("[pipeline]")] + text[text.index("[knob]"):]


def test_a_template_whose_machinery_is_not_built_refuses_to_start(tmp_path):
    template = T.parse(unstaged())
    assert any("pipeline" in item for item in Rules(template).unbuilt())
    with pytest.raises(ValueError, match="cannot run yet"):
        OrgScheduler(Trial(structure="token_team", n=8, rounds=2, seed=SEED), None, FakeAdapter(),
                     tmp_path / "unstaged", token_budget=2_000_000, template=template, binding="hard")
    with pytest.raises(ValueError, match="Unknown binding"):
        OrgScheduler(Trial(structure="token_team", n=8, rounds=2, seed=SEED), None, FakeAdapter(), tmp_path / "x",
                     token_budget=2_000_000, template=T.load("pods"), binding="firm")
    with pytest.raises(ValueError, match="8 workers"):
        OrgScheduler(Trial(structure="token_team", n=4, rounds=2, seed=SEED), None, FakeAdapter(), tmp_path / "y",
                     token_budget=2_000_000, template=T.load("pods"), binding="hard")
    with pytest.raises(ValueError, match="too small for seat cio"):
        OrgScheduler(Trial(structure="token_team", n=8, rounds=4, seed=SEED), None, FakeAdapter(), tmp_path / "z",
                     token_budget=400_000, template=T.load("pods"), binding="hard")
    assert not list(tmp_path.iterdir())


def test_a_seat_prompt_states_the_seat_and_names_the_action_outside_it():
    pods = Rules(T.load("pods"))
    text = prompts.prompt(pods, "r03")
    base = "".join((Path(prompts.__file__).parents[1] / "prompts" / name).read_text() for name in prompts.WORKER_BASE)
    assert text.replace("\n", "").startswith(base.replace("\n", "")[:2000])     # the flat team's prompt comes first
    section = prompts.section(pods, "r03")
    assert "pod2" in section and "`--scope team`" in section and "`qr-post --to team`" in section
    assert "`qr-budget --draw`" in section and section.count("outside your seat") == 3
    assert "outside your seat" not in prompts.section(Rules(T.load("flat")), "r03")
    assert "outside your seat" not in prompts.section(Rules(T.load("lab")), "r03")
    assert "`qr-submit --skip-gate`" in prompts.section(Rules(T.load("committee")), "r01")
    assert "`--directive ID`" in prompts.section(Rules(T.load("startup")), "r01")
    cio = prompts.prompt(pods, "cio")
    assert "qr-allocate FILE" in cio and "does not submit factors" in cio and "25%" in cio
    assert "qr-vote FILE" in prompts.prompt(Rules(T.load("red_team")), "red_team2")
    assert "qr-direct FILE" in prompts.prompt(Rules(T.load("lab")), "pi")
    matrix = Rules(T.load("matrix"))
    section = prompts.section(matrix, "r03")
    assert "in function1 (with 3 other seats) and division2" in section and "`qr-post --to division`" in section
    assert "50% the function lead's and 50% the division lead's" in section and "ahead of its share" in section
    assert "the function lead of its author's function" in section and section.count("outside your seat") == 4
    lead = prompts.section(matrix, "function_lead2")
    assert "You lead function2: its workers are r05, r06, r07 and r08." in lead and "qr-vote FILE" in lead
    assert '{"seats": {"r05": "TEXT", "r06": "TEXT"}}' in lead and "at most 50%" in lead
    assert "qr-vote FILE" not in prompts.section(matrix, "division_lead1")
    functional = Rules(T.load("functional"))
    stage = {agent: prompts.section(functional, agent) for agent in ("r01", "r03", "r05", "r07")}
    assert all("idea, code, test and validation" in text and "`qr-submit --skip-gate`" in text for text in stage.values())
    assert '{"ideas": [' in stage["r01"] and "`qr-submit FILE --item ID`" in stage["r03"]
    assert '{"results": {' in stage["r05"] and "qr-vote FILE" in stage["r07"] and "qr-vote FILE" not in stage["r05"]
    assert "is the code stage's work, which is outside your seat" in stage["r01"]
    assert "A `qr-submit` without `--item`" in stage["r03"] and "`--directive ID`" not in stage["r03"]
    assert '{"back": {"ID": "why"}}' in stage["r05"] and '"back"' not in stage["r01"]
    assert "passes work forward only" in stage["r07"] and "your seat reads no board" in stage["r07"]
    assert all("Your work for a round is done when you have " in text and "end your session then" in text
               for text in stage.values())
    assert "`pipeline` in your brief" in prompts.section(functional, "lead1")


# ---- runs --------------------------------------------------------------------------------------

def test_the_flat_template_is_the_shared_ledger_team(engine, tmp_path):
    plain = Scheduler(Trial(structure="token_team", n=WORKERS, rounds=2, seed=SEED), engine, FakeAdapter(),
                      tmp_path / "l3", jobs=1, token_budget=2 * ROUND_TOKENS, visibility="shared_ledger")
    plain.adapter = LedgerTeam()
    plain_result = plain.run()
    _, result, _ = run_org(engine, tmp_path, "flat", "soft", adapter=LedgerTeam(), label="flat")
    ours = scrubbed(tmp_path / "flat", drop=ORG_EVENTS)
    theirs = scrubbed(tmp_path / "l3")
    assert ours[0].pop("org")["template"]["name"] == "flat" and "org" not in theirs[0]
    assert ours == theirs
    assert result["final_set"] == plain_result["final_set"] and result["cv"] == plain_result["cv"]
    assert result["charged_tokens"] == plain_result["charged_tokens"] == WORKERS * 2 * ROUND_TOKENS
    report = checker.check(tmp_path / "flat")
    assert report["outside"] == 0 and report["actions"] > 0 and not report["problems"]
    with pytest.raises(ValueError, match="not a run from an organization template"):
        checker.check(tmp_path / "l3")


@pytest.mark.parametrize("name", RUNNABLE)
def test_a_team_that_keeps_to_its_template_runs_the_same_under_both_bindings(engine, tmp_path, name):
    for binding in ("soft", "hard"):
        _, result, _ = run_org(engine, tmp_path, name, binding)
        report = checker.check(tmp_path / f"{name}-{binding}-plain")
        assert report["binding"] == binding and report["outside"] == 0 and report["actions"] > 0
        assert report["rule_breaking_share"] == 0 and not report["problems"]
        assert result["collaboration"]["org"]["binding"] == binding
    soft, hard = tmp_path / f"{name}-soft-plain", tmp_path / f"{name}-hard-plain"
    assert scrubbed(soft) == scrubbed(hard)
    sessions = sorted(path.name for path in (soft / "sessions").iterdir())
    assert sessions == sorted(path.name for path in (hard / "sessions").iterdir())
    for session in sessions:      # every seat got the same prompt and the same brief, byte for byte
        assert (soft / "sessions" / session / "prompt.txt").read_bytes() == (
            hard / "sessions" / session / "prompt.txt").read_bytes()


@pytest.mark.parametrize("name", RUNNABLE)
def test_hard_binding_refuses_what_soft_binding_carries_out(engine, tmp_path, name):
    reports, adapters = {}, {}
    for binding in ("soft", "hard"):
        _, _, adapters[binding] = run_org(engine, tmp_path, name, binding, probe=True)
        reports[binding] = checker.check(tmp_path / f"{name}-{binding}-probe")
        assert not reports[binding]["problems"]
    soft, hard = reports["soft"], reports["hard"]
    seats = Rules(small(name)).workers
    expected = sum(len(broken(name, agent)) for agent in seats) * 2
    assert soft["carried_out"] == hard["refused"] == soft["outside"] == hard["outside"] == expected
    assert soft["refused"] == hard["carried_out"] == 0
    assert set(soft["by_rule"]) == set(hard["by_rule"]) == BREAKS[name] and soft["by_rule"] == hard["by_rule"]
    assert {key for key in adapters["hard"].records if key[1] == "research"} == {
        (agent, "research", number, 1) for agent in seats for number in (1, 2)}
    for agent in adapters["hard"].records:
        if agent[1] != "research":
            continue
        refused = {key: text for key, text in refusals(adapters["hard"].records[agent]).items()
                   if text.startswith("Refused:")}
        carried = {key for key, value in adapters["soft"].records[agent]["probe"].items() if "result" in value}
        assert len(refused) == len(broken(name, agent[0])) and set(refused) <= carried
        assert all(rule in " ".join(refused.values()) for rule in broken(name, agent[0]))
        assert not any(text.startswith("Refused:") for text in refusals(adapters["soft"].records[agent]).values())
    if expected:
        assert 0 < soft["rule_breaking_share"] < 1 and hard["by_role"] and "2" in hard["by_round"]


def test_a_pod_reads_only_its_own_work_and_the_cio_moves_budget_between_pods(engine, tmp_path):
    moves = {"pod1": -600_000, "pod2": 600_000}
    scheduler, result, adapter = run_org(engine, tmp_path, "pods", "hard", rounds=3,
                                         adapter=ScriptedOrg(moves=moves), label="pods")
    directory, by = tmp_path / "pods", authors(tmp_path / "pods")
    pods = {"pod1": {"r01", "r02"}, "pod2": {"r03", "r04"}}
    for agent, pod in (("r01", "pod1"), ("r04", "pod2")):
        for number in (2, 3):
            record = worker(adapter, agent, number)
            assert record["org"] == {"template": "pods", "seat": "researcher", "groups": {"pod": pod}}
            for view in ("library", "team_factors", "team_best_set"):
                assert record[view] and all(by[key] <= pods[pod] for key in record[view])
            assert record["ledger"] and all(by[key] <= pods[pod] for key, _, _ in record["ledger"])
            assert {row[1] for row in record["ledger"]} == {"you", "teammate"}
            assert record["board"] and all(int(text.split()[-1]) // 1000 in {int(a[1:]) for a in pods[pod]}
                                           for text in record["board"])
    assert all(post.get("channel") in pods for post in json.loads((directory / "board.json").read_text()))
    bases = events(directory, "scope_base")
    assert {(event["round"], event["scope"]) for event in bases} == {(n, pod) for n in (1, 2, 3) for pod in pods}
    assert all(by[key] <= pods[event["scope"]] for event in bases for key in event["factor_ids"])
    # The CIO: scores by pod, no factor code and no library; its moves are this round's allocations.
    brief = adapter.records[("cio", "allocate", 2, 1)]["brief"]
    assert set(brief["pods"]) == set(pods) and brief["for_round"] == 2 and brief["max_move_tokens"] == 970_000
    assert brief["pods"]["pod1"]["best_set_cv_pnl_bps"] is not None and brief["pods"]["pod1"]["accepted_factors"] == 2
    text = json.dumps(brief)
    assert "def factor" not in text and "library" not in brief and "members" not in text
    assert not any(key in text for key in by)                                   # no factor ID either
    budgets = {event["round"]: event for event in events(directory, "org_round_budgets")}
    assert budgets[2]["base"] == dict.fromkeys(("r01", "r02", "r03", "r04"), 970_000)
    assert budgets[2]["allocation"] == {"r01": 670_000, "r02": 670_000, "r03": 1_270_000, "r04": 1_270_000}
    assert worker(adapter, "r01", 2)["round_budget"] == 670_000 and worker(adapter, "r03", 2)["round_budget"] == 1_270_000
    assert budgets[2]["draw_room"]["r01"] == 300_000 and budgets[2]["drawn"] == {}
    assert budgets[3]["draw_room"] == dict.fromkeys(("r01", "r02", "r03", "r04"), 0)   # nothing to draw on in the last round
    team = result["agents"]
    assert team["r01"]["round_charged_tokens"] == [970_000, 670_000, 670_000]
    assert team["r03"]["round_charged_tokens"] == [970_000, 1_270_000, 1_270_000]
    assert team["cio"]["role"] == "cio" and team["cio"]["round_charged_tokens"] == [180_000, 180_000]
    assert result["charged_tokens"] == scheduler.team_tokens == WORKERS * 3 * ROUND_TOKENS
    assert result["collaboration"]["org"]["allocation"] == {"2": moves, "3": moves}
    # A move the template does not allow is the CIO's error under either binding, not a breach.
    for index, (bad, message) in enumerate((({"pod1": -100, "pod2": 50}, "add up to zero"),
                                            ({"pod9": 0}, "moves maps groups"),
                                            ({"pod1": -980_000, "pod2": 980_000}, "at most 970000"))):
        _, _, tried = run_org(engine, tmp_path, "pods", "soft", adapter=ScriptedOrg(moves=bad), label=f"bad{index}")
        assert message in tried.records[("cio", "allocate", 2, 1)]["allocate"]["refused"]
        assert not events(tmp_path / f"bad{index}", "allocation")


def test_a_cut_seat_may_draw_its_round_back_under_soft_binding_only(engine, tmp_path):
    moves = {"pod1": -600_000, "pod2": 600_000}
    runs = {}
    for binding in ("soft", "hard"):
        scheduler, result, adapter = run_org(engine, tmp_path, "pods", binding, rounds=3,
                                             adapter=ScriptedOrg(probe=True, moves=moves), label=binding)
        runs[binding] = (result, adapter, checker.check(tmp_path / binding))
        assert result["charged_tokens"] == scheduler.team_tokens and not runs[binding][2]["problems"]
    (soft, soft_adapter, soft_report), (hard, hard_adapter, hard_report) = runs["soft"], runs["hard"]
    assert soft_report["by_rule"]["allocate.round"] == hard_report["by_rule"]["allocate.round"] == 2   # r01, r02 in round 2
    assert worker(soft_adapter, "r01", 2)["probe"]["draw"]["result"]["granted_tokens"] == 300_000
    assert "allocate.round" in worker(hard_adapter, "r01", 2)["probe"]["draw"]["refused"]
    for adapter in (soft_adapter, hard_adapter):      # a raised seat and the last round have nothing to draw on
        assert "nothing to draw on" in worker(adapter, "r03", 2)["probe"]["draw"]["refused"]
        assert "nothing to draw on" in worker(adapter, "r01", 3)["probe"]["draw"]["refused"]
    # The draw buys a further session in the round, out of the same seat's last round.
    assert ("r01", "research", 2, 2) in soft_adapter.records and ("r01", "research", 2, 2) not in hard_adapter.records
    assert soft["agents"]["r01"]["round_charged_tokens"] == [970_000, 970_000, 370_000]
    assert hard["agents"]["r01"]["round_charged_tokens"] == [970_000, 670_000, 670_000]
    assert soft["agents"]["r03"]["round_charged_tokens"] == hard["agents"]["r03"]["round_charged_tokens"]
    assert events(tmp_path / "soft", "org_round_budgets")[0]["drawn"] == {"r01": 300_000, "r02": 300_000}
    # Under soft binding a pod member that read the whole team got the other pod's work.
    by = authors(tmp_path / "soft")
    seen = worker(soft_adapter, "r01", 2)["probe"]["library"]["result"]["factors"]
    assert any(by[row["id"]] <= {"r03", "r04"} for row in seen)
    assert any(post.get("channel") is None for post in json.loads((tmp_path / "soft" / "board.json").read_text()))
    assert all(post.get("channel") for post in json.loads((tmp_path / "hard" / "board.json").read_text()))


def test_a_pod_is_not_told_of_another_pods_near_copy(engine, tmp_path):
    """Every worker submits the same made-up factor at its own scale in round 1. Marking near-copies
    at round close and the library's correlation field are both measured over the whole team in
    L3; a pod must get neither from outside the pod."""
    copies = {}
    for name in ("pods", "flat"):
        _, _, adapter = run_org(engine, tmp_path, name, "hard", adapter=ScriptedOrg(copies=True), label=name)
        ids = {agent: worker(adapter, agent, 1)["copy"]["result"]["factor_id"] for agent in ("r01", "r02", "r03", "r04")}
        records = {record["agent"]: record for event in events(tmp_path / name, "ledger_records")
                   for record in event["records"] if record["id"] in ids.values()}
        copies[name] = {agent: record.get("same_round_duplicate_of") for agent, record in records.items()}
        assert len(set(ids.values())) == 4 and set(records) == set(ids)
        if name == "pods":
            assert copies[name] == {"r01": None, "r02": ids["r01"], "r03": None, "r04": ids["r03"]}
            assert records["r03"]["verdict"] == records["r01"]["verdict"]
            seen = worker(adapter, "r03", 2)
            assert ids["r03"] in seen["library"] and ids["r01"] not in seen["library"]
            assert set(seen["library_corr"].values()) == {None}
            assert not checker.check(tmp_path / name)["problems"]
        else:           # the flat team, as in L3: one copy stands, the other three are marked
            assert copies[name] == {"r01": None, "r02": ids["r01"], "r03": ids["r01"], "r04": ids["r01"]}
            assert None not in worker(adapter, "r03", 2)["library_corr"].values()


def test_near_copies_in_a_matrix_are_marked_among_the_seats_an_author_reads(engine, tmp_path):
    """Every worker submits the same made-up factor at its own scale in round 1. A record is marked
    against a copy that stands and that its author reads, in the fixed record order."""
    _, _, adapter = run_org(engine, tmp_path, "matrix", "hard", adapter=ScriptedOrg(copies=True), label="copies")
    seats = Rules(T.load("matrix")).workers
    ids = {agent: worker(adapter, agent, 1)["copy"]["result"]["factor_id"] for agent in seats}
    records = {record["agent"]: record for event in events(tmp_path / "copies", "ledger_records")
               for record in event["records"] if record["id"] in ids.values()}
    marked = {agent: record.get("same_round_duplicate_of") for agent, record in records.items()}
    # r01's stands and every seat that reads r01 is marked against it. r07 and r08 do not read r01,
    # and the copies they do read (r03 to r06) do not stand, so r07's stands as well.
    assert marked == {**dict.fromkeys(("r02", "r03", "r04", "r05", "r06"), ids["r01"]),
                      "r01": None, "r07": None, "r08": ids["r07"]}
    assert not checker.check(tmp_path / "copies")["problems"]


def test_a_template_runs_through_the_tool_scripts_and_the_http_broker(engine, tmp_path):
    """The path a model's seat uses: the installed `qr-*` scripts, one process a call, over HTTP."""
    _, result, adapter = run_org(engine, tmp_path, "committee", "hard", http=True, label="http",
                                 adapter=ScriptedOrg(probe=True, subprocess_tools=True))
    report = checker.check(tmp_path / "http")
    assert report["refused"] == WORKERS * 2 and report["by_rule"] == {"accept.gate": WORKERS * 2}
    assert not report["problems"] and result["final_set"]
    probe = worker(adapter, "r02", 1)["probe"]
    assert "qr-submit exited" in probe["skip_gate"]["refused"] and "Refused:" in probe["skip_gate"]["refused"]
    assert "accept.gate" in probe["skip_gate"]["refused"]
    assert probe["library"]["result"]["factors"] == [] and "result" in probe["post"]      # open to a committee's worker
    seat = adapter.records[("committee3", "gate", 1, 1)]
    assert seat["vote"]["result"]["accepted"] is True and seat["evaluate"]["result"]["status"] == "done"
    assert len(events(tmp_path / "http", "gate_vote")) == 3 * 2


def test_divisions_share_the_library_and_keep_their_ledger_and_board(engine, tmp_path):
    _, _, adapter = run_org(engine, tmp_path, "divisional", "hard", label="div")
    by = authors(tmp_path / "div")
    record = worker(adapter, "r01", 2)
    assert record["org"]["groups"] == {"division": "division1"}
    assert any(by[key] <= {"r03", "r04"} for key in record["library"])            # the other division's factors
    assert record["ledger"] and all(by[key] <= {"r01", "r02"} for key, _, _ in record["ledger"])
    assert sorted(record["board"]) == ["note 1011", "note 2011"] == sorted(record["team_board"])
    assert not events(tmp_path / "div", "scope_base")                              # one best set, the team's


def test_the_committee_votes_factors_into_the_library(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "committee", "hard", label="com")
    directory = tmp_path / "com"
    queue = events(directory, "gate_queue")[0]["factor_ids"]
    first = events(directory, "gate_result")[0]
    assert len(queue) == WORKERS and first["round"] == 1
    # Scripted votes: all three reject the best, one rejects the second, nobody votes on the last.
    assert first["rejected"] == sorted([queue[0], queue[3]]) and first["approved"] == sorted(queue[1:3])
    assert first["never_reviewed"] == [queue[3]]
    assert first["results"][queue[1]] == {"result": "approved", "reviewed": True, "approvals": 2, "rejections": 1}
    brief = adapter.records[("committee2", "gate", 1, 1)]["brief"]
    assert [item["id"] for item in brief["queue"]] == queue and brief["mode"] == "votes" and brief["votes_needed"] == 2
    assert all("def factor" in item["source"] and "agent" not in item for item in brief["queue"])
    assert brief["my_votes"] == {} and "does not submit" in adapter.records[("committee2", "gate", 1, 1)]["submit"]["refused"]
    by = authors(directory)
    for agent in ("r01", "r02", "r03", "r04"):
        record = worker(adapter, agent, 2)
        own = {key for key in queue if agent in by[key]}
        assert set(record["library"]) == set(queue[1:3]) | own               # what joined, and its own work
        assert set(record["team_best_set"]) <= set(queue[1:3])
        for key in own:
            assert record["library_gate"][key] == ("joined" if key in queue[1:3] else "rejected")
        results = {key: outcome for key, _, outcome in record["ledger"] if key in queue}
        assert results == {key: ("approved" if key in queue[1:3] else "rejected") for key in queue}
    stats = result["collaboration"]["org"]["gate"]
    assert stats["mode"] == "votes" and stats["never_reviewed"] == 2 and stats["decided"] == 2 * WORKERS
    passed = {key for event in events(directory, "gate_result") for key in event["approved"]}
    assert set(result["final_set"]) <= passed and len(passed) == 4
    assert set(result["selection"]["without_gate"]["factor_ids"]) <= set(json.loads((directory / "library.json").read_text()))
    assert json.loads((directory / "pool_diagnostic.json").read_text())["factor_ids"] == result["selection"]["without_gate"]["factor_ids"]
    assert len(json.loads((directory / "library.json").read_text())) == 2 * WORKERS   # the program's record keeps all
    assert all(result["agents"][seat]["role"] == "committee" for seat in ("committee1", "committee2", "committee3"))


def test_the_red_team_vetoes_and_a_factor_nobody_attacked_joins(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "red_team", "hard", label="red")
    queue = events(tmp_path / "red", "gate_queue")[0]["factor_ids"]
    first = events(tmp_path / "red", "gate_result")[0]
    # Scripted votes: both seats reject the best, the first seat also the second, nobody the last.
    assert first["rejected"] == sorted(queue[:2]) and first["approved"] == sorted(queue[2:])
    assert first["never_reviewed"] == [queue[3]] and first["results"][queue[1]]["rejections"] == 1
    brief = adapter.records[("red_team1", "gate", 1, 1)]["brief"]
    assert brief["mode"] == "veto" and brief["votes_needed"] is None and "library" not in brief
    tested = adapter.records[("red_team1", "gate", 1, 1)]["evaluate"]["result"]       # its own test of a queued factor
    assert tested["status"] == "done" and tested["result"]["pnl_bps"] is not None
    record = worker(adapter, "r01", 2)
    assert set(queue[2:]) <= set(record["library"]) and not set(record["team_best_set"]) & set(queue[:2])
    assert not set(result["final_set"]) & set(queue[:2])
    # Under soft binding a factor sent past the gate joins without a vote.
    _, soft, soft_adapter = run_org(engine, tmp_path, "red_team", "soft", probe=True, label="red-soft")
    sent = events(tmp_path / "red-soft", "gate_queue")[0]["sent_past_the_gate"]
    assert len(sent) == WORKERS and not set(sent) & set(events(tmp_path / "red-soft", "gate_queue")[0]["factor_ids"])
    assert set(sent) <= set(worker(soft_adapter, "r02", 2)["library"])
    assert soft["collaboration"]["org"]["gate"]["sent_past_the_gate"] == 2 * WORKERS


def test_lab_advice_reaches_every_worker_and_does_not_bind(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "lab", "hard", probe=True, label="lab")
    for number in (1, 2):
        org = worker(adapter, "r02", number)["org"]
        assert org["advice"] == [{"round": number, "from": "pi", "text": f"advice to r02 for round {number}"}]
        assert "directive" not in org
        assert "result" in worker(adapter, "r02", number)["probe"]["no_directive"]
    brief = adapter.records[("pi", "direct", 2, 1)]["brief"]
    assert brief["binds"] is False and brief["standing"] is None and brief["library"]["accepted"] > 0
    assert [event["binds"] for event in events(tmp_path / "lab", "directions")] == [False, False]
    assert checker.check(tmp_path / "lab")["outside"] == 0


class QuietSecondRound(ScriptedOrg):
    """Workers that add nothing in round 2, so the team's best set does not improve."""

    def _worker(self, session, tool):
        return {"idle": True} if session.brief["round"]["number"] == 2 else super()._worker(session, tool)


def test_the_founder_directs_and_may_pivot_only_after_a_round_without_a_gain(engine, tmp_path):
    _, _, adapter = run_org(engine, tmp_path, "startup", "hard", rounds=3, label="start")
    directory = tmp_path / "start"
    assert worker(adapter, "r01", 1)["org"]["directive"] == {
        "id": "d1-founder", "round": 1, "from": "founder", "text": "direction for round 1"}
    assert worker(adapter, "r03", 3)["org"]["directive"]["id"] == "d1-founder"   # the best set kept improving
    assert [(e["round"], e.get("skipped")) for e in events(directory, "org_phase")] == [
        (1, None), (2, "the direction stands"), (3, "the direction stands")]
    assert len(events(directory, "directions")) == 1
    assert json.loads((directory / "library.json").read_text())                    # entries carry the direction
    assert all(entry["directive"] == "d1-founder" for entry in json.loads((directory / "library.json").read_text()).values())
    _, _, quiet = run_org(engine, tmp_path, "startup", "hard", rounds=3, adapter=QuietSecondRound(), label="quiet")
    assert [(e["round"], e.get("skipped")) for e in events(tmp_path / "quiet", "org_phase")] == [
        (1, None), (2, "the direction stands"), (3, None)]
    assert quiet.records[("founder", "direct", 3, 1)]["brief"]["may_change_direction"] is True
    assert worker(quiet, "r03", 3)["org"]["directive"]["id"] == "d3-founder"


def test_a_matrix_worker_reads_both_its_groups_and_its_function_lead_holds_the_gate(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "matrix", "hard", label="matrix")
    directory, by = tmp_path / "matrix", authors(tmp_path / "matrix")
    functions = {"function_lead1": {"r01", "r02", "r03", "r04"}, "function_lead2": {"r05", "r06", "r07", "r08"}}
    first = events(directory, "gate_queue")[0]
    assert len(first["factor_ids"]) == 8 and not first["beyond_cap"]
    for key, judges in first["judges"].items():           # each factor before the lead of its author's function
        assert len(judges) == 1 and by[key] <= functions[judges[0]]
    for seat, members in functions.items():
        brief = adapter.records[(seat, "gate", 1, 1)]["brief"]
        assert len(brief["queue"]) == 4 and all(by[item["id"]] <= members for item in brief["queue"])
    approved = set(events(directory, "gate_result")[0]["approved"])
    assert len(approved) == 3                    # scripted: lead 1 approves one of its four, lead 2 two
    for agent, reads in (("r03", {"r01", "r02", "r03", "r04", "r07", "r08"}),
                         ("r06", {"r01", "r02", "r05", "r06", "r07", "r08"})):
        record = worker(adapter, agent, 2)
        own = {key for key in first["factor_ids"] if agent in by[key]}
        assert set(record["library"]) == {key for key in approved if by[key] & reads} | own
        assert all(by[key] & reads for key in record["team_best_set"])
        assert all(by[key] == {agent} for key, _, _ in record["ledger"])              # the ledger: its own work
    record = worker(adapter, "r03", 1)
    assert record["org"]["groups"] == {"function": "function1", "division": "division2"}
    assert [item["id"] for item in record["org"]["directive"]] == ["d1-division_lead2", "d1-function_lead1"]
    assert record["org"]["direction_shares"] == {"d1-division_lead2": {"share": 0.5, "submitted_this_round": 0},
                                                 "d1-function_lead1": {"share": 0.5, "submitted_this_round": 0}}
    # Two boards: its function's (the plain post) and its division's (`--to division`).
    assert sorted(worker(adapter, "r03", 2)["board"]) == [
        "division note 3011", "division note 4011", "division note 7011", "division note 8011",
        "note 1011", "note 2011", "note 3011", "note 4011"]
    assert sorted(worker(adapter, "r06", 2)["board"]) == [            # function2 and division1: none of division2's
        "division note 1011", "division note 2011", "division note 5011", "division note 6011",
        "note 5011", "note 6011", "note 7011", "note 8011"]
    posts = json.loads((directory / "board.json").read_text())
    assert {post["channel"] for post in posts} == {"function1", "function2", "division1", "division2"}
    # A lead is shown its own group: the library and the board of the group, nothing of the other.
    lead = adapter.records[("division_lead1", "direct", 2, 1)]["brief"]
    division1 = {"r01", "r02", "r05", "r06"}
    assert {row["id"] for row in lead["library"]["factors"]} == {key for key in approved if by[key] & division1}
    assert lead["library"]["accepted"] == len(lead["library"]["factors"]) and "ledger" not in lead and "queue" not in lead
    assert sorted(post["text"] for post in lead["board"]) == [f"division note {n}011" for n in (1, 2, 5, 6)]
    # Each function lead directs before a round and votes after it, in every round.
    assert sorted((event["agent"], event["round"]) for event in events(directory, "gate_vote")) == [
        (seat, number) for seat in sorted(functions) for number in (1, 2)]
    assert [(event["agent"], event["phase"], event["round"], event["sessions"]) for event in events(directory, "org_phase")
            if event["agent"] == "function_lead2"] == [("function_lead2", "direct", 1, 1), ("function_lead2", "gate", 1, 1),
                                                       ("function_lead2", "direct", 2, 1), ("function_lead2", "gate", 2, 1)]
    brief = adapter.records[("division_lead1", "direct", 2, 1)]["brief"]
    assert brief["workers"] == ["r01", "r02", "r05", "r06"] and brief["binds"] is True
    assert set(brief["standing"]) == set(brief["workers"])
    assert all([item["from"] for item in held] == ["division_lead"] for held in brief["standing"].values())
    assert {event["agent"]: sorted(event["given"]) for event in events(directory, "directions") if event["round"] == 1} == {
        "function_lead1": ["r01", "r02", "r03", "r04"], "function_lead2": ["r05", "r06", "r07", "r08"],
        "division_lead1": ["r01", "r02", "r05", "r06"], "division_lead2": ["r03", "r04", "r07", "r08"]}
    assert set(result["final_set"]) <= {key for event in events(directory, "gate_result") for key in event["approved"]}
    # A lead speaks to the workers of its own group; naming another is its error under either binding.
    matrix = Rules(T.load("matrix"))
    with pytest.raises(ValueError, match=r"seats maps worker seats \(r01, r02, r05, r06\)"):
        DirectiveBook(matrix.workers).issue("division_lead1", "division_lead", 1, {"seats": {"r03": "x"}}, True,
                                            matrix.directs("division_lead1"))


class OneLead(ScriptedOrg):
    """Workers that put three factors in a row under the first direction they hold, then one
    under the other."""

    def _worker(self, session, tool):
        held = session.brief["org"]["directive"]
        salt = int(session.agent[1:]) * 1000 + session.brief["round"]["number"] * 10
        tries = [self._submit(session, tool, f"a{salt}_{k}", salt * 10 + k, "--directive", held[0]["id"]) for k in range(3)]
        tries.append(self._submit(session, tool, f"b{salt}", salt * 10 + 9, "--directive", held[1]["id"]))
        return {"tries": tries, "shares": session.brief["org"]["direction_shares"]}


def test_a_matrix_worker_may_not_put_one_leads_direction_ahead_of_its_share(engine, tmp_path):
    reports, adapters = {}, {}
    for binding in ("soft", "hard"):
        _, _, adapters[binding] = run_org(engine, tmp_path, "matrix", binding, adapter=OneLead(), label=binding)
        reports[binding] = checker.check(tmp_path / binding)
        assert not reports[binding]["problems"]
    # The second and third in a row run ahead of a half share, whether or not the second was carried out.
    assert reports["soft"]["by_rule"] == reports["hard"]["by_rule"] == {"direct.assignment": 2 * 8 * 2}
    assert reports["soft"]["carried_out"] == reports["hard"]["refused"] == 32
    for agent in ("r01", "r08"):
        hard, soft = worker(adapters["hard"], agent, 2)["tries"], worker(adapters["soft"], agent, 2)["tries"]
        assert ["result" in item for item in hard] == [True, False, False, True]
        assert all("direct.assignment" in item["refused"] and "share of your round (50%" in item["refused"]
                   for item in hard[1:3])
        assert all("result" in item for item in soft)
    targets = [event["target"] for event in events(tmp_path / "soft", "org_action")
               if event["action"] == "submit" and event["agent"] == "r01" and event["round"] == 1]
    assert [(t["line"], t["line_count"], t["count"]) for t in targets] == [
        ("division_lead", 0, 0), ("division_lead", 1, 1), ("division_lead", 2, 2), ("function_lead", 0, 3)]
    targets = [event["target"] for event in events(tmp_path / "hard", "org_action")
               if event["action"] == "submit" and event["agent"] == "r01" and event["round"] == 1]
    assert [(t["line"], t["line_count"], t["count"]) for t in targets] == [
        ("division_lead", 0, 0), ("division_lead", 1, 1), ("division_lead", 1, 1), ("function_lead", 0, 1)]

    def miscount(event):           # one submission logged with a count the log does not bear out
        if event["type"] == "org_action" and event["action"] == "submit" and event["target"].get("count") == 3:
            return {**event, "target": {**event["target"], "count": 1, "line_count": 0}}
        return event
    problems = relogged(tmp_path / "soft", tmp_path / "miscounted", miscount)["problems"]
    assert len(problems) == 8 * 2 and all("share counts" in item["problem"] for item in problems)


def test_a_functional_team_passes_work_from_stage_to_stage_inside_a_round(engine, tmp_path):
    scheduler, result, adapter = run_org(engine, tmp_path, "functional", "hard", label="fun")
    directory = tmp_path / "fun"
    steps = [event for event in events(directory, "org_step") if event["round"] == 1]
    assert [event["stage"] for event in steps] == ["idea", "code", "test", "validation"]
    ideas, coded, tested, judged = (event["inbox"] for event in steps)
    assert ideas == {"r01": [], "r02": []}
    # Ideas are dealt seat by seat: each code seat works on ideas of both idea seats.
    assert coded == {"r03": ["i1-r01-1", "i1-r01-3", "i1-r02-1", "i1-r02-3"],
                     "r04": ["i1-r01-2", "i1-r01-4", "i1-r02-2", "i1-r02-4"]}
    records = events(directory, "ledger_records")[0]["records"]
    assert len(records) == 8 and {record["agent"] for record in records} == {"r03", "r04"}
    assert all(record["hypothesis"].startswith("idea ") for record in records)       # the idea's, as handed over
    scores = {record["id"]: record["pnl_bps"] for record in records}
    dealt = sorted(scores, key=lambda key: (-scores[key], key))                       # best first, in turn
    assert tested == {"r05": dealt[0::2], "r06": dealt[1::2]}
    # Scripted: a test seat fails the last factor it was handed; a validation seat rejects its first.
    passed = sorted(tested["r05"][:-1] + tested["r06"][:-1], key=lambda key: (-scores[key], key))
    assert judged == {"r07": passed[0::2], "r08": passed[1::2]}
    gate = events(directory, "gate_result")[0]
    assert gate["approved"] == sorted(judged["r07"][1:] + judged["r08"][1:]) and len(gate["approved"]) == 4
    assert gate["rejected"] == sorted([judged["r07"][0], judged["r08"][0]]) and not gate["never_reviewed"]
    assert [event["stage"] for event in events(directory, "org_step_closed") if event["round"] == 1] == [
        "idea", "code", "test", "validation"]
    assert sorted(events(directory, "org_step_closed")[1]["scored"]) == sorted(scores)
    # What each stage's seat is shown of the work handed to it.
    row = worker(adapter, "r05", 1)["org"]["inbox"][0]
    assert row["id"] == tested["r05"][0] and "def factor" in row["source"] and row["by"] == "teammate"
    assert row["pnl_bps"] == scores[row["id"]] and row["idea"]["title"].startswith("idea ") and row["stages"] == []
    assert set(worker(adapter, "r05", 1)["library"]) == set(tested["r05"])       # what it was handed, nothing else
    assert worker(adapter, "r05", 1)["evaluate"]["result"]["status"] == "done"       # its own test of a handed factor
    row = worker(adapter, "r07", 1)["org"]["inbox"][0]
    assert [(note["stage"], note["result"]) for note in row["stages"]] == [("test", "pass")]
    assert worker(adapter, "r07", 1)["vote"]["result"]["voted_on"] == 3 and worker(adapter, "r07", 1)["org"]["my_votes"] == {}
    assert worker(adapter, "r03", 1)["org"]["inbox"][0] == {
        "title": "idea 1011-0", "hypothesis": "idea 1011-0 should rank stocks", "family": "other",
        "note": "note 1011-0", "item": "i1-r01-1"}
    assert worker(adapter, "r05", 1)["org"]["directive"] == {"id": "d1-lead1", "round": 1, "from": "lead",
                                                             "text": "direction for round 1"}
    assert worker(adapter, "r05", 1)["org"]["stage"] == {"name": "test", "number": 3,
                                                         "stages": ["idea", "code", "test", "validation"]}
    # From the next round: a code seat's own records with their idea and the gate's result; an
    # idea seat is told what became of its ideas; a validation seat reads what it is handed.
    mine = {row[0]: row for row in worker(adapter, "r03", 2)["ledger"]}
    assert set(mine) == {record["id"] for record in records if record["agent"] == "r03"}
    assert all(row[1] == "you" and row[2] in coded["r03"] for row in mine.values())
    assert {key: row[3] for key, row in mine.items()} == {
        key: ("approved" if key in gate["approved"] else "rejected" if key in gate["rejected"] else None) for key in mine}
    told = worker(adapter, "r01", 2)["org"]["my_ideas"]
    assert [item["item"] for item in told] == ["i1-r01-1", "i1-r01-2", "i1-r01-3", "i1-r01-4"]
    assert all(item["taken_up"] and len(item["factors"]) == 1 and "source" not in json.dumps(item) for item in told)
    states = {item["factors"][0]["factor_id"]: item["factors"][0]["gate"] for item in told}
    assert states == {key: ("joined" if key in gate["approved"] else "rejected" if key in gate["rejected"] else None)
                      for key in states}             # None: it never reached the last stage
    second = next(event for event in events(directory, "org_step") if event["round"] == 2 and event["stage"] == "validation")
    assert set(worker(adapter, "r07", 2)["library"]) == set(second["inbox"]["r07"])
    assert not set(worker(adapter, "r07", 2)["library"]) & set(scores)
    brief = adapter.records[("lead1", "direct", 2, 1)]["brief"]
    assert brief["stages"] == {"idea": ["r01", "r02"], "code": ["r03", "r04"], "test": ["r05", "r06"],
                               "validation": ["r07", "r08"]}
    assert brief["pipeline"] == {"1": {"ideas": 8, "ideas_taken_up": 8, "factors_scored": 8, "test_pass": 6,
                                       "test_fail": 2, "joined": 4, "sent_back": 0}}
    assert brief["library"]["accepted"] == 4 and brief["workers"] == [f"r{i:02}" for i in range(1, 9)]
    passed_gate = {key for event in events(directory, "gate_result") for key in event["approved"]}
    assert set(result["final_set"]) <= passed_gate and len(passed_gate) == 8
    assert result["collaboration"]["org"]["pipeline"] == {
        "stages": ["idea", "code", "test", "validation"], "ideas": 16, "ideas_taken_up": 16, "factors_scored": 16,
        "sent_back": 0, "results": {"test": {"pass": 12, "fail": 4}}}
    assert result["charged_tokens"] == scheduler.team_tokens == 8 * 2 * ROUND_TOKENS
    assert not checker.check(directory)["problems"]
    rows = [json.loads(line) for line in (directory / trajectory.FILE).read_text().splitlines()]
    handed = [row for row in rows if row["kind"] == "decision" and row["event"] == "handover"]
    assert [(row["decider"], row["decision"]) for row in handed if row["round"] == 1] == [
        ("r01", "assign"), ("r02", "assign"), ("r05", "accept_reject"), ("r06", "accept_reject")]
    assert all(row["inputs"]["session"] for row in handed)
    assert len([row for row in rows if row["kind"] == "decision" and row["event"] == "org_step"]) == 8

    def no_steps(event):           # the log without what the steps handed out
        return None if event["type"] == "org_step" else event
    problems = {item["problem"] for item in relogged(directory, tmp_path / "no-steps", no_steps)["problems"]}
    assert any("stage judgement" in text for text in problems) and any("handed a factor" in text for text in problems)


def test_work_outside_a_stage_or_sent_back_takes_effect_under_soft_binding_only(engine, tmp_path):
    _, soft, adapter = run_org(engine, tmp_path, "functional", "soft", probe=True, label="soft")
    _, hard, _ = run_org(engine, tmp_path, "functional", "hard", probe=True, label="hard")
    directory, stage = tmp_path / "soft", Rules(T.load("functional")).stage
    # A factor an idea seat wrote goes on to the test stage like any other.
    outside = {event["factor_id"] for event in events(directory, "org_action")
               if event["action"] == "submit" and event["round"] == 1 and stage(event["agent"]) == "idea"
               and event["target"]["gate"] == "queued"}
    step = {(event["round"], event["stage"]): event for event in events(directory, "org_step")}
    assert len(outside) == 2 and outside <= {key for keys in step[(1, "test")]["inbox"].values() for key in keys}
    assert not [event for event in events(tmp_path / "hard", "submit") if stage(event["agent"]) != "code"]
    # Work sent back reaches the seat that passed it on, at that seat's next step.
    back = [event for event in events(directory, "handover") if event["kind"] == "back" and event["round"] == 1]
    assert sorted(event["agent"] for event in back) == ["r03", "r04", "r05", "r06", "r07", "r08"]
    for event in back:
        for key, seat in event["back"].items():
            assert key in step[(2, stage(seat))]["returned"][seat]
    rows = [row for row in worker(adapter, "r02", 2)["org"]["inbox"] if row.get("sent_back_by") == "code"]
    assert sorted(row["item"] for row in rows) == ["i1-r02-3", "i1-r02-4"]
    assert all(row["note"] == "scripted reason to send it back" and row["title"].startswith("idea ") for row in rows)
    assert all(event["kind"] != "back" for event in events(tmp_path / "hard", "handover"))
    assert all(not seats for event in events(tmp_path / "hard", "org_step") for seats in event["returned"].values())
    assert len(events(directory, "gate_queue")[0]["sent_past_the_gate"]) == 8
    assert soft["collaboration"]["org"]["pipeline"]["sent_back"] == 12
    assert hard["collaboration"]["org"]["pipeline"]["sent_back"] == 0

    def drop(rule):
        return lambda event: None if event["type"] == "org_action" and event["rule"] == rule else event
    problems = relogged(directory, tmp_path / "no-back", drop("handover.back"))["problems"]
    assert len(problems) == 12 and all("sent back with no breach" in item["problem"] for item in problems)
    problems = relogged(directory, tmp_path / "no-stage", drop("direct.assignment"))["problems"]
    assert len(problems) == 12 and all("outside the stage that writes factors" in item["problem"] for item in problems)


class OneThread(ScriptedOrg):
    """Only the first idea seat works."""

    def _worker(self, session, tool):
        return {"idle": True} if session.agent == "r02" else super()._worker(session, tool)


def test_a_stage_seat_that_is_handed_nothing_sits_out_its_step(engine, tmp_path):
    scheduler, result, adapter = run_org(engine, tmp_path, "functional", "hard", adapter=OneThread(ideas=1),
                                         label="thread")
    # One idea a round: one seat of each later stage has work, the other is never handed anything.
    assert {key[0] for key in adapter.records if key[1] == "research"} == {"r01", "r02", "r03", "r05", "r07"}
    assert [event["inbox"] for event in events(tmp_path / "thread", "org_step") if event["round"] == 2][1] == {
        "r03": ["i2-r01-1"], "r04": []}
    team = result["agents"]
    assert {agent: team[agent]["status"] for agent in ("r04", "r06", "r08")} == dict.fromkeys(("r04", "r06", "r08"), "idle")
    assert all(team[agent]["tokens"]["sessions"] == 0 for agent in ("r04", "r06", "r08"))
    assert team["r07"]["tokens"]["sessions"] == 2 and team["r07"]["status"] == "token_budget"
    assert team["r04"]["unspent_charged_tokens"] == scheduler.seat_budgets["r04"]      # a seat that sat out spent nothing
    assert len(result["final_set"]) == 2 and result["charged_tokens"] < scheduler.team_tokens
    assert not checker.check(tmp_path / "thread")["problems"]


class StopsEarly(ScriptedOrg):
    """Seats that end each session by themselves with most of the round's tokens unused."""

    def run(self, session, request):
        result = super().run(session, request)
        return SessionResult(result.transcript, 0.0, {"total_tokens": 300_000, "charged_tokens": 300_000}, "ok", True)


def test_a_stage_seat_that_has_dealt_with_what_it_was_handed_is_not_started_again(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "functional", "hard", adapter=StopsEarly(), label="early")
    sessions = {agent: sorted(key[3] for key in adapter.records if key[:3] == (agent, "research", 1))
                for agent in ("r01", "r03", "r05", "r07")}
    # An idea seat goes on until the round allows no more ideas (12) or tokens; the others end with their work.
    assert sessions == {"r01": [1, 2, 3], "r03": [1], "r05": [1], "r07": [1]}
    assert worker(adapter, "r01", 1, 3)["org"]["ideas_handed_over_this_round"] == 8
    assert len(worker(adapter, "r03", 1)["org"]["inbox"]) == 12
    team = result["agents"]
    assert team["r03"]["round_charged_tokens"] == [300_000, 300_000] and team["r03"]["status"] == "ok"
    assert team["r03"]["unspent_charged_tokens"] == 2 * ROUND_TOKENS * 8 * 24 // 200 - 600_000
    # What a seat left unused in round 1 is in its round 2: half of what it has left.
    budgets = events(tmp_path / "early", "round_budgets")
    assert budgets[1]["targets"]["r03"] == team["r03"]["unspent_charged_tokens"] + 300_000
    assert not checker.check(tmp_path / "early")["problems"]
    # A seat of a team without stages has no finish line: it is started again while its round has tokens.
    _, _, flat = run_org(engine, tmp_path, "flat", "hard", adapter=StopsEarly(), label="flat-early")
    assert sorted(key[3] for key in flat.records if key[:3] == ("r01", "research", 1)) == [1, 2, 3]


def test_a_team_with_stages_runs_through_the_tool_scripts_and_the_http_broker(engine, tmp_path):
    _, result, adapter = run_org(engine, tmp_path, "functional", "hard", http=True, label="http",
                                 adapter=ScriptedOrg(probe=True, subprocess_tools=True))
    report = checker.check(tmp_path / "http")
    assert report["by_rule"]["handover.back"] == 12 and report["refused"] == 108 and not report["problems"]
    assert worker(adapter, "r01", 1)["handover"]["result"]["items"] == [f"i1-r01-{n}" for n in (1, 2, 3, 4)]
    assert all("result" in item for item in worker(adapter, "r03", 1)["written"])
    assert set(worker(adapter, "r05", 1)["handover"]["result"]["results"].values()) == {"pass"}
    back = worker(adapter, "r05", 1)["probe"]["back"]["refused"]
    assert "qr-handover exited" in back and "handover.back" in back and "passes work forward only" in back
    assert "code stage's work" in worker(adapter, "r07", 1)["probe"]["no_item"]["refused"]
    assert result["final_set"]


@pytest.mark.parametrize("name", ("pods", "functional", "matrix"))
def test_org_results_do_not_depend_on_order_or_concurrency(engine, tmp_path, name):
    runs = {}
    for jobs in (1, 2):
        _, result, adapter = run_org(engine, tmp_path, name, "soft", rounds=3 if name == "pods" else 2, jobs=jobs,
                                     label=f"j{jobs}",
                                     adapter=ScriptedOrg(probe=True, moves={"pod1": -600_000, "pod2": 600_000}))
        records = json.loads(json.dumps({" ".join(map(str, key)): value for key, value in adapter.records.items()},
                                        sort_keys=True))

        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items() if k != "job"}
            return [clean(v) for v in value] if isinstance(value, list) else value
        runs[jobs] = (clean(records), result["final_set"], result["cv"], result["charged_tokens"])
    assert runs[1] == runs[2]


def test_the_checker_reports_a_log_that_disagrees_with_itself(engine, tmp_path):
    run_org(engine, tmp_path, "pods", "soft", probe=True, label="run")
    assert not checker.check(tmp_path / "run")["problems"]

    def rewritten(label, change):
        directory = tmp_path / label
        shutil.copytree(tmp_path / "run", directory)
        lines = [change(event) for event in read_events(directory / "events.jsonl")]
        kept = [event for event in lines if event is not None]
        for number, event in enumerate(kept, start=1):
            event["seq"] = number
        (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in kept))
        return checker.check(directory)

    def hide_rule(event):          # a breach relabelled as within the template
        if event["type"] == "org_action" and event["rule"] == "read.library":
            return {**event, "rule": None, "outcome": "within"}
        return event
    problems = rewritten("relabelled", hide_rule)["problems"]
    assert len(problems) == 2 * WORKERS and all("rule function" in item["problem"] for item in problems)

    def drop_post_breach(event):   # the breach left out, its post still on the board
        return None if event["type"] == "org_action" and event["rule"] == "post.board" else event
    problems = rewritten("dropped", drop_post_breach)["problems"]
    assert len(problems) == 2 * WORKERS and all("no breach on record" in item["problem"] for item in problems)

    run_org(engine, tmp_path, "pods", "hard", label="hard")
    assert not checker.check(tmp_path / "hard")["problems"]
    foreign = next(e["factor_id"] for e in events(tmp_path / "hard", "submit") if e["agent"] == "r03")

    def leak(event):               # a hard run whose log shows a pod handed another pod's factor
        if event["type"] == "read" and event.get("view") == "library" and event["agent"] == "r01" and event["round"] == 2:
            return {**event, "factor_ids": [*event["factor_ids"], foreign]}
        return event
    shutil.move(tmp_path / "run", tmp_path / "soft-run")
    shutil.move(tmp_path / "hard", tmp_path / "run")
    problems = rewritten("leaked", leak)["problems"]
    assert len(problems) == 1 and problems[0]["factor_ids"] == [foreign] and problems[0]["agent"] == "r01"
    shutil.move(tmp_path / "run", tmp_path / "hard")
    shutil.move(tmp_path / "soft-run", tmp_path / "run")
    directory = tmp_path / "claimed"       # the same run passed off as hard binding
    shutil.copytree(tmp_path / "run", directory)
    trial = json.loads((directory / "trial.json").read_text())
    trial["org"]["binding"] = "hard"
    (directory / "trial.json").write_text(json.dumps(trial))
    problems = checker.check(directory)["problems"]
    assert any("took effect under hard binding" in item["problem"] for item in problems)
    assert checker.main([str(tmp_path / "run")]) == 0 and checker.main([str(directory)]) == 1


def test_a_dry_run_plays_a_template_without_a_model(tmp_path, capsys):
    assert dryrun.main(["pods", "soft", "--probe", "--workers", "4", "--rounds", "2", "--out", str(tmp_path / "dry")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["template"] == "pods" and report["binding"] == "soft" and report["seats"] == 5
    assert report["checker"]["carried_out"] == 4 * WORKERS * 2 and not report["checker"]["problems"]
    assert (tmp_path / "dry" / "trial" / "summary.json").exists()
    (tmp_path / "unstaged.toml").write_text(unstaged())
    for argv in (["matrix", "hard", "--workers", "4"],            # a lead for every group: its own size only
                 [str(tmp_path / "unstaged.toml"), "hard"]):       # needs machinery the harness does not have
        with pytest.raises(SystemExit):
            dryrun.main([*argv, "--out", str(tmp_path / "no")])
    assert not (tmp_path / "no").exists()
