"""The launcher of organization-template runs (`orchestrator.org.sweep`): its checks before a
cell starts, a rehearsal end to end on scripted seats, the failure, cap and resume paths, and the
data rule every seat is given."""
import csv
import json
from pathlib import Path
import subprocess

import pytest

from orchestrator.adapter import ClaudeAdapter, FakeAdapter, SessionResult
from orchestrator.org import prompts, sweep, template as T
from orchestrator.org.rules import Rules
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.token_sweep import PROTOCOL_SEEDS
from orchestrator.tools import install_tools
from qrbase import egress, sandbox
from qrbase.data import DEV_LAST
from qrbase.sandbox import session_prefix

SEED = PROTOCOL_SEEDS[0]


class PaidSeats(ScriptedOrg):
    """Scripted seats standing where the model adapter stands in a paid sweep. Each session
    writes a usage log, as a metered session does; the first `fail_first` end without a response."""
    calls = fail_first = 0
    seen_protected = set()

    def __init__(self, **kwargs):
        super().__init__()

    def check_ready(self, models):
        return {"fake": True, "models": list(models)}

    def probe(self, model):
        return True

    read_probe = ClaudeAdapter.read_probe

    def run(self, session, request):
        type(self).calls += 1
        type(self).seen_protected.update(str(path) for path in session.protected_paths)
        session.transcript.with_name("token-usage.jsonl").write_text(
            json.dumps({"total_tokens": 9000, "charged_tokens": 900}) + "\n")
        if type(self).calls <= self.fail_first:
            return SessionResult(session.transcript, status="no_model_response")
        return super().run(session, request)


class BuiltOnTheFixture(OrgScheduler):
    """A paid adapter asks for the development store, which the test fixture is not: build the
    scheduler without it and put the adapter in afterwards, as a rehearsal does."""
    def __init__(self, config, evaluator, adapter, directory, **kwargs):
        super().__init__(config, evaluator, FakeAdapter(), directory, **kwargs)
        self.adapter = adapter


EGRESS_CHECKS = []


@pytest.fixture
def launch(engine, monkeypatch, tmp_path):
    PaidSeats.calls, PaidSeats.fail_first, PaidSeats.seen_protected = 0, 0, set()
    monkeypatch.setattr(sweep, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(sweep, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(sweep, "MeteredClaudeAdapter", PaidSeats)
    monkeypatch.setattr(sweep, "OrgScheduler", BuiltOnTheFixture)
    monkeypatch.setattr(sweep, "home_roots", lambda: ())        # the test does not search the developer's home
    # The network probe needs the model API; tests/test_egress.py runs it against a local stand-in.
    EGRESS_CHECKS.clear()
    monkeypatch.setattr(sweep, "check_egress", lambda *args: EGRESS_CHECKS.append(args) or {"stubbed": True})

    def run(name, *extra, templates=("flat",), budget="2000000"):
        code = sweep.main(["--data", "fixture", "--output", str(tmp_path / "runs"), "--name", name, "--model", "fake",
                           "--templates", *templates, "--seeds", str(SEED), "--token-budget", budget, "--rounds", "2",
                           "--cached-weight", "0.1", "--breaker-wait", "0.01", "--min-free-gib", "0", *extra])
        root = tmp_path / "runs" / "token-experiments" / name
        return code, root
    return run


def rows(root):
    with (root / "registry.csv").open() as stream:
        return list(csv.DictReader(stream))


# ---- what the launcher works out before it starts ------------------------------------------------

def test_a_template_whose_bindings_are_the_same_run_has_one_arm():
    loaded = {name: T.load(name) for name in T.NAMES}
    arms = sweep.arms(loaded, ("hard", "soft"))
    assert [arm for arm in arms if arm[0] in ("flat", "lab")] == [("flat", "hard"), ("lab", "hard")]
    assert len(arms) == 2 + 2 * 7 and ("pods", "soft") in arms and ("pods", "hard") in arms
    assert sweep.arms(loaded, ("soft",))[0] == ("flat", "soft")
    assert len(sweep.arms(loaded, ("hard", "soft"), every_binding=True)) == 18


def test_cells_are_shuffled_by_the_experiment_name_and_keep_every_cell():
    arms = sweep.arms({name: T.load(name) for name in ("flat", "pods", "red_team")}, ("hard", "soft"))
    listed = sweep.plan_cells("e1", PROTOCOL_SEEDS[:2], arms, order="as_listed")
    shuffled = sweep.plan_cells("e1", PROTOCOL_SEEDS[:2], arms)
    assert listed[0] == (PROTOCOL_SEEDS[0], "flat", "hard") and len(listed) == 2 * 5
    assert shuffled != listed and sorted(shuffled) == sorted(listed)
    assert shuffled == sweep.plan_cells("e1", PROTOCOL_SEEDS[:2], arms)
    assert shuffled != sweep.plan_cells("e1-again", PROTOCOL_SEEDS[:2], arms)


def test_the_two_bindings_of_a_template_are_two_designs_with_one_prompt():
    pods, red = T.load("pods"), T.load("red_team")
    assert sweep.prompt_sha256(Rules(pods)) != sweep.prompt_sha256(Rules(red))
    soft, hard = (json.loads(sweep.design_constants(pods, binding)) for binding in ("soft", "hard"))
    assert soft["org"]["binding"] == "soft" and hard["org"]["binding"] == "hard"
    assert {key: value for key, value in soft["org"].items() if key != "binding"} == {
        key: value for key, value in hard["org"].items() if key != "binding"}
    assert soft["org"]["template_sha256"] == pods.sha256 and soft["library_cap"] == hard["library_cap"]


def test_every_seat_of_every_template_is_given_the_data_rule():
    rule = (Path(prompts.__file__).parents[1] / "prompts" / prompts.DATA_RULE).read_text()
    assert DEV_LAST in rule and "internet" in rule and "this machine" in rule
    for name in T.NAMES:
        rules = Rules(T.load(name))
        for agent in rules.seats:
            text = prompts.prompt(rules, agent)
            assert text.count(rule) == 1, (name, agent)
            assert text.index(rule) < text.index("## Your organization"), (name, agent)


# ---- data of later days ----------------------------------------------------------------------------

def later_data_host(root):
    """A machine's folders after a scoring pass: a sealed store, a store that runs past the
    development period, a folder of scores, a receipt that names a scores file, and beside them
    a development store and a fixture that are fine."""
    (root / "sealed").mkdir(parents=True)
    (root / "sealed" / "meta.json").write_text(json.dumps({"store": "oos", "n_days": 64}))
    (root / "long" / "dev").mkdir(parents=True)
    (root / "long" / "dev" / "meta.json").write_text(json.dumps({"store": "dev"}))
    (root / "long" / "dev" / "days.csv").write_text("day,early_close\n2026-07-31,False\n2026-08-03,False\n")
    (root / "checkout" / "oos-results").mkdir(parents=True)
    (root / "checkout" / "oos-results" / "verdicts.json").write_text("{}")
    (root / "pass" / "out").mkdir(parents=True)
    (root / "pass" / "out" / "scores.json").write_text("{}")
    (root / "pass" / ".sealed-abc.json").write_text(json.dumps({"sha256": "abc", "output": "out/scores.json",
                                                               "published": True}))
    (root / "fine" / "dev").mkdir(parents=True)
    (root / "fine" / "dev" / "meta.json").write_text(json.dumps({"store": "dev"}))
    (root / "fine" / "dev" / "days.csv").write_text(f"early_close,day\nFalse,2025-01-02\nFalse,{DEV_LAST}\n")
    (root / "fine" / "fixture").mkdir()
    (root / "fine" / "fixture" / "store.json").write_text(json.dumps({"split": "fixture", "dates": ["2030-01-02"]}))
    (root / "fine" / "fixture" / "bars.npy").write_text("")
    (root / "fine" / "other-project").mkdir()                    # a meta.json that is no store's
    (root / "fine" / "other-project" / "meta.json").write_text("not json")
    (root / "forward").mkdir()                                   # days of the forward window, with no description
    (root / "forward" / "days.csv").write_text("day\n2026-11-02\n2026-11-03\n")
    (root / "sealed" / "bars.npy").write_text("")
    return {str((root / "sealed").resolve()): "a store marked 'oos'",
            str((root / "forward").resolve()): "a store with days up to 2026-11-03",
            str((root / "long" / "dev").resolve()): "a store with days up to 2026-08-03",
            str((root / "checkout" / "oos-results").resolve()): "a folder of sealed-window scores",
            str((root / "pass" / "out" / "scores.json").resolve()): "scores of a pass over the sealed window"}


def test_the_search_finds_later_data_and_tells_what_a_session_could_read(tmp_path):
    expected = later_data_host(tmp_path / "host")
    scan = sweep.scan_later_data([tmp_path / "host"])
    assert set(scan["found"]) == set(expected)
    assert all(scan["found"][path].startswith(what) for path, what in expected.items())
    sealed = tmp_path / "host" / "sealed"
    left = sweep.exposed(scan["found"], [sealed, tmp_path / "host" / "pass"])
    assert set(left) == {path for path in expected if "sealed" not in Path(path).parts and "pass" not in Path(path).parts}
    assert len(left) == 3
    assert sweep.exposed(scan["found"], [tmp_path / "host"]) == {}
    # Too deep to be reached from a root is not looked at; the same folder as a root of its own is.
    deep = tmp_path / "far" / "1" / "2" / "3" / "4" / "5" / "6"
    deep.mkdir(parents=True)
    (deep / "meta.json").write_text(json.dumps({"store": "oos"}))
    (deep / "bars.npy").write_text("")
    assert sweep.scan_later_data([tmp_path / "far"])["found"] == {}
    assert set(sweep.scan_later_data([tmp_path / "far", deep])["found"]) == {str(deep.resolve())}


def test_later_data_a_session_could_read_stops_the_sweep_before_anything_starts(launch, tmp_path, capsys):
    expected = later_data_host(tmp_path / "host")
    code, root = launch("refused", "--scan", str(tmp_path / "host"))
    assert code == 2 and not root.exists() and PaidSeats.calls == 0
    message = capsys.readouterr().err
    assert "nothing was started" in message and all(path in message for path in expected)
    # Named under --protect, the same data is behind the session sandbox, which the probe proves.
    code, root = launch("protected", "--scan", str(tmp_path / "host"), "--protect", str(tmp_path / "host"),
                        "--allow-readable-protect", "--check-only")
    assert code == 0 and not root.exists() and PaidSeats.calls == 0
    plan = json.loads(capsys.readouterr().out)
    # This checkout may hold sealed-window scores of its own (`oos-results`, hidden from every session).
    own = str(sweep.PROJECT / sweep.SEALED_SCORES)
    assert set(plan["later_data_scan"]["found"]) - {own} == set(expected)
    assert plan["later_data_scan"]["readable_by_sessions"] == {}
    assert plan["runtime"]["read_guard"]["sandbox_layer"]["readable"] == []
    assert str((tmp_path / "host").resolve()) in plan["hidden_from_sessions"]


# ---- a plan that cannot run ------------------------------------------------------------------------

def test_a_plan_that_cannot_run_is_refused_before_anything_starts(launch, capsys):
    # 850,000 a worker is a round the flat team's researcher can spend; the red team's researchers
    # hold 0.9 of the team's budget and cannot.
    code, root = launch("small", templates=("flat", "red_team"), budget="850000")
    assert code == 2 and not root.exists() and PaidSeats.calls == 0
    message = capsys.readouterr().err
    assert "'red_team', seat r01" in message and "per round" in message
    # A matrix lead has two phases a round out of 2% of the team's budget.
    code, root = launch("tiny", "--check-only", templates=("matrix",), budget="1000000")
    assert code == 2 and "too small for seat function_lead1" in capsys.readouterr().err and not root.exists()
    code, root = launch("one-round", "--rounds", "1")
    assert code == 2 and not root.exists()
    code, root = launch("twice", templates=("flat", "flat"))
    assert code == 2 and "listed twice" in capsys.readouterr().err
    code, root = launch("seed", "--seeds", "7")
    assert code == 2 and "protocol seeds" in capsys.readouterr().err


# ---- the sweep itself ------------------------------------------------------------------------------

def test_a_rehearsal_runs_every_cell_through_the_tool_scripts_and_writes_the_reports(launch):
    code, root = launch("rehearsal", "--rehearse", "probe", "--order", "as_listed", templates=("flat", "pods"))
    assert code == 0 and PaidSeats.calls == 0                     # scripted seats; the model adapter ran no session
    progress, plan = (json.loads((root / name).read_text()) for name in ("progress.json", "plan.json"))
    cells = [f"flat-hard-s{SEED}", f"pods-hard-s{SEED}", f"pods-soft-s{SEED}"]
    assert progress["complete"] and progress["completed"] == cells and not progress["failed"] and not progress["notes"]
    assert plan["order"] == cells and plan["one_arm_templates"] == ["flat"] and plan["rehearsal"] == "probe"
    assert plan["protocol"] == sweep.PROTOCOL and plan["transport"] == "scripted"
    assert len(set(plan["variation_ids"].values())) == 3
    assert plan["templates"]["pods"]["seat_token_budgets"]["cio"] > 0
    assert sum(plan["templates"]["pods"]["seat_token_budgets"].values()) == plan["templates"]["pods"]["team_token_budget"]
    assert plan["runtime"]["read_guard"]["sandbox_layer"]["readable"] == []
    for name in ("docs", "tests", "orchestrator/org"):
        assert str(sweep.PROJECT / name) in plan["hidden_from_sessions"]
    control = Path(plan["runtime"]["read_guard"]["control_read"])       # a file a session must read, itself not hidden
    assert control.is_file() and not any(control.is_relative_to(path) for path in plan["hidden_from_sessions"])
    table = {row["trial"]: row for row in rows(root)}
    assert list(table) == cells and all(row["status"] == "ok" and row["checker_problems"] == "0" for row in table.values())
    flat, hard, soft = (table[cell] for cell in cells)
    assert flat["outside_actions"] == "0" and (flat["template"], flat["binding"]) == ("flat", "hard")
    assert int(hard["outside_actions"]) == int(soft["outside_actions"]) > 0
    assert hard["refused"] == hard["outside_actions"] and hard["carried_out"] == "0"
    assert soft["carried_out"] == soft["outside_actions"] and soft["refused"] == "0"
    assert hard["variation_id"] != soft["variation_id"] and hard["prompt_sha256"] == soft["prompt_sha256"]
    assert {row["network_hits"] for row in table.values()} == {"0"}
    for cell in cells:
        trial = root / "trials" / cell
        check = json.loads((trial / "org-check.json").read_text())
        assert check["template"] == cell.split("-")[0] and not check["problems"]
        assert set(json.loads((trial / "leak-screen.json").read_text())) == {"network", "later_data_paths", "factors"}
        settings = json.loads((root / "settings" / f"{cell}.json").read_text())
        assert settings["settings_id"] == table[cell]["settings_id"] and settings["binding"] == cell.split("-")[1]
        prompt = next(trial.glob("sessions/*-r01-research-1/prompt.txt")).read_text()
        assert "## The data you may use" in prompt
    manifest = json.loads((root / "oos-manifest.json").read_text())
    assert sorted(manifest["runs"]) == cells and progress["manifest_sha256"]


def test_the_screen_lists_network_use_and_late_dates_for_a_person_to_read(tmp_path):
    trial = tmp_path / "trial"
    (trial / "sessions" / "01-r01-research-1").mkdir(parents=True)
    (trial / "factors").mkdir()
    (trial / "sessions" / "01-r01-research-1" / "transcript.jsonl").write_text(json.dumps({
        "type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "curl https://example.com/prices.csv -o p.csv"}}]}}) + "\n")
    (trial / "events.jsonl").write_text(json.dumps({
        "type": "transcript_audit", "agent": "r01", "round": 1, "phase": "research", "scratch_analyses": 0,
        "flagged": [{"path": "/Users/someone/code/oos64/meta.json"}, {"path": "/usr/bin/python3"}]}) + "\n")
    (trial / "factors" / "aaa.py").write_text("def factor(day):\n    return {} if day.date > '2026-09-01' else {}\n")
    (trial / "factors" / "bbb.py").write_text("def factor(day):\n    return {t: 1.0 for t in day.universe()}\n")
    screen = sweep.leak_screen(trial, final_set=["aaa"])
    assert {hit["pattern"] for hit in screen["network"]} == {"download command", "url"}
    assert [flag["path"] for flag in screen["later_data_paths"]] == ["/Users/someone/code/oos64/meta.json"]
    assert [(row["factor_id"], row["final_set"]) for row in screen["factors"]] == [("aaa", True)]


def test_a_paid_sweep_reruns_a_cell_after_an_infrastructure_failure_and_can_be_resumed(launch, tmp_path, capsys):
    PaidSeats.fail_first = 1
    code, root = launch("first")
    assert code == 0
    cell = f"flat-hard-s{SEED}"
    progress = json.loads((root / "progress.json").read_text())
    assert [attempt["status"] for attempt in progress["attempts"][cell]] == ["failed_infrastructure", "ok"]
    assert progress["completed"] == [f"{cell}-attempt2"] and progress["complete"]
    assert [row["status"] for row in rows(root)] == ["failed_infrastructure", "ok"]
    plan = json.loads((root / "plan.json").read_text())
    assert plan["runtime"]["fake"] and plan["model"] == "fake" and plan["transport"] == "claude"
    # Every session was denied the run output, the checkout's documents and its history.
    for hidden in (tmp_path / "runs", sweep.PROJECT / "docs", sweep.PROJECT / ".git", sweep.PROJECT / "tests",
                   sweep.PROJECT / "orchestrator" / "org"):
        assert str(hidden.resolve()) in {str(Path(path).resolve()) for path in PaidSeats.seen_protected}
    ledger = json.loads((root / "ledger.json").read_text())
    assert ledger["this_experiment"]["charged_tokens"] == 900 * ledger["this_experiment"]["sessions"] > 0
    # The spend counts in a later experiment, and the finished cell is not run again.
    settings = json.loads((root / "settings" / f"{cell}.json").read_text())
    done, spend = sweep.prior_state([root], {cell: settings["settings_id"]}, plan["infrastructure_id"])
    assert done == {cell} and spend["charged_tokens"] == ledger["this_experiment"]["charged_tokens"]
    assert sweep.prior_state([root], {cell: "other settings"}, plan["infrastructure_id"])[0] == set()
    assert sweep.prior_state([root], {cell: settings["settings_id"]}, "another machine")[0] == set()
    capsys.readouterr()
    code, again = launch("second", "--prior", str(root))
    assert code == 2 and "Every cell is skipped" in capsys.readouterr().err and not again.exists()
    code, capped = launch("capped", "--prior", str(root), "--spend-cap", "1000", templates=("flat", "pods"))
    assert code == 2 and json.loads((capped / "progress.json").read_text())["stopped"].startswith("spend cap")
    assert not (capped / "trials").exists()


@pytest.mark.skipif(session_prefix(()) is None, reason="needs the session sandbox of this host (sandbox-exec)")
def test_a_sessions_tools_work_with_the_documents_tests_and_organization_code_hidden(tmp_path):
    """The launcher hides the checkout's documents, tests and organization code from sessions.
    A session's tools import `orchestrator.tools` and `qrbase` only, so nothing a seat needs goes
    with them; a tool that came to need a hidden file would fail here before a paid cell."""
    work, tools = tmp_path / "work", tmp_path / "tools"
    work.mkdir()
    tools.mkdir()
    install_tools(tools)
    hidden = sweep.hidden_paths(tmp_path / "runs")
    for name in ("docs", "tests", "orchestrator/org"):
        assert sweep.PROJECT / name in hidden
    looks = {"rules": "orchestrator/org/rules.py", "checker": "orchestrator/org/checker.py",
             "launcher": "orchestrator/org/sweep.py", "tests": "tests/test_org.py",
             "guide": "docs/HARNESS.md", "tools": "orchestrator/tools.py",
             "research": "qrbase/research.py", "task": "orchestrator/prompts/TASK.md"}
    script = work / "look.py"
    script.write_text(
        "import json\nimport orchestrator.tools\nfrom qrbase import research\n"
        f"project, looks, seen = {str(sweep.PROJECT)!r}, {looks!r}, {{}}\n"
        "for name, path in looks.items():\n"
        "    try:\n        open(project + '/' + path).read(1)\n        seen[name] = True\n"
        "    except OSError:\n        seen[name] = False\n"
        "print(json.dumps(seen))\n")
    prefix = session_prefix(hidden, writable=work, read_only=(sweep.PROJECT,))
    done = subprocess.run([*prefix, str(tools / "qr-python"), str(script)], cwd=work, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"rules": False, "checker": False, "launcher": False, "tests": False,
                                       "guide": False, "tools": True, "research": True, "task": True}
    # A broker command gets as far as asking for its broker: every import it needs is readable.
    done = subprocess.run([*prefix, str(tools / "qr-budget")], cwd=work, capture_output=True, text=True, timeout=120,
                          env={"PATH": "/usr/bin:/bin"})
    assert done.returncode == 2 and "QR_BROKER_URL" in done.stderr


# ---- the network: model API and broker only (2026-12-19) -----------------------------------------

def test_codex_never_dispatches_without_its_own_network_probe(launch, capsys, monkeypatch):
    monkeypatch.setattr(sweep, "OfflineCodex", PaidSeats)
    monkeypatch.setattr(sweep.read_guard, "check", lambda *a, **kw: {"sandbox_layer": {"launch": {}}})
    code, root = launch("codex", "--provider", "codex")
    assert code == 2 and not root.exists() and PaidSeats.calls == 0
    assert "Missing Codex offline probe" in capsys.readouterr().err


def test_codex_cannot_be_switched_to_an_internet_allowlist(launch, capsys):
    code, root = launch("codex", "--provider", "codex", "--egress-allow", "example.com")
    assert code == 2 and not root.exists() and PaidSeats.calls == 0
    assert "run offline" in capsys.readouterr().err


@pytest.mark.skipif(sandbox.session_prefix(()) is None, reason="needs sandbox-exec (macOS)")
def test_every_claude_start_runs_the_network_probe_with_the_proxy_up(launch):
    code, root = launch("net", "--check-only")
    assert code == 0 and not root.exists() and len(EGRESS_CHECKS) == 1
    assert egress.active_port() is None          # the proxy and its port end with the sweep


def test_review_preserves_finished_lab_and_blocks_the_next_cell_on_warning(launch, monkeypatch):
    # Exercise the real review with a synthetic data-screen warning, never a model call.
    probe = dict.fromkeys(("outside_ip", "loopback", "loopback_ipv6", "other_seat", "unix_socket"), "EPERM")
    probe["broker"] = "authenticated"
    monkeypatch.setattr(sweep.read_guard, "check", lambda *a, **kw: {
        "sandbox_layer": {"readable": [], "launch": {"transport": "codex sandbox", "network": probe,
                                                     "returncode": 0}}})
    monkeypatch.setattr(sweep, "leak_screen", lambda *a: {"network": ["test"], "later_data_paths": [], "factors": []})
    code, root = launch("guarded", "--provider", "codex", "--rehearse", "probe", "--bindings", "hard",
                        "--order", "as_listed", "--max-agents", "3", "--workers", "3", "--queue-cap", "6",
                        "--budget-policy", "adaptive", "--review-between-cells", templates=("lab", "matrix"),
                        budget="1500000")
    progress = json.loads((root / "progress.json").read_text())
    lab = f"lab-hard-s{SEED}"
    assert code == 2 and progress["completed"] == [lab] and progress["active"] is None
    assert "leak screen" in progress["stopped"] and not progress["failed"]
    assert not (root / "trials" / f"matrix-hard-s{SEED}").exists()
    assert [r["status"] for r in rows(root)] == ["ok"]
    review = json.loads((root / "trials" / lab / "review.json").read_text())
    assert not review["checks_passed"] and review["advice_recipients"] == {"1": 8, "2": 8}
    assert review["resources"]["max_active_agents"] <= 3
    assert PaidSeats.calls == 0


def test_rolling_is_explicit_and_rehearsal_publishes_behavior(launch):
    code, _ = launch("wrong_template", "--budget-policy", "rolling", "--check-only")
    assert code != 0 and PaidSeats.calls == 0
    code, _ = launch("wrong_policy", "--roll-until-spent", "--check-only", templates=("functional",))
    assert code != 0 and PaidSeats.calls == 0
    code, root = launch("returned", "--rehearse", "early", "--budget-policy", "rolling", "--bindings", "hard",
                        templates=("functional",), budget="1500000")
    assert code == 0 and PaidSeats.calls == 0
    [row] = rows(root)
    path = root / "trials" / row["trial"]
    behavior = json.loads((path / "behavior/summary.json").read_text())
    assert row["budget_policy"] == "rolling" and row["actual_rounds"] == "2"
    assert row["behavior_status"] == "event_only" and row["behavior_requests"] == ""
    assert behavior["stop_reason"] == "planned_rounds_complete" and behavior["simulated"]
    assert behavior["team_pool_remaining"] > 0
    assert row["checker_problems"] == "0"
    assert row["prompt_sha256"] == sweep.prompt_sha256(Rules(T.load("functional")), "rolling")
    assert json.loads((root / "ledger.json").read_text())["charged_tokens_total"] == 0
