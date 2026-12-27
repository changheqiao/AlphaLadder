import csv
import json
from types import SimpleNamespace

import pytest

from functional_v3 import host
from functional_v3.host import queue
from qrbase.artifacts import file_hash, write_json


SHA = "a" * 64


@pytest.fixture
def case(tmp_path, monkeypatch):
    """Only synthetic billing metadata. The real launcher cannot be invoked."""
    launches = []
    monkeypatch.setattr(host, "source_sha", lambda: SHA, raising=False)
    monkeypatch.setattr(host, "main", lambda argv: launches.append(argv) or 0, raising=False)
    monkeypatch.setattr(queue.psutil, "pid_exists", lambda pid: False)
    data = tmp_path / "devdata"
    hidden = data / "qr-reading"
    output = tmp_path / "runs"
    previous = output / "token-experiments" / "adaptive-lab-matrix"
    state = output / "v3-queue.json"
    write_json(previous / "plan.json", dict(
        order=queue.CELLS, review_between_cells=True, rehearsal=None, evaluation="development CV",
        provider="codex", model="gpt-6.2-sol", reasoning_effort="high", budget_policy="adaptive",
        prior_spend=queue.ZERO, spend_cap_charged_tokens=24_000_000,
        templates={name: {"team_token_budget": 12_000_000} for name in ("lab", "matrix")},
        runtime={"read_guard": dict(control_read=str(data / "dev/bars.npy"), account_layer={str(hidden): False})}))
    rows = []
    for cell, filename in zip(queue.CELLS, ("oos-manifest.partial.json", "oos-manifest.json"), strict=True):
        directory = previous / "trials" / cell
        write_json(previous / filename, {"example": cell})
        rows.append(dict(experiment=previous.name, trial=cell, status="ok", behavior_status="verified",
                         model="gpt-6.2-sol", total_tokens=120, charged_tokens=100,
                         manifest_sha256=file_hash(previous / filename)))
        write_json(directory / "review.json", dict(trial=cell, checks_passed=True, simulated=False,
                                                   attention=[], charged_tokens=100, raw_tokens=120,
                                                   unused_tokens=11_999_900))
        write_json(directory / "behavior/runtime/summary.json", dict(charged_tokens=100, closed_sessions=1))
        write_json(directory / "sessions/one/token-usage.jsonl", dict(total_tokens=120, charged_tokens=100))
    with (previous / "registry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(previous / "progress.json", dict(active=None, completed=queue.CELLS, complete=True,
               stopped=None, failed={}, notes={}, manifest_sha256=rows[-1]["manifest_sha256"],
               attempts={cell: [dict(trial=cell, status="ok")] for cell in queue.CELLS}))
    write_json(previous / "ledger.json", dict(spend_cap=24_000_000, charged_tokens_total=200,
               prior_experiments=queue.ZERO, this_experiment=dict(raw_tokens=240, charged_tokens=200, sessions=2)))
    sweep = ["--name", "functional-v3", "--data", str(data), "--output", str(output),
             "--templates", "functional", "--order", "as_listed", "--bindings", "hard",
             "--seeds", "1605851573", "--provider", "codex", "--model", "gpt-6.2-sol", "--effort", "high",
             "--budget-policy", "rolling", "--rounds", "2", "--token-budget", "1500000", "--spend-cap", "12000000",
             "--cached-weight", "0.1", "--max-agents", "3", "--workers", "3", "--outstanding", "2", "--queue-cap", "6",
             "--roll-until-spent", "--developer-tools", "--shared-runtime", "--resource-trace",
             "--protect", str(hidden), "--allow-readable-protect"]
    argv = ["--previous", str(previous), "--pid", "23666", "--expected-sha", SHA, "--state", str(state), "--"]
    return SimpleNamespace(previous=previous, state=state, argv=argv, sweep=sweep, launches=launches,
                           run=lambda: queue.main(argv + sweep), record=lambda: json.loads(state.read_text()))


def edit(path, **updates):
    write_json(path, {**json.loads(path.read_text()), **updates})


def test_wait_then_dispatch_once_even_if_state_path_changes(case, monkeypatch):
    alive = iter([True, False])
    monkeypatch.setattr(queue.psutil, "pid_exists", lambda pid: next(alive))

    def waiting(seconds):
        assert seconds > 0 and case.record()["status"] == "waiting" and not case.launches
        competing = case.argv.copy()
        competing[-2] = str(case.state.with_name("other.json"))
        assert queue.main(competing + case.sweep) == 2

    monkeypatch.setattr(queue.time, "sleep", waiting)
    assert case.run() == 0
    state = case.record()
    assert state["status"] == "finished" and state["predecessor_spend"]["charged_tokens"] == 200
    assert case.run() == 2 and case.record() == state
    case.argv[-2] = str(case.state.with_name("another.json"))
    assert case.run() == 2
    assert "already claimed" in queue.read(case.state.with_name("another.json"))["reason"]
    assert case.launches == [case.sweep]


def test_lab_source_stop_is_preserved_even_if_incomplete(case):
    reason = "lab-hard-s1605851573: review required: harness changed"
    edit(case.previous / "progress.json", complete=False, stopped=reason, completed=queue.CELLS[:1])
    before = (case.previous / "progress.json").read_bytes()
    assert case.run() == 2 and not case.launches
    assert case.record()["status"] == "held" and reason in case.record()["reason"]
    assert (case.previous / "progress.json").read_bytes() == before


def test_wrong_wrapper_pid_never_starts(case):
    logs = case.state.parent / "logs"
    logs.mkdir()
    (logs / f"{case.previous.name}.pid").write_text("1122\n")
    assert case.run() == 2 and not case.launches
    assert "PID mismatch" in case.record()["reason"]


@pytest.mark.parametrize("path,update", [
    ("progress.json", {"active": "matrix"}), ("progress.json", {"notes": {"lab": ["missing report"]}}),
    ("progress.json", {"failed": {"lab": "failed"}}), ("progress.json", {"stopped": "review required"}),
    ("progress.json", {"complete": False}), ("plan.json", {"rehearsal": "plain"}),
    ("ledger.json", {"charged_tokens_total": 199}), ("oos-manifest.partial.json", {"changed": True}),
    ("oos-manifest.json", {"changed": True}), ("trials/lab-hard-s1605851573/review.json", {"simulated": True}),
    ("trials/matrix-hard-s1605851573/review.json", {"checks_passed": False}),
    ("trials/lab-hard-s1605851573/review.json", {"attention": ["harness changed"]}),
    ("trials/matrix-hard-s1605851573/review.json", {"raw_tokens": 125}),
    ("trials/lab-hard-s1605851573/behavior/runtime/summary.json", {"closed_sessions": 2}),
    ("trials/lab-hard-s1605851573/sessions/one/token-usage.jsonl", {"charged_tokens": 101}),
])
def test_unclean_or_unreconciled_receipts_hold(case, path, update):
    edit(case.previous / path, **update)
    assert case.run() == 2 and not case.launches
    assert case.record()["status"] == "held"


@pytest.mark.parametrize("flag,value", [
    ("--name", "../other"), ("--name", "adaptive-lab-matrix"), ("--templates", "lab"),
    ("--spend-cap", "24000000"), ("--model", "other"), ("--max-agents", "4"),
    ("--protect", "/elsewhere"), ("--data", "/elsewhere"), ("--output", "/elsewhere"),
])
def test_unapproved_arguments_hold(case, flag, value):
    case.sweep[case.sweep.index(flag) + 1] = value
    assert case.run() == 2 and not case.launches
    assert case.record()["status"] == "held"


@pytest.mark.parametrize("extra", [["--name", "second"], ["--prior", "other"], ["--rehearse"]])
def test_extra_flags_hold(case, extra):
    case.sweep.extend(extra)
    assert case.run() == 2 and not case.launches


@pytest.mark.parametrize("change", ["sha", "plan", "target"])
def test_recheck_after_wait(case, monkeypatch, change):
    alive = iter([True, False])
    monkeypatch.setattr(queue.psutil, "pid_exists", lambda pid: next(alive))

    def change_during_wait(seconds):
        if change == "sha":
            monkeypatch.setattr(host, "source_sha", lambda: "b" * 64)
        elif change == "plan":
            edit(case.previous / "plan.json", modified=True)
        else:
            (case.previous.parent / "functional-v3").mkdir()

    monkeypatch.setattr(queue.time, "sleep", change_during_wait)
    assert case.run() == 2 and not case.launches
    assert case.record()["status"] == "held"


def test_runner_failure_does_not_release_claim(case, monkeypatch):
    def fail(argv):
        assert case.record()["status"] == "launching"
        case.launches.append(argv)
        raise RuntimeError("probe failed")

    monkeypatch.setattr(host, "main", fail)
    assert case.run() == 2 and case.record()["status"] == "failed"
    case.argv[-2] = str(case.state.with_name("retry.json"))
    assert case.run() == 2 and case.launches == [case.sweep]


@pytest.mark.parametrize("error", [True, False])
def test_comparison_only_after_success_and_never_replays_paid_work(case, monkeypatch, error):
    from analysis import functional_context

    baseline = case.previous.parent / "v2/trials/functional-hard-s1605851573"
    write_json(baseline / "summary.json", {"status": "ok"})
    compared = []

    def compare(trial, out, **kwargs):
        compared.append((trial, out, kwargs["baseline"], len(case.launches)))
        if error:
            raise ValueError("unmatched")
        write_json(out / "summary.json", {})

    monkeypatch.setattr(functional_context, "report", compare)
    case.argv[-1:] = ["--baseline", str(baseline), "--"]
    assert case.run() == 0 and case.record()["status"] == "finished"
    target = case.previous.parent / "functional-v3/trials" / baseline.name
    assert compared == [(target, target / "behavior/context-vs-v2", baseline, 1)]
    assert ("comparison_error" in case.record()) == error
    assert ("comparison" in case.record()) != error
    assert case.run() == 2 and len(case.launches) == 1
