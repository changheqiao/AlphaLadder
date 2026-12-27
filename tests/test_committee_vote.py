"""Exercise the Committee-only CLI through the real foreground shell and session broker."""
import json

import pytest

from committee_v2 import host, vote
from committee_v2.host.team import ScriptedCommittee, ranked_votes
from orchestrator import foreground
from orchestrator.adapter import FakeAdapter, environment
from orchestrator.events import read_events
from orchestrator.org import checker, sweep
from orchestrator.scheduler import Trial
from review_teams.host import audit


def ballot(text, number=2):
    return {"round": number, "ranked_ballot": text}


@pytest.mark.parametrize("data, message", [
    (ballot("1 approve a\n2 reject b", 1), "current"),
    (ballot("1 approve a\n2 reject b", True), "current"),
    (ballot("1 approve a\n2 reject b") | {"votes": {}}, "current"),
    (ballot("1 approve a\n1 reject b"), "twice"),
    (ballot("1 approve a\n3 reject b"), "Line 2"),
    (ballot("1 approve a\n2 reject   "), "Line 2"),
    (ballot("1 approve a\n2 pass b"), "Rank 2"),
    (ballot("1 approve a\n2 reject " + "b" * 1001), "Rank 2"),
    (ballot("2 reject b"), "Missing ranks 1"),
    (ballot(""), "Missing ranks 1, 2"),
    (ballot("x" * (vote.MAX_BYTES + 1)), "64 KiB"),
])
def test_refuse_invalid_ballot(data, message):
    with pytest.raises(ValueError, match=message):
        ranked_votes(data, 2, ["a", "b"])


def test_mapping_uses_ranks_and_preserves_reasons():
    votes = ranked_votes(ballot("2 reject 重复 exposure\n1 approve IC > 0"), 2, ["b", "a"])
    assert votes == {"a": {"vote": "reject", "reason": "重复 exposure"},
                     "b": {"vote": "approve", "reason": "IC > 0"}}


def test_existing_file_client_keeps_partial_receipt(tmp_path, monkeypatch, capsys):
    source = tmp_path / "votes.json"
    data = {"votes": {"x": {"vote": "reject", "reason": "overlap"}}}
    source.write_text(json.dumps(data))
    requests = []

    def send(endpoint, token, action, payload):
        requests.append((action, payload))
        return {"accepted": True, "voted_on": 1, "left_in_queue": ["y"]}

    monkeypatch.setenv("QR_BROKER_URL", "fixture")
    monkeypatch.setenv("QR_TOKEN", "fixture")
    monkeypatch.setattr(vote.tools, "post", send)
    assert vote.main([str(source)]) == 0
    assert requests == [("vote", data)]
    assert json.loads(capsys.readouterr().out)["left_in_queue"] == ["y"]


class ScriptedFullQueue(ScriptedCommittee):
    def _worker(self, session, tool):
        record = super()._worker(session, tool)
        for i in range(4):
            salt = session.round * 10000 + int(session.agent[1:]) * 10 + i
            assert "result" in self._submit(session, tool, f"extra{salt}", salt)
        return record

    def _manager(self, session, tool):
        brief = session.brief
        queue = brief["queue"]
        assert len(queue) == 40

        def run(command):
            return foreground.run(command, 30, session.workdir, environment(session), lambda: True)

        if brief["committee_stage"] == "prepare":
            if session.agent == "committee1":
                early = run(f"qr-vote --round {session.round} <<'VOTES'\n1 approve early\nVOTES")
                assert early["exit_code"] != 0 and "Only the vote session" in early["output"]
            return super()._manager(session, tool)

        command = brief["vote_command"]
        assert command == f"qr-vote --round {session.round} <<'VOTES'"
        rows = [f"{row['rank']} {'approve' if row['rank'] == 1 else 'reject'} reason {row['rank']} $(echo literal)"
                for row in reversed(queue)]

        def submit(lines):
            return run("\n".join([command, *lines, "VOTES"]))

        if session.agent == "committee1" and session.round == 2:
            bad = submit(rows[:-1])
            assert bad["exit_code"] != 0 and "Missing ranks 1" in bad["output"]
            repeated = submit(rows + rows[-1:])
            assert repeated["exit_code"] != 0 and "appears twice" in repeated["output"]
        accepted = submit(rows)
        assert accepted["exit_code"] == 0, accepted
        receipt = json.loads(accepted["output"])
        assert receipt == {"accepted": True, "voted_on": 40, "left_in_queue": []}
        if session.agent == "committee1" and session.round == 2:
            assert json.loads(submit(rows)["output"]) == dict(receipt, replayed=True)
        return {"budget": tool("budget"), "vote": receipt}


def test_two_rounds_full_ballots_native_receipts(engine, tmp_path):
    trial = tmp_path / "cli"
    with host.installed():
        scheduler = sweep.OrgScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), trial,
            template=host.design(), binding="hard", jobs=3, budget_policy="adaptive",
            shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
        scheduler.adapter = ScriptedFullQueue()
        scheduler.run()
        result = audit.report(trial, tmp_path / "audit")
        assert result["verified"] and result["simulated"]
        assert not checker.check(trial)["problems"]
    events = list(read_events(trial / "events.jsonl"))
    for number in (1, 2):
        phase = [e for e in events if e.get("round") == number]
        ids, = [e["factor_ids"] for e in phase if e["type"] == "gate_queue"]
        ballots = [e for e in phase if e["type"] == "gate_vote"]
        assert len(ballots) == 3 and len(ids) == 40
        for row in ballots:
            assert row["votes"] == {key: "reject" if i else "approve" for i, key in enumerate(ids)}
            assert row["reasons"] == {key: f"reason {i} $(echo literal)" for i, key in enumerate(ids, 1)}
