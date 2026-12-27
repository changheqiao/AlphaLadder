"""Swarm broker and real seat CLI over a local session. No model or market data needed."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess

import pytest

from orchestrator import local_broker
from orchestrator.events import read_events
from orchestrator.org.rules import Rules
from swarm import client, host
from swarm.host.api import PAGE_SIZE, SwarmBroker, prompt
from tests.test_rolling_broker import session


class Controller:
    """Small scheduler stub. The real scheduler is exercised in the trial tests."""
    def __init__(self, seats):
        self.seats = seats
        self.members = {seats[0]: dict(parent=None, invitation=None)}
        self.resting = set()

    def spawn(self, agent, text):
        if len(self.members) == len(self.seats):
            raise ValueError("At capacity")
        child = self.seats[len(self.members)]
        self.members[child] = dict(parent=agent, invitation=text)
        return child

    def status(self):
        return dict(members=list(self.members), resting=sorted(self.resting), capacity=len(self.seats))

    def rest(self, agent):
        self.resting.add(agent)

    def wake(self, agent):
        self.resting.discard(agent)


@pytest.fixture
def swarm(tmp_path, engine):
    rules = Rules(host.design())
    b = SwarmBroker(tmp_path / "swarm", engine, structure="token_team", researchers=rules.workers,
                    visibility="shared_ledger", rules=rules, binding="hard", budget_policy="adaptive")
    try:
        b.swarm = Controller(b.researchers)
        b.open_round(1)
        b.open_allocations(dict.fromkeys(b.researchers, 50000), {})
        b.work_limits = dict.fromkeys(b.researchers, (0, 50000))
        yield b
    finally:
        b.close()


def test_swarm_prompt_and_broker_cli(swarm, tmp_path):
    text = prompt(swarm.rules, "r01", "adaptive", True)
    assert all(token in text for token in ("qr-swarm spawn", "qr-swarm inbox", "qr-swarm peers", "qr-swarm send",
                                           "qr-swarm rest", "qr-batch", "qr-ledger", "qr-submit", "2026-07-31"))
    assert "cannot see their work" not in text and "your seat's direction" not in text
    client.install(tmp_path)
    with session(swarm, "r01", token_budget=40000) as token:
        def request(action, data):
            return swarm.call(token, action, data)

        with local_broker.channel(tmp_path, request, token) as endpoint:
            def cli(*args):
                env = dict(os.environ, QR_TOKEN=token, QR_BROKER_URL=endpoint, QR_COMPACT_JSON="1")
                return subprocess.run([tmp_path / "qr-swarm", *args], env=env, capture_output=True,
                                      text=True, timeout=30, cwd=tmp_path)

            invitation = "研究方向 $(echo forbidden)"
            assert json.loads(cli("spawn", invitation).stdout) == {"child": "r02", "replayed": False}
            assert json.loads(cli("spawn", invitation).stdout)["replayed"]
            assert json.loads(cli("spawn", invitation, "--key", "next").stdout)["child"] == "r03"
            assert json.loads(cli("peers").stdout)["members"] == ["r01", "r02", "r03"]
            assert json.loads(cli("send", "r02", "test").stdout)["recipients"] == ["r02"]
            assert cli("send", "r01", "no").returncode == 2
            assert not json.loads(cli("inbox", "--after", "0").stdout)["messages"]
            assert json.loads(cli("rest").stdout) == {"rest": True}
        assert request("budget", {})["research_runtime"]
        assert request("budget", {})["remaining_tokens"] == 40000
    with pytest.raises(PermissionError):
        swarm.call(token, "swarm_inbox", {})
    with session(swarm, "r02"):
        assert swarm.swarm_brief("r02")["invitation"] == invitation


def test_swarm_recruit_is_atomic_recursive_and_retry_safe(swarm):
    with session(swarm, "r01") as one:
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(lambda _: swarm.call(one, "swarm_spawn", {"text": "one"}), range(8)))
        assert sum(not r["replayed"] for r in replies) == 1
        assert {r["child"] for r in replies} == {"r02"}
        with session(swarm, "r02") as two:
            assert swarm.call(two, "swarm_spawn", {"text": "one"})["child"] == "r03"
            with session(swarm, "r03"):
                assert swarm.swarm_brief("r03")["parent"] == "r02"
            for i in range(3, len(swarm.researchers)):
                swarm.call(two, "swarm_spawn", {"key": str(i), "text": "one"})
            with pytest.raises(ValueError, match="already"):
                swarm.call(two, "swarm_spawn", {"key": "3", "text": "change"})
            with pytest.raises(ValueError, match="capacity"):
                swarm.call(two, "swarm_spawn", {"text": "extra"})
            assert swarm.call(two, "swarm_spawn", {"text": "one"})["replayed"]


def test_swarm_delivery_scope_pages_retrieval_and_wakeup(swarm):
    with session(swarm, "r01") as one:
        swarm.call(one, "swarm_spawn", {"text": "a"})
        swarm.call(one, "swarm_spawn", {"text": "b"})
        for i in range(PAGE_SIZE + 1):
            swarm.call(one, "swarm_send", {"to": "r02", "text": f"private {i}"})
        with session(swarm, "r02") as two, session(swarm, "r03") as three:
            assert not swarm.swarm_brief("r03")["messages"]
            page = swarm.swarm_brief("r02")
            assert len(page["messages"]) == PAGE_SIZE and page["more"] and page["unread"] == 1
            assert swarm.call(two, "swarm_peers", {})["unread"] == 1
            with pytest.raises(ValueError, match="waiting direct"):
                swarm.call(two, "swarm_rest", {})
            assert swarm.call(two, "swarm_inbox", {"after": 0})["unread"] == 1
            last = swarm.call(two, "swarm_inbox", {})
            assert last["messages"][0]["message_id"] == PAGE_SIZE + 1 and not last["more"]
            assert not swarm.call(two, "swarm_inbox", {})["messages"]
            swarm.call(two, "swarm_rest", {})
            reply = swarm.call(one, "swarm_send", {"to": "all", "text": "hello"})
            assert reply["recipients"] == ["r02", "r03"] and swarm.swarm.resting == {"r02"}
            assert swarm.call(three, "swarm_inbox", {"after": 0})["messages"][0]["text"] == "hello"
            swarm.call(three, "swarm_send", {"to": "r02", "text": "please return"})
            assert not swarm.swarm.resting
            swarm.call(one, "swarm_spawn", {"text": "c"})
            with session(swarm, "r04"):
                assert not swarm.swarm_brief("r04")["messages"]
        with session(swarm, "r02"):
            assert [m["text"] for m in swarm.swarm_brief("r02")["messages"]] == ["hello", "please return"]
    events = list(read_events(swarm.directory / "events.jsonl"))
    assert [mid for r in events if r["type"] == "swarm_read" and r["agent"] == "r02"
            for mid in r["message_ids"]] == list(range(1, PAGE_SIZE + 4))


def test_swarm_reject_spoofed_malformed_and_unactivated_commands(swarm):
    with session(swarm, "r01") as one, session(swarm, "r02") as inactive:
        with pytest.raises(ValueError, match="Current Swarm"):
            swarm.call(inactive, "swarm_peers", {})
        for action, data in [
            ("spawn", {"text": "x", "agent": "r02"}), ("spawn", {"text": "x", "key": None}),
            ("spawn", {"text": " "}), ("spawn", {"text": "x" * 1001}), ("spawn", {"text": ["test"]}),
            ("send", {"to": "r01", "text": "x"}), ("send", {"to": "all", "text": "x"}),
            ("send", {"to": "r02", "text": "x"}), ("inbox", {"after": True}),
            ("inbox", {"after": -1}), ("peers", {"agent": "r01"}), ("rest", {"target": "r01"}),
        ]:
            with pytest.raises(ValueError):
                swarm.call(one, "swarm_" + action, data)
        assert swarm.call(one, "swarm_peers", {})["members"] == ["r01"]
