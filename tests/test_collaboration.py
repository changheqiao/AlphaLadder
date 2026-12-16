"""Shared designs (L1 shared_library, L2 shared_board): what an agent sees comes only from the
round-open snapshot and its own work, so results do not depend on the order or concurrency in
which agents run; authors are anonymous and listings are capped, so nothing reveals team size."""
import json

import pytest

from baselines.factors import TEN_FACTORS
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.broker import DIGEST_DISTINCT, DIGEST_SOURCES, DIGEST_TOP, Broker
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS

SEED = PROTOCOL_SEEDS[0]
NAMES = sorted(TEN_FACTORS)


class Team(FakeAdapter):
    """Paid fake. Each session submits one factor (its own per agent and round), probes what it can
    see of teammates, and nominates; it spends its whole session target."""
    paid = True

    def __init__(self, probe=None):
        super().__init__(self._script)
        self.records, self.probe = {}, probe

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        number = session.brief.get("round", {}).get("number", 1)
        index = (int(session.agent[1:]) * 3 + number) % len(NAMES)
        path = session.workdir / f"{NAMES[index]}.py"
        path.write_text(TEN_FACTORS[NAMES[index]] + f"\n# {session.agent} round {number}\n")
        result = tool("submit", str(path), "--name", NAMES[index], "--why", "Fixture.", "--wait")
        record = {"brief_team": session.brief.get("team"), "submit": {k: v for k, v in result.items() if k != "job"}}
        if self.probe is not None:
            record["probe"] = self.probe(session, tool, result)
        self.records[(session.agent, number)] = record
        tool("select", result["factor_id"])

    def run(self, session, request):
        super().run(session, request)
        used = session.soft_budget or session.token_budget
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "token_budget", True)


def run_team(engine, tmp_path, *, n, rounds=3, jobs=1, visibility="shared_library", adapter=None, name="t"):
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs, token_budget=rounds * 300_000, visibility=visibility)
    scheduler.adapter = adapter or Team()
    return scheduler, scheduler.run()


def strip(records):
    """Records keyed `agent:round`, as plain JSON (job IDs were already left out)."""
    return json.loads(json.dumps({f"{agent}:{number}": value for (agent, number), value in records.items()},
                                 sort_keys=True))


def test_a_teammates_work_in_the_current_round_is_invisible_everywhere(engine, tmp_path):
    seen = {}

    def probe(session, tool, result):
        number = session.brief["round"]["number"]
        if session.agent != "r02":
            seen.setdefault("r01", {})[number] = result["factor_id"]
            return None
        other = seen["r01"][number]          # r01 ran first in this round (one agent at a time)
        out = {"library": [entry["id"] for entry in tool("library")["factors"]]}
        for action, argv in (("evaluate", ["evaluate", other, "--wait"]), ("select", ["select", other]),
                             ("builds_on", ["submit", str(session.workdir / "x.py"), "--name", "x", "--why", "x",
                                            "--builds-on", other])):
            (session.workdir / "x.py").write_text(TEN_FACTORS["size"] + "\n# probe\n")
            try:
                tool(*argv)
                out[action] = "allowed"
            except ValueError as exc:
                out[action] = str(exc)
        out["similar"] = [item["id"] for item in result.get("most_similar", [])]
        out["digest"] = [row["id"] for row in session.brief["team"]["factors"]]
        out["other"] = other
        return out

    run_team(engine, tmp_path, n=2, rounds=2, adapter=(adapter := Team(probe)))
    now = adapter.records[("r02", 1)]["probe"]
    other = now["other"]
    assert other not in now["library"] and other not in now["digest"] and other not in now["similar"]
    assert "unavailable" in now["evaluate"] and "unavailable" in now["select"] and "cannot see" in now["builds_on"]
    later = adapter.records[("r02", 2)]["probe"]
    previous = seen["r01"][1]
    assert previous in later["library"] and previous in later["digest"]   # merged at the round's end


def test_results_do_not_depend_on_order_or_concurrency(engine, tmp_path):
    runs = {}
    for jobs in (1, 2, 3):
        adapter = Team()
        run_team(engine, tmp_path, n=3, jobs=jobs, adapter=adapter, name=f"j{jobs}")
        runs[jobs] = strip(adapter.records)
    assert runs[1] == runs[2] == runs[3]
    # The comparison covers real content: later rounds carry a team digest and marginal scores.
    assert runs[1]["r02:3"]["brief_team"]["factors"] and "marginal" in runs[1]["r02:3"]["submit"]["result"]


def test_marginal_score_is_against_the_round_start_best_set(engine, tmp_path):
    scheduler, _ = run_team(engine, tmp_path, n=2, rounds=3, adapter=(adapter := Team()))
    events = [event for event in read_events(scheduler.directory / "events.jsonl") if event["type"] == "team_base"]
    bases = {event["round"]: event["factor_ids"] for event in events}
    base_cv = {event["round"]: event["cv_pnl_bps"] for event in events}
    assert bases[1] == [] and bases[2]                       # round 1 has no team yet
    checked = 0
    for (agent, number), record in adapter.records.items():
        marginal = record["submit"]["result"].get("marginal")
        if number == 1:
            assert marginal is None
        else:
            assert marginal is not None
        if marginal and "marginal_bps" in marginal:
            checked += 1
            # Measured against the best set logged when this round opened, nothing else.
            assert marginal["team_best_set_cv_pnl_bps"] == pytest.approx(base_cv[number])
            gap = marginal["with_this_factor_cv_pnl_bps"] - marginal["team_best_set_cv_pnl_bps"]
            assert marginal["marginal_bps"] == pytest.approx(gap) and marginal["marginal_se_bps"] > 0
    assert checked >= 2


def test_teammates_are_anonymous_and_the_brief_does_not_reveal_team_size(engine, tmp_path):
    keys = {}
    for n in (2, 4):
        adapter = Team()
        run_team(engine, tmp_path, n=n, rounds=2, adapter=adapter, name=f"n{n}")
        later = [record["brief_team"] for (agent, number), record in adapter.records.items() if number == 2]
        text = json.dumps(later)
        assert '"r0' not in text and '"agent"' not in text
        assert {row["by"] for team in later for row in team["factors"]} <= {"you", "teammate"}
        keys[n] = {frozenset(team) for team in later} | {frozenset(row) - {"source"} for team in later
                                                          for row in team["factors"]}
    assert keys[2] == keys[4]


def test_the_digest_has_a_fixed_size(engine, tmp_path):
    broker = Broker(tmp_path / "b", engine, structure="token_team", researchers=("r01", "r02"),
                    visibility="shared_library")
    try:
        for i in range(60):
            key = f"f{i:02d}"
            broker.sources[key] = f"# {i}\n"
            broker.library[key] = {"id": key, "name": key, "why": "w", "round": 1, "pnl_bps": i / 10, "se_bps": 1,
                                   "ic": 0.0, "max_abs_corr": (i % 7) / 7,
                                   "submissions": [{"agent": "r02", "id": key, "name": key, "why": "w", "round": 1}]}
        broker.open_round(1)
        broker.set_team_base(["f00", "f01"], {"pnl_bps": 1.0, "se_bps": 0.5})
        view = broker.team_view("r01")
        assert len(view["factors"]) == DIGEST_TOP + DIGEST_DISTINCT
        assert sum("source" in row for row in view["factors"]) == DIGEST_SOURCES
        assert [row["id"] for row in view["factors"][:2]] == ["f00", "f01"] and view["factors"][0]["in_team_best_set"]
    finally:
        broker.close()


def test_isolated_design_shows_no_team(engine, tmp_path):
    adapter = Team()
    run_team(engine, tmp_path, n=2, rounds=2, visibility="isolated", adapter=adapter)
    assert all(record["brief_team"] is None for record in adapter.records.values())
    assert all("marginal" not in record["submit"]["result"] for record in adapter.records.values())


class BoardTeam(Team):
    """Team that also reads the board and posts one finding per session."""

    def _script(self, session, tool):
        super()._script(session, tool)
        number = session.brief["round"]["number"]
        record = self.records[(session.agent, number)]
        record["board_read"] = tool("board")["posts"]
        tool("post", f"{session.agent} learned something in round {number}", "--kind", "finding")


def test_board_posts_reach_teammates_only_from_the_next_round(engine, tmp_path):
    adapter = BoardTeam()
    run_team(engine, tmp_path, n=2, rounds=3, visibility="shared_board", adapter=adapter)
    first = adapter.records[("r02", 1)]
    assert first["board_read"] == [] and first["brief_team"]["board"] == []     # r01 posted earlier this round
    later = adapter.records[("r02", 2)]
    texts = {post["text"]: post for post in later["board_read"]}
    assert "r01 learned something in round 1" in texts and texts["r01 learned something in round 1"]["by"] == "teammate"
    assert "r01 learned something in round 2" not in texts
    assert [post["round"] for post in adapter.records[("r01", 3)]["brief_team"]["board"]] == [2, 2, 1, 1]
    assert '"r0' not in json.dumps([post["by"] for post in later["board_read"]])


def test_board_results_do_not_depend_on_order_or_concurrency(engine, tmp_path):
    runs = {}
    for jobs in (1, 2):
        adapter = BoardTeam()
        run_team(engine, tmp_path, n=3, jobs=jobs, visibility="shared_board", adapter=adapter, name=f"b{jobs}")
        runs[jobs] = strip(adapter.records)
    assert runs[1] == runs[2] and runs[1]["r03:3"]["brief_team"]["board"]


def test_board_rules(engine, tmp_path):
    for visibility in ("isolated", "shared_library", "shared_board"):
        broker = Broker(tmp_path / visibility, engine, structure="token_team", researchers=("r01",),
                        visibility=visibility)
        try:
            broker.open_round(1)
            token = broker.open_session("r01", "research", None, token_budget=1000)
            if visibility != "shared_board":
                with pytest.raises(ValueError, match="not part of this design"):
                    broker.call(token, "post", {"text": "x", "kind": "finding"})
                continue
            with pytest.raises(ValueError, match="--kind"):
                broker.call(token, "post", {"text": "x"})
            with pytest.raises(ValueError, match="1000"):
                broker.call(token, "post", {"text": "x" * 1001, "kind": "idea"})
            for i in range(5):
                broker.call(token, "post", {"text": f"p{i}", "kind": "dead_end"})
            with pytest.raises(ValueError, match="At most 5"):
                broker.call(token, "post", {"text": "p5", "kind": "idea"})
        finally:
            broker.close()


def test_building_on_a_teammates_factor_is_counted(engine, tmp_path):
    def probe(session, tool, result):
        teammates = [row["id"] for row in session.brief["team"]["factors"] if row["by"] == "teammate"]
        if session.brief["round"]["number"] == 2 and teammates:
            path = session.workdir / "derived.py"
            path.write_text(TEN_FACTORS["volatility"] + f"\n# derived by {session.agent}\n")
            tool("submit", str(path), "--name", "derived", "--why", "Develops a teammate's idea.",
                 "--builds-on", teammates[0], "--wait")
            return "built"
        return None

    adapter = Team(probe)
    scheduler, result = run_team(engine, tmp_path, n=2, rounds=2, adapter=adapter)
    built = sum(record.get("probe") == "built" for record in adapter.records.values())
    assert built == 2 and result["collaboration"]["builds_on_teammate"] == built
    assert result["collaboration"]["builds_on_own"] == 0
