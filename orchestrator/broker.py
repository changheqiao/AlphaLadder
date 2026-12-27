"""Only the broker mutates a trial. The HTTP layer delegates to the same typed tool API."""
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from threading import RLock, Thread
import time

from orchestrator import ledger
from orchestrator.lead_team import CardBook
from orchestrator.lead_team_v2 import ProgrammeBook
from orchestrator.review_team import REVIEWER, VETO_CAP as VETO_CAP_FOR_BRIEF, ReviewBook
from orchestrator.events import Events, replay
from orchestrator.jobs import EvaluationWorkers, FairQueue
from qrbase.artifacts import atomic_bytes, json_bytes, write_json
from qrbase.cv import deflated, factor_correlation, folds_for
from qrbase.runner import FactorError, factor_id, scan

# Similarity shown with every submit and quick check: the closest of the agent's own earlier
# factors and the ten baseline factors, by pooled correlation of demeaned values.
SIMILAR_SHOWN, SIMILAR_MIN, NEAR_COPY = 3, 0.3, 0.9

# What a token-team agent can see of its teammates. Everything shared comes from the snapshot taken
# when the round opened, so no agent sees anything another agent did in the same round.
#   isolated        only its own work (L0)
#   shared_library  the team library snapshot, the team's best set, marginal scores (L1)
#   shared_board    shared_library plus the research board from earlier rounds (L2)
#   shared_ledger   shared_board plus the harness-written trial ledger and the novelty gate (L3)
#   review_team     shared_ledger plus a reviewer seat that reviews each closed round and may veto
#                   (L4, orchestrator/review_team.py)
#   lead_team       shared_ledger plus a lead who proposes hypothesis cards and reflects, and
#                   engineers who implement only cards assigned to them (L5, orchestrator/lead_team.py)
#   lead_team_v2    L5 v2: the lead writes research programmes of ranked tests; engineers work down
#                   them; the team-union set is final (orchestrator/lead_team_v2.py)
#   shared_ledger_reading  shared_ledger plus the reading pack in every researcher's workdir (the
#                   control that separates L5's reading from its role split)
VISIBILITIES = ("isolated", "shared_library", "shared_board", "shared_ledger", "review_team", "lead_team",
                "lead_team_v2", "shared_ledger_reading")
BOARD_DESIGNS = {"shared_board", "shared_ledger", "review_team", "lead_team", "lead_team_v2",
                 "shared_ledger_reading"}
LEDGER_DESIGNS = {"shared_ledger", "review_team", "lead_team", "lead_team_v2", "shared_ledger_reading"}
LEAD_DESIGNS = {"lead_team", "lead_team_v2"}
DIGEST_TOP, DIGEST_DISTINCT, DIGEST_SOURCES, LIBRARY_CAP = 20, 10, 10, 32
POST_KINDS = ("finding", "dead_end", "idea")
DIGEST_POSTS, BOARD_CAP, POSTS_PER_ROUND, POST_CHARS = 20, 50, 5, 1000
MY_FACTORS_CAP = 30   # earlier rounds' own factors in a continuation brief: the best ones, at most this many


@dataclass
class Session:
    agent: str
    phase: str
    budget: float | None
    round: int
    visible: dict
    board: list
    ledger: dict
    submissions: int = 0
    evaluations: int = 0
    observed_cost: float = 0
    token_budget: int | None = None
    used_tokens: int = 0
    nominated: bool = False
    agent_budget: int | None = None     # the agent's whole budget, across sessions
    agent_used_before: int = 0          # charged tokens its earlier sessions used
    label: str | None = None            # the session's directory name, so the trajectory can join on it

    @property
    def researcher(self):
        return self.phase == "research"


def compact_score(score):
    """The scalar parts of a submission's score (no per-day series), plus its marginal and nearest factors."""
    kept = {key: value for key, value in score.items()
            if value is None or isinstance(value, (int, float, str, bool))}
    for key in ("marginal", "most_similar"):
        if key in score:
            kept[key] = score[key]
    return kept


class Broker:
    def __init__(self, directory, evaluator, *, structure, researchers, fix=False, workers=2, cached_weight=1.0,
                 reference=None, max_outstanding=2, queue_cap=None, visibility="isolated", card_seed=0,
                 reading=()):
        if visibility not in VISIBILITIES:
            raise ValueError(f"Unknown visibility {visibility!r}; choose from {VISIBILITIES}")
        if structure not in {"lead", "independent", "shared", "solo", "token_team"}:
            raise ValueError("Unknown structure")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.evaluator = evaluator
        self.structure, self.researchers, self.fix = structure, tuple(researchers), fix
        self.events = Events(self.directory)
        self.lock = RLock()
        self.compute = EvaluationWorkers(evaluator, workers)
        self.queue = FairQueue(workers)
        self.library, self.board = {}, []
        self.sources, self.jobs, self.sessions = {}, {}, {}
        self.pending, self.pending_posts = [], []
        self.round = 0
        self.round_open = False
        self.assigned, self.selected = None, None
        self.nominations = {}
        self.submits = self.evaluations = 0
        self.actions = {}
        self.last_session_actions = {}
        self.round_counts = {}
        self.spent = 0.0
        self.cached_weight = cached_weight
        # Factors every agent may be compared with (the baseline), as {name: source}.
        self.reference = dict(reference or {})
        self.quick_checks = 0
        self.visibility = visibility
        self.team_base = {"factor_ids": [], "cv_pnl_bps": None, "cv_se_bps": None}
        # Admission: each agent may have `max_outstanding` scoring jobs queued or running, and the
        # whole trial `queue_cap`. Beyond that a tool call is refused at once with "busy", and is not
        # counted as a try. `paused` (set by the resource watchdog) refuses new jobs the same way.
        self.max_outstanding, self.queue_cap = max_outstanding, queue_cap
        self.job_agents = {}
        self.paused = None
        self.blocked_agents = {}
        # L3 and above: every closed submission as a ledger record (orchestrator/ledger.py).
        self.trials, self.round_trials = [], []
        # L5: the lead's cards and reflections (orchestrator/lead_team.py).
        self.cards = None
        if structure == "token_team" and visibility in LEAD_DESIGNS:
            book = ProgrammeBook if visibility == "lead_team_v2" else CardBook
            self.cards = book(self.researchers, card_seed, reading)
        # L5 v2: cards are programmes of tests, and the lead's pick is a secondary set.
        self.programmes = isinstance(self.cards, ProgrammeBook)
        self.lead_pick = None
        # L4: the reviewer's queues, reviews and vetoes (orchestrator/review_team.py).
        self.reviews = ReviewBook() if structure == "token_team" and visibility == "review_team" else None

    @property
    def has_board(self):
        return self.structure == "token_team" and self.visibility in BOARD_DESIGNS

    @property
    def ledgered(self):
        return self.structure == "token_team" and self.visibility in LEDGER_DESIGNS

    def close(self):
        try:
            self.queue.close()
        finally:
            self.compute.close()

    def log(self, event_type, **fields):
        with self.lock:
            self.events.log(event_type, **fields)

    def activity_in_last_session(self, agent):
        """Whether the agent's most recent session submitted or evaluated anything."""
        with self.lock:
            return self.last_session_actions.get(agent, 0) > 0

    def own_accepted(self, agent):
        """The agent's factors accepted in earlier rounds (the library holds only closed rounds)."""
        return [entry for entry in self.library.values()
                if any(item["agent"] == agent for item in entry["submissions"])]

    def own_submissions(self, agent):
        """The agent's factors from earlier rounds and its submissions this round, with scores."""
        with self.lock:
            earlier = sorted(self.own_accepted(agent), key=lambda entry: (-entry["pnl_bps"], entry["id"]))
            mine = [{"id": entry["id"], "name": entry["name"], "status": "accepted_earlier_round",
                     **{key: entry.get(key) for key in ("pnl_bps", "se_bps", "ic")}}
                    for entry in earlier[:MY_FACTORS_CAP]]
            for job, info in self.pending:
                if info["agent"] != agent:
                    continue
                future = self.jobs[job][1]
                entry = {"id": info["id"], "name": info["name"], "status": "pending"}
                if future.done():
                    error = future.exception()
                    entry["status"] = "refused" if error else "scored"
                    if not error:
                        score = future.result()
                        entry.update({key: score.get(key) for key in ("pnl_bps", "se_bps", "ic")})
                mine.append(entry)
            return mine

    def activity(self, agent):
        """Submissions and evaluations by one agent so far; the scheduler uses it to stop idle loops."""
        with self.lock:
            return self.actions.get(agent, 0)

    def ledger(self):
        return {
            "evaluate_calls": self.evaluations, "submissions": self.submits,
            "distinct_factors": len(self.sources), "attempts": self.submits + self.evaluations,
            "quick_checks": self.quick_checks,
        }

    def open_round(self, round_number):
        if self.round_open or self.sessions or round_number != self.round + 1:
            raise RuntimeError("Invalid round transition")
        self.round, self.round_open = round_number, True
        self.round_library, self.round_board = dict(self.library), list(self.board)
        self.round_trials = list(self.trials)
        self.round_ledger = self.ledger()
        self.log("round_opened", round=self.round, **self.round_ledger)
        if self.cards is not None:
            assignment = self.cards.open_round(round_number)
            self.log("cards_assigned", round=round_number, assignment=assignment,
                     cards=[self.cards.cards[key] for keys in assignment.values() for key in keys])

    def open_session(self, agent, phase, budget, *, token_budget=None, agent_budget=None, agent_used_before=0,
                     label=None):
        with self.lock:
            if phase == "research" or (phase == "support" and self._seat_phase(agent, phase)):
                if not self.round_open or agent not in self.researchers:
                    raise RuntimeError("Researcher session outside a round")
                visible, board, ledger = self.round_library, self.round_board, self.round_ledger
            else:
                seat = (agent == "lead" and phase in {"plan", "review", "select", "propose"}) or (
                    self.reviews is not None and agent == REVIEWER and phase == "critique") or (
                    self._seat_phase(agent, phase))
                if self.round_open or not seat:
                    raise RuntimeError("Lead session outside its phase")
                visible, board, ledger = self.library, self.board, self.ledger()
            token = secrets.token_urlsafe(32)
            self.last_session_actions[agent] = 0
            self.sessions[token] = Session(
                agent, phase, budget, self.round, visible, board, ledger, token_budget=token_budget,
                agent_budget=agent_budget, agent_used_before=agent_used_before, label=label,
            )
            self.log("session_started", agent=agent, phase=phase, round=self.round, budget_usd=budget,
                     token_budget=token_budget, **({"session": label} if label else {}))
            return token

    def update_usage(self, token, cost):
        with self.lock:
            session = self.sessions[token]
            session.observed_cost = max(cost, session.observed_cost)

    def update_tokens(self, token, usage):
        with self.lock:
            session = self.sessions[token]
            total = usage.get("charged_tokens", usage["total_tokens"])
            if total != session.used_tokens:
                session.used_tokens = total
                self.log("token_usage", **self._actor(session), tokens=usage)

    def close_session(self, token, result):
        with self.lock:
            session = self.sessions.pop(token)
            cost = max(result.cost_usd, session.observed_cost) if result.estimated else result.cost_usd
            self.spent += cost
            self.log(
                "session_ended", agent=session.agent, phase=session.phase, round=session.round,
                status=result.status, cost_usd=cost, tokens=result.tokens,
                estimated_cost=result.estimated, rate_limits=result.rate_limits, transcript=str(result.transcript),
                guard=result.guard, **({"session": session.label} if session.label else {}),
            )
            if any(result.guard.values()):
                self.log("guard_hit", agent=session.agent, phase=session.phase, round=session.round, **result.guard)

    def _actor(self, session):
        return {"agent": session.agent, "phase": session.phase, "round": session.round}

    def _own(self, session):
        """This agent's tries in the current round, across all of its sessions in the round."""
        return self.round_counts.get((session.agent, session.round),
                                     {"submissions": 0, "evaluations": 0, "quick": 0})

    def _count(self, session, kind):
        counts = self.round_counts.setdefault((session.agent, session.round),
                                              {"submissions": 0, "evaluations": 0, "quick": 0})
        counts[kind] += 1
        self.actions[session.agent] = self.actions.get(session.agent, 0) + 1
        self.last_session_actions[session.agent] = self.last_session_actions.get(session.agent, 0) + 1

    def _act(self, session):
        """Work by a between-rounds seat (a proposal, reflection, review or pick): it keeps the seat's
        phase going, as submissions and evaluations keep a researcher's round going."""
        self.actions[session.agent] = self.actions.get(session.agent, 0) + 1
        self.last_session_actions[session.agent] = self.last_session_actions.get(session.agent, 0) + 1

    def _attempts(self, session):
        own = self._own(session)
        return session.ledger["attempts"] + own["submissions"] + own["evaluations"]

    @property
    def shared(self):
        return self.structure == "token_team" and self.visibility != "isolated"

    # Hooks for a team run from an organization template (orchestrator/org/broker.py). Here every
    # seat of a shared design reads the whole team's records, so each returns what it is given.
    def _seat_phase(self, agent, phase):
        """Whether `agent` holds a between-rounds seat that works in `phase`."""
        return False

    def _snapshot_for(self, agent):
        """The round-open library as `agent` reads it."""
        return self.round_library

    def _base_for(self, agent):
        """The best set that `agent`'s marginal scores are measured against."""
        return self.team_base

    def _posts_for(self, agent, posts):
        return posts

    def _records_for(self, agent, records):
        return records

    def _visible(self, session):
        if session.researcher and (self.structure == "independent" or (self.structure == "token_team" and not self.shared)):
            visible = {}
            for key, entry in session.visible.items():
                own = [item for item in entry["submissions"] if item["agent"] == session.agent]
                if own:
                    visible[key] = {**entry, **own[0], "submissions": own, "max_abs_corr": None}
            return visible
        return session.visible

    def public_entry(self, entry, viewer):
        """A library entry as a teammate sees it: authors only as "you" or "teammate"."""
        mine = any(item["agent"] == viewer for item in entry["submissions"])
        builds_on = sorted({key for item in entry["submissions"] for key in item.get("builds_on", [])})
        return {"id": entry["id"], "name": entry["name"], "why": entry["why"][:300], "by": "you" if mine else "teammate",
                "round": entry["round"], "pnl_bps": entry["pnl_bps"], "se_bps": entry["se_bps"], "ic": entry["ic"],
                "max_abs_corr": entry.get("max_abs_corr"), "builds_on": builds_on,
                "in_team_best_set": entry["id"] in self._base_for(viewer)["factor_ids"]}

    def team_view(self, agent):
        """The fixed-size digest of the round-open snapshot given to every agent in a shared design:
        the team's best set, then the best other factors, then the most distinct ones."""
        snapshot, base = self._snapshot_for(agent), self._base_for(agent)
        best = [key for key in base["factor_ids"] if key in snapshot]
        rest = sorted((key for key in snapshot if key not in best), key=lambda key: (-snapshot[key]["pnl_bps"], key))
        top = (best + rest)[:DIGEST_TOP]
        distinct = sorted((key for key in snapshot if key not in top),
                          key=lambda key: (snapshot[key].get("max_abs_corr") or 0.0, key))[:DIGEST_DISTINCT]
        rows = []
        for position, key in enumerate(top + distinct):
            row = self.public_entry(snapshot[key], agent)
            if position < DIGEST_SOURCES:
                row["source"] = self.sources[key]
            rows.append(row)
        view = {"best_set": dict(base), "factors": rows}
        if self.has_board:
            view["board"] = self.public_posts(self._posts_for(agent, self.round_board), agent)[:DIGEST_POSTS]
        if self.ledgered:
            view["ledger"] = ledger.digest(self._records_for(agent, self.round_trials), agent)
        return view

    @staticmethod
    def public_posts(posts, viewer):
        """Board posts from closed rounds, newest round first, authors as "you" or "teammate"."""
        ordered = sorted(enumerate(posts), key=lambda pair: (-pair[1]["round"], pair[0]))
        return [{"round": post["round"], "kind": post.get("kind"), "text": post["text"],
                 "by": "you" if post["agent"] == viewer else "teammate"} for _, post in ordered]

    def set_team_base(self, ids, score):
        with self.lock:
            self.team_base = {"factor_ids": list(ids), "cv_pnl_bps": score and score["pnl_bps"],
                              "cv_se_bps": score and score["se_bps"]}
            self.log("team_base", round=self.round, **self.team_base)

    def _marginal(self, source, agent=None):
        """What a factor adds to the team's best set fixed at the round's start, with the standard
        error of the paired daily difference. Runs inside the submit job."""
        base_ids = self._base_for(agent)["factor_ids"]
        if not base_ids:
            return {}
        base_sources = [self.sources[key] for key in base_ids]
        if source in base_sources:
            return {"marginal": {"note": "already in the team's best set"}}
        if len(base_sources) >= 32:
            return {"marginal": {"note": "the team's best set already holds 32 factors"}}
        base = self.compute.evaluate(base_sources)
        joined = self.compute.evaluate(base_sources + [source])
        before = {day["date"]: day["pnl_bps"] for day in base["daily"]}
        diffs = [day["pnl_bps"] - before[day["date"]] for day in joined["daily"] if day["date"] in before]
        mean = sum(diffs) / len(diffs)
        se = (sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5 / len(diffs) ** 0.5 if len(diffs) > 1 else None
        return {"marginal": {"team_best_set_cv_pnl_bps": base["pnl_bps"], "with_this_factor_cv_pnl_bps": joined["pnl_bps"],
                             "marginal_bps": mean, "marginal_se_bps": se, "t": mean / se if se else None}}

    def _library(self, session, *, top=None, include_source=False):
        entries = []
        public = self.shared and (session.researcher or self.cards is not None or self.reviews is not None)
        if public:
            top = min(top or LIBRARY_CAP, LIBRARY_CAP)
        for key, entry in self._visible(session).items():
            show = self.public_entry(entry, session.agent) if public else dict(entry)
            if self.fix:
                show["deflated_bps"] = deflated(entry, self._attempts(session))
                if session.phase == "select":
                    show.pop("pnl_bps")
                    show.pop("se_bps")
            if include_source:
                show["source"] = self.sources[key]
            entries.append(show)
        rank = "deflated_bps" if self.fix else "pnl_bps"
        entries.sort(key=lambda entry: (-entry[rank], entry["id"]))
        return entries[:top] if top is not None else entries

    def brief(self, token, assignment=None):
        with self.lock:
            session = self.sessions[token]
            brief = {"agent": session.agent, "phase": session.phase, "round": session.round}
            if session.phase in {"plan", "review"}:
                brief["researchers"] = self.researchers
            if not session.researcher or self.structure not in {"independent", "token_team"}:
                brief["library"] = self._library(session, top=32)
                brief["board"] = session.board
            if assignment is not None:
                brief["assignment"] = assignment
            if session.researcher:
                # Earlier sessions of this agent in the same round: their submissions are not in
                # the round-start library yet, so list them here with any finished score.
                mine = []
                for job, info in self.pending:
                    if info["agent"] != session.agent:
                        continue
                    future = self.jobs[job][1]
                    entry = {"id": info["id"], "name": info["name"], "status": "pending"}
                    if future.done():
                        error = future.exception()
                        entry["status"] = "refused" if error else "scored"
                        if not error:
                            score = future.result()
                            entry.update({key: score.get(key) for key in ("pnl_bps", "ic")})
                            if self.fix:
                                entry["deflated_bps"] = deflated(score, self._attempts(session))
                    mine.append(entry)
                if mine:
                    brief["my_submissions_this_round"] = mine
            if session.phase in {"review", "select"} or self.fix:
                brief["ledger"] = session.ledger
            return brief

    def _enqueue(self, token, action, task):
        session = self.sessions[token]
        job_id = f"job-{len(self.jobs) + 1:06d}"
        actor = self._actor(session)
        queued = time.monotonic()

        def work():
            started = time.monotonic()
            self.log("job_started", job=job_id, action=action, queue_seconds=started - queued, **actor)
            try:
                result = task()
            except Exception as exc:
                self.log("job_failed", job=job_id, action=action, error=str(exc)[:400], **actor)
                raise
            self.log("job_finished", job=job_id, action=action, seconds=time.monotonic() - started, **actor)
            return result

        self.log("job_queued", job=job_id, action=action, outstanding=self.outstanding(), **actor)
        future = self.queue.submit(session.agent, work)
        self.jobs[job_id] = (token, future)
        self.job_agents[job_id] = session.agent
        return job_id

    def outstanding(self, agent=None):
        """Scoring jobs queued or running, for one agent or the whole trial."""
        return [job for job, (_, future) in self.jobs.items()
                if not future.done() and (agent is None or self.job_agents.get(job) == agent)]

    def _admit(self, session):
        if self.paused:
            raise ValueError(f"busy: scoring is paused ({self.paused}). Work on something else and retry in a "
                             "minute; this refusal is not counted as a try")
        if session.agent in self.blocked_agents:
            raise ValueError(f"busy: {self.blocked_agents[session.agent]}")
        mine = self.outstanding(session.agent)
        if len(mine) >= self.max_outstanding:
            raise ValueError(f"busy: you already have {len(mine)} scoring jobs queued or running ({', '.join(mine)}). "
                             "Wait for one with qr-evaluate --job JOB --wait before starting another; "
                             "this refusal is not counted as a try")
        if self.queue_cap is not None and len(self.outstanding()) >= self.queue_cap:
            raise ValueError("busy: the scoring queue is full. Retry in a minute; this refusal is not counted as a try")

    def _submit(self, token, data):
        session = self.sessions[token]
        if not session.researcher:
            raise ValueError("Only researchers can submit factors")
        source, name, why = data.get("source"), data.get("name"), data.get("why")
        if not all(isinstance(text, str) and 0 < len(text) <= limit
                   for text, limit in [(name, 100), (why, 4000)]):
            raise ValueError("Provide a factor name and rationale")
        scan(source)
        builds_on = data.get("builds_on") or []
        if not isinstance(builds_on, list) or len(builds_on) > 8 or not all(isinstance(i, str) for i in builds_on):
            raise ValueError("--builds-on takes up to 8 factor IDs")
        known = set(self._visible(session)) | {info["id"] for _, info in self.pending if info["agent"] == session.agent}
        if set(builds_on) - known:
            raise ValueError("--builds-on names a factor you cannot see")
        fields = {}
        if self.programmes:
            # An engineer works on one test of one of its cards; the limits are checked before the
            # submission is admitted and counted after it.
            card, test = self.cards.check_submission(session.agent, data.get("card"), data.get("test"))
            fields = {"hypothesis": card["hypothesis"], "family": card["family"], "card": card["id"], "test": test}
        elif self.cards is not None:
            # An engineer implements a card: the card's hypothesis and family go in the ledger.
            card = self.cards.check_card(session.agent, data.get("card"))
            fields = {"hypothesis": card["hypothesis"], "family": card["family"], "card": card["id"]}
        elif self.ledgered:
            fields["hypothesis"], fields["family"] = ledger.check_fields(data)
        self._admit(session)
        if self.programmes:
            self.cards.count_submission(fields["card"], fields["test"])
        key = factor_id(source)
        if key not in self.sources:
            atomic_bytes(self.directory / "factors" / f"{key}.py", source.encode())
            self.sources[key] = source
        self.submits += 1
        session.submissions += 1
        self._count(session, "submissions")
        prior = self._prior(session.agent, key)

        shared = self.shared
        # The novelty gate compares with the round-open library and the baseline only, never with
        # work from the current round, so whether a factor passes does not depend on timing.
        gate = [(entry["name"], "team", self.sources[k]) for k, entry in sorted(self._snapshot_for(session.agent).items())
                ] + [(n, "baseline", code) for n, code in self.reference.items()] if self.ledgered else None

        def score():
            if gate is not None:
                self._gate(source, gate)
            # A new dict: the evaluator's cached CV result is never changed.
            return {**self.compute.evaluate([source]), **self._similar(source, prior),
                    **(self._marginal(source, session.agent) if shared else {})}

        job = self._enqueue(token, "submit", score)
        submission = {"id": key, "name": name, "why": why, "agent": session.agent, "round": self.round,
                      "builds_on": sorted(set(builds_on)), **fields}
        self.pending.append((job, submission))
        self.log("submit", factor_id=key, job=job, name=name, why=why, **self._actor(session))
        return {"factor_id": key, "job": job}

    def _gate(self, source, gate):
        """Refuse a near-copy before it is scored (inside the job, not under the lock)."""
        values = self.evaluator.values(source)
        worst = max(((abs(factor_correlation(values, self.evaluator.values(code))), name, kind)
                     for name, kind, code in gate), default=None)
        if worst is not None and worst[0] > ledger.GATE_CORR:
            raise ledger.NearCopy(f"{ledger.NEAR_COPY_PREFIX}: |corr| {worst[0]:.2f} with {worst[2]} factor {worst[1]} "
                                  f"(limit {ledger.GATE_CORR}); counted as a try and recorded as failed")

    def _prior(self, agent, exclude=None):
        """Factors to compare a new one against: the agent's own (accepted in earlier rounds, with no
        job, and submitted this round, with their jobs) and, in a shared design, its teammates' from
        the round-open snapshot. Never a teammate's work from the current round."""
        if self.shared:
            earlier = [(key, entry["name"], None,
                        "own" if any(item["agent"] == agent for item in entry["submissions"]) else "teammate")
                       for key, entry in self._snapshot_for(agent).items() if key != exclude]
        else:
            earlier = [(entry["id"], entry["name"], None, "own") for entry in self.own_accepted(agent)
                       if entry["id"] != exclude]
        return earlier + [(info["id"], info["name"], self.jobs[job][1], "own") for job, info in self.pending
                          if info["agent"] == agent and info["id"] != exclude]

    def _similar(self, source, prior, values=None, positions=None):
        """Closest own earlier factors and baseline factors. Runs inside a job, not under the lock.

        `values` and `positions` give the new factor on a sample of days; the others, already
        computed on every day, are compared on the same days.
        """
        if not prior and not self.reference:
            return {}
        if values is None:
            values = self.evaluator.values(source)

        def other_values(code):
            full = self.evaluator.values(code)
            return full if positions is None else full[list(positions)]
        found, seen = [], set()
        for key, name, future, kind in prior:
            if key in seen or (future is not None and (not future.done() or future.exception() is not None)):
                continue
            seen.add(key)
            found.append({"id": key, "name": name, "kind": kind,
                          "corr": factor_correlation(values, other_values(self.sources[key]))})
        for name, other in self.reference.items():
            found.append({"id": factor_id(other), "name": name, "kind": "baseline",
                          "corr": factor_correlation(values, other_values(other))})
        if not found:
            return {}
        found.sort(key=lambda item: (-abs(item["corr"]), item["id"]))
        closest = found[0]
        result = {
            "max_abs_corr_seen": abs(closest["corr"]),
            "most_similar": [{**item, "corr": round(item["corr"], 3)} for item in found[:SIMILAR_SHOWN]
                             if abs(item["corr"]) >= SIMILAR_MIN],
        }
        if abs(closest["corr"]) >= NEAR_COPY:
            result["near_copy_of"] = closest["name"]
            result["note"] = (f"|corr| {abs(closest['corr']):.2f} with {closest['kind']} factor {closest['name']}: "
                              "a near-copy adds little to a set that already holds it")
        return result

    def _quick(self, token, data):
        """Fast screen of a factor: daily IC, rank IC and direct PnL with standard errors, no model."""
        session = self.sessions[token]
        if not session.researcher:
            raise ValueError("Only researchers can run quick checks")
        source, days = data.get("source"), data.get("days")
        if not isinstance(source, str):
            raise ValueError("Provide factor source")
        if days is not None and (type(days) is not int or days < 10):
            raise ValueError("days must be an integer of at least 10")
        scan(source)
        self._admit(session)
        key = factor_id(source)
        atomic_bytes(self.directory / "quick" / f"{key}.py", source.encode())
        self.quick_checks += 1
        self._count(session, "quick")
        prior = self._prior(session.agent)
        def check():
            quick = self.compute.quick(source, days)
            return {**quick["summary"], **self._similar(source, prior, quick["values"], quick["positions"])}

        job = self._enqueue(token, "quick", check)
        self.log("quick", factor_id=key, job=job, days=days, **self._actor(session))
        return {"factor_id": key, "job": job}

    @staticmethod
    def _ids(data, allowed):
        ids = data.get("ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 32 or not all(isinstance(i, str) for i in ids):
            raise ValueError("Provide a list of 1 to 32 factor IDs")
        if len(ids) != len(set(ids)) or set(ids) - allowed:
            raise ValueError("Factor set has duplicate or unavailable IDs")
        return ids

    def _evaluate(self, token, data):
        session = self.sessions[token]
        own = {info["id"]: self.jobs[job][1] for job, info in self.pending if info["agent"] == session.agent}
        ids = self._ids(data, set(self._visible(session)) | set(own))
        spec = data.get("folds")
        folds_for(self.evaluator.data, spec)
        self._admit(session)
        sources = [self.sources[key] for key in ids]
        self.evaluations += 1
        session.evaluations += 1
        self._count(session, "evaluations")
        attempts = self._attempts(session)

        def evaluate():
            submitted_scores = {key: own[key].result() for key in ids if key in own}
            if len(ids) == 1 and spec is None and ids[0] in submitted_scores:
                score = submitted_scores[ids[0]]
            else:
                score = self.compute.evaluate(sources, spec)
            public = {key: value for key, value in score.items() if key != "daily"}
            if self.fix:
                public["deflated_bps"] = deflated(score, attempts)
                public["attempts"] = attempts
                if session.phase == "select":
                    return {"deflated_bps": public["deflated_bps"], "attempts": attempts}
            return public

        job = self._enqueue(token, "evaluate", evaluate)
        self.log("evaluate", factor_ids=ids, folds=spec, job=job, attempts=attempts, **self._actor(session))
        return {"job": job}

    def _assignment(self, session, data):
        if session.phase not in {"plan", "review"}:
            raise ValueError("Assignments require a lead planning or review session")
        assignments = data.get("assignments")
        if not isinstance(assignments, dict) or set(assignments) != set(self.researchers) or not all(
            isinstance(text, str) and 0 < len(text.strip()) <= 4000 for text in assignments.values()
        ):
            raise ValueError("Assignments must map every researcher ID to a nonempty direction")
        self.record_assignments(assignments, source="lead")
        return {"accepted": True}

    def record_assignments(self, assignments, *, source):
        with self.lock:
            self.assigned = assignments
            write_json(self.directory / f"assignments-{self.round:02}.json", assignments)
            self.log("assign", round=self.round, source=source, assignments=assignments)

    def call(self, token, action, data):
        with self.lock:
            session = self.sessions.get(token)
            if session is None:
                self.log("denied", action=action, reason="Invalid or expired session")
                raise PermissionError("Invalid or expired session")
            try:
                return self._call(token, session, action, data)
            except (ValueError, PermissionError) as exc:
                self.log("rejected", action=action, reason=str(exc), **self._actor(session))
                raise

    def _call(self, token, session, action, data):
        # A token-team nomination never locks anything: an agent nominates early and replaces its
        # nomination whenever it finds a better set; the latest one counts.
        locked = self.structure == "solo" and self.selected is not None
        if locked and action in {"submit", "evaluate", "post"}:
            raise ValueError("The final set is locked")
        if action == "submit":
            return self._submit(token, data)
        if action == "evaluate":
            return self._evaluate(token, data)
        if action == "quick":
            return self._quick(token, data)
        if action == "job":
            job = self.jobs.get(data.get("job"))
            if job is None or job[0] != token:
                raise PermissionError("Job is unavailable to this session")
            future = job[1]
            if not future.done():
                return {"status": "pending", "trial_jobs_queued_or_running": len(self.outstanding())}
            try:
                result = future.result()
            except Exception as exc:
                return {"status": "failed", "error": str(exc)[:400]}
            if "daily" in result:
                if self.fix:
                    result = {**result, "deflated_bps": deflated(result, self._attempts(session))}
                result = {key: value for key, value in result.items() if key != "daily"}
            return {"status": "done", "result": result}
        if action == "library":
            top = data.get("top")
            if top is not None and (type(top) is not int or top < 1):
                raise ValueError("top must be a positive integer")
            entries = self._library(session, top=top, include_source=True)
            self.log("read", view="library", factor_ids=[entry["id"] for entry in entries], **self._actor(session))
            result = {"factors": entries}
            if self.fix:
                own = self._own(session)
                result["ledger"] = {
                    **session.ledger, "attempts": self._attempts(session),
                    "submissions": session.ledger["submissions"] + own["submissions"],
                    "evaluate_calls": session.ledger["evaluate_calls"] + own["evaluations"],
                }
            return result
        if action == "board":
            if self.structure == "token_team" and session.researcher:
                posts = (self.public_posts(self._posts_for(session.agent, session.board), session.agent)[:BOARD_CAP]
                         if self.has_board else [])
            else:
                posts = [] if session.researcher and self.structure == "independent" else session.board
            self.log("read", view="board", **self._actor(session))
            return {"posts": posts}
        if action == "post":
            text = data.get("text")
            board_team = self.has_board
            if not session.researcher or self.structure == "independent" or (
                    self.structure == "token_team" and not board_team):
                raise ValueError("The board is not part of this design")
            limit = POST_CHARS if board_team else 4000
            if not isinstance(text, str) or not 0 < len(text.strip()) <= limit:
                raise ValueError(f"Provide a board post of up to {limit} characters")
            post = {"agent": session.agent, "round": session.round, "text": text}
            if board_team:
                kind = data.get("kind")
                if kind not in POST_KINDS:
                    raise ValueError(f"A post needs --kind, one of {', '.join(POST_KINDS)}")
                mine = sum(item["agent"] == session.agent for item in self.pending_posts)
                if mine >= POSTS_PER_ROUND:
                    raise ValueError(f"At most {POSTS_PER_ROUND} posts per round")
                post["kind"] = kind
            self.pending_posts.append(post)
            self.log("post", **post)
            return {"accepted": True}
        if action == "ledger":
            if not self.ledgered:
                raise ValueError("The trial ledger is not part of this design")
            records = ledger.query(self._records_for(session.agent, self.round_trials if session.researcher
                                                     else self.trials), session.agent,
                                   family=data.get("family"), verdict_name=data.get("verdict"),
                                   text=data.get("query"), card=data.get("card"), top=data.get("top"))
            self.log("read", view="ledger", records=len(records), **self._actor(session))
            return {"records": records, "note": "Records of closed rounds only; every submission is here, "
                                                "accepted or refused, with the harness's verdict."}
        if action in {"propose", "reflect", "cards", "close"}:
            return self._cards(session, action, data)
        if action == "review":
            if self.reviews is None:
                raise ValueError("Reviews are not part of this design")
            if session.agent != REVIEWER or session.phase != "critique":
                raise ValueError("Only the reviewer reviews, between rounds")
            notes = self.reviews.review(self.round, data)
            self._act(session)
            for record in self.trials:
                if record["round"] == self.round and record["id"] in notes:
                    record["review"] = notes[record["id"]]
            self.log("review", round=self.round, reviews=notes, vetoed=sorted(k for k, n in notes.items() if n["vetoed"]))
            return {"accepted": True, "vetoed": sorted(k for k, n in notes.items() if n["vetoed"])}
        if action == "assign":
            return self._assignment(session, data)
        if action == "select":
            lead_pick = self.cards is not None and session.agent == "lead"
            if self.selected is not None and not lead_pick:
                raise ValueError("Each trial may select once")
            if self.structure in {"solo", "token_team"} and session.researcher:
                # A shared design may nominate teammates' factors from the snapshot too.
                available = set(self._visible(session)) if self.shared else {
                    entry["id"] for entry in self.own_accepted(session.agent)}
                for job, entry in self.pending:
                    future = self.jobs[job][1]
                    if entry["agent"] == session.agent and future.done() and future.exception() is None:
                        available.add(entry["id"])
            elif session.phase == "select":
                available = set(self.library)
            else:
                raise ValueError("Only the lead selection session may select")
            ids = self._ids(data, available)
            if lead_pick and self.programmes:
                # L5 v2: the team-union set is final; the lead's pick is kept beside it.
                replaced, self.lead_pick = self.lead_pick, ids
                self._act(session)
                self.log("lead_pick", factor_ids=ids, replaced=replaced, **self._actor(session))
                return {"accepted": True, "note": "Recorded as the lead's pick, scored beside the team's final set; "
                                                  "a later qr-select in this phase replaces it."}
            if lead_pick:
                replaced, self.selected = self.selected, ids
                self._act(session)
                self.log("select", factor_ids=ids, source="lead_pick", replaced=replaced, **self._actor(session))
                return {"accepted": True, "note": "This is the team's final set; a later qr-select in this phase "
                                                  "replaces it."}
            if self.structure == "token_team":
                replaced = self.nominations.get(session.agent)
                self.nominations[session.agent] = ids
                session.nominated = True
                self.log("nominate", factor_ids=ids, replaced=replaced, **self._actor(session))
            else:
                self.selected = ids
                self.log("select", factor_ids=ids, **self._actor(session))
            return {"accepted": True}
        if action == "budget":
            if session.token_budget is not None:
                return {
                    "token_budget": session.token_budget, "used_tokens": session.used_tokens,
                    "remaining_tokens": max(0, session.token_budget - session.used_tokens), "scope": "session",
                    "counting": f"input + output tokens; a cached input token counts {self.cached_weight:g}",
                    **({} if session.agent_budget is None else {
                        "agent_token_budget": session.agent_budget,
                        "agent_remaining_tokens": max(0, session.agent_budget - session.agent_used_before
                                                      - session.used_tokens),
                        "note": "This session ends at its own budget; you then continue in a fresh session "
                                "from NOTES.md until the agent budget is used.",
                    }),
                }
            remaining = None if session.budget is None else max(0, session.budget - session.observed_cost)
            return {"remaining_usd": remaining, "scope": "session"}
        raise ValueError("Unknown tool")

    def _cards(self, session, action, data):
        """L5 tools. qr-propose and qr-reflect: the lead, between rounds. qr-cards: anyone, its view.
        qr-close: an engineer, on a card assigned to it."""
        if self.cards is None:
            raise ValueError("Hypothesis cards are not part of this design")
        lead = session.agent == "lead"
        if action in {"propose", "reflect"}:
            if not lead or session.phase != "propose":
                raise ValueError("Only the lead proposes cards and reflects, between rounds")
            next_round = self.round + 1
            if action == "reflect":
                result = self.cards.reflect(next_round, data)
                self._act(session)
                self.log("reflection", **result)
                return {"accepted": True, "note": "A later qr-reflect in this phase replaces it."}
            result = self.cards.propose(next_round, data)
            self._act(session)
            self.log("cards_proposed", round=next_round, cards=self.cards.proposed)
            return result
        if action == "close":
            if lead or not session.researcher:
                raise ValueError("Only engineers close the cards assigned to them")
            result = self.cards.close(session.agent, data)
            if self.programmes:
                # Closing a test is work: the engineer's round goes on to the next test.
                self._act(session)
                test = int(data["test"])
                self.log("test_closed", card=data["card"], test=test,
                         **self.cards.closing[(data["card"], test)], **self._actor(session))
            else:
                self.log("card_closed", card=data["card"], **self.cards.closing[data["card"]], **self._actor(session))
            return result
        if lead:
            return self.cards.lead_view(self.round + 1)
        return {"cards": self.cards.assigned(session.agent)}

    def reviewer_brief(self):
        """What the reviewer sees after a round closes: its queue (code, hypothesis, scores,
        nearest factor), its earlier reviews, the ledger digest and the library's best factors."""
        with self.lock:
            records = {r["id"]: r for r in self.trials if r["round"] == self.round and r["status"] == "accepted"}
            queue = []
            for key in self.reviews.queues.get(self.round, []):
                item = ledger.public(records[key], REVIEWER)
                item["source"] = self.sources[key]
                queue.append(item)
            entries = sorted(self.library.values(), key=lambda entry: (-entry["pnl_bps"], entry["id"]))
            return {"phase": "critique", "round_reviewed": self.round, "queue": queue,
                    "veto_cap": VETO_CAP_FOR_BRIEF, "earlier_reviews": {
                        str(number): notes for number, notes in sorted(self.reviews.reviews.items())},
                    "vetoed_so_far": sorted(self.reviews.vetoed),
                    "library": {"factors": [self.public_entry(entry, REVIEWER) for entry in entries[:DIGEST_TOP]],
                                "accepted": len(self.library), "best_set": dict(self.team_base)},
                    "ledger": ledger.digest(self.trials, REVIEWER)}

    def lead_brief(self, phase):
        """What the lead sees between rounds: the closed library and ledger, its cards with their
        results, its reflections, and the board. Authors only as "teammate"."""
        with self.lock:
            entries = sorted(self.library.values(), key=lambda entry: (-entry["pnl_bps"], entry["id"]))
            rows = []
            for position, entry in enumerate(entries[:DIGEST_TOP]):
                row = self.public_entry(entry, "lead")
                if position < DIGEST_SOURCES:
                    row["source"] = self.sources[entry["id"]]
                rows.append(row)
            view = {"phase": phase, "library": {"factors": rows, "accepted": len(self.library),
                                                "best_set": dict(self.team_base)},
                    "ledger": ledger.digest(self.trials, "lead"),
                    "board": self.public_posts(self.board, "lead")[:DIGEST_POSTS],
                    **self.cards.lead_view(self.round + 1)}
            if self.programmes:
                # Where the team's best set already is, beside where the tests have gone.
                families = {}
                for key in self.team_base["factor_ids"]:
                    family = self.library[key].get("family") or "other"
                    families[family] = families.get(family, 0) + 1
                view["best_set_by_family"] = {family: families[family] for family in sorted(families)}
            return view

    def finish_round(self):
        if self.sessions or not self.round_open:
            raise RuntimeError("A round can close only after its sessions end")
        # Wait for evaluate jobs too. No work from this round can affect the next round's views.
        for _, future in self.jobs.values():
            error = future.exception()
            if error is not None and not isinstance(error, FactorError):
                raise RuntimeError("Evaluation infrastructure failed") from error
        changed = {}
        previous_values = {}
        records = []
        for job, info in sorted(self.pending, key=lambda pair: (pair[1]["agent"], pair[1]["id"], pair[1]["name"])):
            key = info["id"]
            future = self.jobs[job][1]
            # Every closed submission with its validation score or refusal, for the trajectory.
            self.log("submission_scored", factor_id=key, job=job, agent=info["agent"], round=self.round,
                     name=info["name"], **(
                         {"status": "refused", "reason": str(future.exception())[:300]} if future.exception()
                         else {"status": "scored", "score": compact_score(future.result())}))
            if future.exception():
                self.log("factor_refused", factor_id=key, agent=info["agent"], round=self.round)
                if self.ledgered:
                    records.append(ledger.record(info, error=future.exception()))
                continue
            if self.ledgered:
                records.append(ledger.record(info, score=future.result()))
            if key in self.library:
                entry = self.library[key]
                entry = {**entry, "submissions": [*entry["submissions"], info]}
            else:
                score = future.result()
                values = self.evaluator.values(self.sources[key])
                corr = 0.0
                for existing in self.library:
                    if existing not in previous_values:
                        previous_values[existing] = self.evaluator.values(self.sources[existing])
                    corr = max(corr, abs(factor_correlation(values, previous_values[existing])))
                previous_values[key] = values
                entry = {**info, **{k: score[k] for k in ("pnl_bps", "se_bps", "ic")},
                         "max_abs_corr": corr, "submissions": [info]}
            self.library[key] = entry
            changed[key] = entry
        posts = sorted(self.pending_posts, key=lambda post: (post["agent"], post["text"]))
        self.board.extend(posts)
        if self.ledgered:
            self._mark_round_duplicates(records)
        self.trials.extend(records)
        if records:
            self.log("ledger_records", round=self.round, records=records)
        if self.cards is not None:
            self.log("cards_closed", round=self.round, results=self.cards.close_round(self.round, records))
        if self.reviews is not None:
            self.log("review_queue", round=self.round, factor_ids=self.reviews.queue(self.round, records))
        self.log("round_closed", round=self.round, factors=list(changed.values()), posts=posts, **self.ledger())
        self.pending.clear()
        self.pending_posts.clear()
        self.round_open = False

    def _mark_round_duplicates(self, records):
        """The gate sees only the round-open library, so two near-copies submitted in the same round
        both pass it. At round close, in the fixed record order, an accepted record whose values
        correlate above the gate's limit with an earlier accepted one of the same round is marked
        `same_round_duplicate_of` and its verdict set to failed. Its factor stays in the library."""
        kept = []
        for entry in records:
            if entry["status"] != "accepted":
                continue
            values = self.evaluator.values(self.sources[entry["id"]])
            for other, other_values in kept:
                if abs(factor_correlation(values, other_values)) > ledger.GATE_CORR:
                    entry["same_round_duplicate_of"] = other
                    entry["verdict"] = "failed"
                    break
            else:
                kept.append((entry["id"], values))

    def finalize(self, diagnostic, pool=None):
        if self.cards is not None and self.selected is not None:
            pass                                   # the lead's pick; the program's set is logged beside it
        elif self.structure == "token_team":
            if not diagnostic:
                raise ValueError("The team did not contribute a valid factor")
            if self.cards is not None and not self.programmes:
                self.log("select_failure", fallback=diagnostic, reason="the lead picked no final set")
            self.selected = diagnostic
            self.log("select", factor_ids=self.selected, source="deterministic_cv")
        ids = self.selected if self.selected is not None else diagnostic
        if self.selected is None:
            self.log("select_failure", fallback=diagnostic)
        self.log("final_set", factor_ids=ids)
        state = replay(self.events.path)
        if state != {"library": self.library, "board": self.board, "final_set": ids}:
            raise RuntimeError("Trial audit failed to replay")
        write_json(self.directory / "library.json", self.library)
        write_json(self.directory / "board.json", self.board)
        write_json(self.directory / "final_set.json", {"factor_ids": ids})
        write_json(self.directory / "pool_diagnostic.json", {"factor_ids": diagnostic if pool is None else pool})
        return ids


@contextmanager
def serve(broker, port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 256 * 1024:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
                token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                response = broker.call(token, self.path.lstrip("/"), body)
                status = 200
            except (ValueError, TypeError) as exc:
                response, status = {"error": str(exc)}, 400
            except PermissionError as exc:
                response, status = {"error": str(exc)}, 403
            payload = json_bytes(response)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
