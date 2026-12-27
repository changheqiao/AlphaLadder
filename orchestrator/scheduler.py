"""Run one trial while the broker owns all agent-facing state."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from importlib.resources import files
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Condition

from analysis.pool_diagnostic import POOL_CAP, select_pool, team_pool
from orchestrator.adapter import ADMISSION_FAILURES, DispatchError, SessionResult, SessionSpec
from orchestrator.audit import inspect
from orchestrator.lead_team import LEAD_SESSIONS_PER_PHASE
from orchestrator.lead_team_v2 import SELECT_TOKENS
from orchestrator.review_team import REVIEWER, REVIEWER_SESSIONS_PER_PHASE
from orchestrator.broker import LEAD_DESIGNS, Broker, serve
from orchestrator.budget import allocate, micros
from orchestrator import trajectory
from orchestrator.claude_session import MIN_SESSION_USD
from orchestrator.directions import DIVISIONS, assign as assign_directions, research_seed
from orchestrator.tools import install_tools, post
from orchestrator.watchdog import HOST_PRESSURE, HostPressure, Watchdog
from baselines.factors import EXAMPLE, TEN_FACTORS
from qrbase.artifacts import write_json


@dataclass(frozen=True)
class Trial:
    structure: str = "lead"
    n: int = 1
    seed: int = 0
    rounds: int = 2
    researcher_budget: float = 0.6
    lead_manage_budget: float = 0.5
    lead_select_budget: float = 0.25
    workers: int = 2
    fix: bool = False
    matched_n: int | None = None
    researcher_model: str = "claude-sonnet-5-5"
    lead_model: str = "claude-opus-5-5"
    division: str = "random_direction"

    def __post_init__(self):
        if self.structure not in {"lead", "independent", "shared", "solo", "token_team"} or min(
            self.n, self.rounds, self.workers
        ) < 1:
            raise ValueError("Invalid trial structure, researcher count, round count or worker count")
        if self.structure == "solo" and (self.n != 1 or self.rounds != 1 or self.fix):
            raise ValueError("A solo trial uses one agent, one round and the fixed evaluation")
        if self.structure == "token_team" and self.fix:
            raise ValueError("A token team trial uses the fixed evaluation")
        if self.division not in DIVISIONS:
            raise ValueError(f"Unknown division {self.division!r}")
        budgets = (self.researcher_budget, self.lead_manage_budget, self.lead_select_budget)
        if any(not math.isfinite(value) or value < 0 for value in budgets):
            raise ValueError("All session budgets must be finite and nonnegative")
        if self.matched_n is not None and (self.n != 1 or self.structure != "lead" or self.matched_n < 2):
            raise ValueError("Matched trials have one researcher, structure=lead and matched_n >= 2")

    @property
    def spend_limit(self):
        if self.structure in {"solo", "token_team"}:
            return None
        return (self.n * self.researcher_budget * (self.matched_n or 1) +
                (self.lead_manage_budget if self.structure == "lead" else 0) + self.lead_select_budget)


# Token teams: when a session ends on its own with budget left, the same agent continues in a
# fresh session with the same workdir, until its token budget is used, a session does no tool
# work, or this many sessions have run. Large budgets (a fixed total split over few agents) are
# then really spent, which the compute-matched comparison needs.
# A session cap (`session_tokens`) also ends a session early on purpose, so that its context stays
# short; the agent then continues from its notes in a fresh session.
MAX_TOKEN_SESSIONS = 100
CONTINUE_MIN_TOKENS = 250_000


def infrastructure_events(path):
    """What the machine did to a trial: busy refusals, guard kills and paused time. A cell where
    these are large ran under different conditions and is flagged in the analysis."""
    from datetime import datetime
    from orchestrator.events import read_events
    busy = kills = 0
    pause, started, stamp = 0.0, None, None
    for event in read_events(path):
        stamp = event["time"]
        if event["type"] == "rejected" and str(event.get("reason", "")).startswith("busy"):
            busy += 1
        elif event["type"] == "guard_hit" and str(event.get("kind", "")).endswith("_kill"):
            kills += 1
        elif event["type"] == "host_pause":
            started = event["time"]
        elif event["type"] == "host_resume" and started is not None:
            pause += event.get("pause_seconds", 0)
            started = None
    if started is not None and stamp is not None:
        pause += (datetime.fromisoformat(stamp) - datetime.fromisoformat(started)).total_seconds()
    return {"busy_refusals": busy, "guard_kills": kills, "pause_seconds": round(pause, 1)}


# A session that hit the wall clock after doing tool work ended a round validly; only a timed-out
# session that did nothing marks a failure.
TIMEOUT_WITH_WORK = "timeout_with_work"
GOOD_STATUSES = {"ok", "token_budget", TIMEOUT_WITH_WORK}


def collaboration_stats(broker):
    """Whether collaboration happened: factors that name another agent's factor in --builds-on,
    the share of the final set by teammates' authorship, and board posts by kind."""
    authors = {key: {item["agent"] for item in entry["submissions"]} for key, entry in broker.library.items()}
    own_builds = cross_builds = 0
    for entry in broker.library.values():
        for item in entry["submissions"]:
            for parent in item.get("builds_on", []):
                if item["agent"] in authors.get(parent, set()):
                    own_builds += 1
                elif parent in authors:
                    cross_builds += 1
    posts = {}
    for message in broker.board:
        kind = message.get("kind") or "note"
        posts[kind] = posts.get(kind, 0) + 1
    stats = {"visibility": broker.visibility, "builds_on_own": own_builds, "builds_on_teammate": cross_builds,
             "board_posts": posts, "accepted_factors": len(broker.library)}
    if broker.cards is not None:
        stats["lead_team"] = broker.cards.stats()
    if broker.reviews is not None:
        stats["review_team"] = broker.reviews.stats()
    if getattr(broker, "rules", None) is not None:
        stats["org"] = broker.org_stats()
    if broker.ledgered:
        records = broker.trials
        stats["ledger"] = {
            "records": len(records),
            "by_verdict": {name: sum(r["verdict"] == name for r in records) for name in ("supported", "failed")},
            "refused_near_copy": sum(r["status"] == "refused_near_copy" for r in records),
            "same_round_duplicates": sum("same_round_duplicate_of" in r for r in records),
            "by_family": {family: sum(r["family"] == family for r in records) for family in sorted(
                {r["family"] for r in records})},
        }
    return stats


# Prompt files appended to the shared researcher prompt for designs above L2. Earlier designs get
# none, so their prompt (and prompt_sha256, part of the variation id) is unchanged.
PROMPT_ADDENDA = {"shared_ledger": ("addendum_ledger.md",),
                  "review_team": ("addendum_ledger.md", "addendum_review.md"),
                  "shared_ledger_reading": ("addendum_ledger.md", "addendum_reading.md")}
# The researcher prompt by design: L5 engineers get their own role prompt instead of token_team.md.
PROMPT_BASE = {"lead_team": "lead_team_engineer.md", "lead_team_v2": "lead_team_v2_engineer.md"}
LEAD_PROMPT = "lead_team_lead.md"
LEAD_PROMPTS = {"lead_team": LEAD_PROMPT, "lead_team_v2": "lead_team_v2_lead.md"}
REVIEWER_PROMPT = "review_team_reviewer.md"


def charged_tokens(tokens):
    """Tokens charged against the budget; plain input + output for adapters without a weight."""
    return tokens.get("charged_tokens", tokens.get("total_tokens", 0))

# A researcher keeps opening fresh sessions inside a round until its round budget is spent,
# a session does no tool work, or this many sessions have run. Budgets are then real spend.
MAX_RESEARCH_SESSIONS = 6

# How a token team's final set is chosen. Both end with the same fixed greedy CV step.
SELECTIONS = {
    # v2 and v2.1: the union of agents' nominations (an agent's best single factor if it nominated
    # nothing). Work an agent never nominated is lost.
    "nominations": "agent nominations, best single CV fallback, then fixed greedy CV",
    # v3: every accepted factor of the team, nominated ones first, near-copies dropped, capped.
    "team_union": "team union of accepted factors (nominations first, |corr| > 0.9 near-copies dropped, "
                  "capped by single-factor CV), then fixed greedy CV",
}

DEFAULT_DIRECTIONS = (
    "Intraday price trends across multiple windows", "Intraday reversal and range position",
    "Volume, liquidity and their changes", "Sector-relative intraday returns",
    "Volatility and dispersion", "Prior-session returns and gap behavior",
    "Size and price interactions", "Cross-sectional normalization",
)


# The per-session workdir copy is for reading afterwards (notes, scripts, factor files); nothing in
# the harness or the agents reads it. Agents' data dumps (panels, arrays, pickles) once grew one
# experiment's run directory to 47 GB, and every continuation session copies the workdir again, so
# files above this size are listed in `skipped_files.json` instead of copied.
ARCHIVE_MAX_FILE_BYTES = 1 << 20


def archive_workdir(source, destination, max_bytes=ARCHIVE_MAX_FILE_BYTES):
    source = Path(source)
    skipped = []

    def ignore(directory, names):
        left_out = set()
        for name in names:
            path = Path(directory) / name
            if name in {"__pycache__", ".tmp"}:
                left_out.add(name)
            elif path.is_file() and not path.is_symlink() and path.stat().st_size > max_bytes:
                left_out.add(name)
                skipped.append({"path": str(path.relative_to(source)), "bytes": path.stat().st_size})
        return left_out

    shutil.copytree(source, destination, symlinks=True, ignore=ignore)
    if skipped:
        write_json(destination / "skipped_files.json",
                   {"max_file_bytes": max_bytes, "files": sorted(skipped, key=lambda item: item["path"])})
    return skipped


class Scheduler:
    def __init__(self, config, evaluator, adapter, directory, *, jobs=None, http=False, token_budget=None,
                 protected_paths=(), cached_weight=1.0, session_tokens=None, selection="team_union",
                 pool_cap=POOL_CAP, max_outstanding=2, queue_cap=None, limits=None, visibility="isolated",
                 reading=None, seat_models=None, resource_trace=False):
        self.config, self.evaluator, self.adapter = config, evaluator, adapter
        self.seat_models = seat_models   # a mixed team: {agent: model}, recorded with the trial; the adapter applies it
        self.directory = Path(directory).resolve()
        self.jobs = jobs or config.n
        self.http = http or adapter.paid
        # L5: n counts seats, one lead and n - 1 engineers; the engineers are the broker's researchers.
        self.lead_team = config.structure == "token_team" and visibility in LEAD_DESIGNS
        # L5 v2: the lead's phase is capped and ends on valid output, and what it leaves goes to the
        # engineers of the round it opens (`bonus` holds each seat's change against the equal share).
        self.lead_v2 = config.structure == "token_team" and visibility == "lead_team_v2"
        # The reading control: an L3 team whose every researcher has the reading pack.
        self.reading_all = config.structure == "token_team" and visibility == "shared_ledger_reading"
        self.bonus = {}
        self.review_team = config.structure == "token_team" and visibility == "review_team"
        if (self.lead_team or self.review_team) and (config.n < 2 or config.rounds < 2):
            raise ValueError("A lead or review team needs at least two seats and two rounds")
        # L4 and L5: one of the n seats is the reviewer or the lead; the rest are researchers.
        seat = self.lead_team or self.review_team
        self.researchers = tuple(f"r{i:02}" for i in range(1, config.n + (0 if seat else 1)))
        self.reading = Path(reading) if reading is not None else None
        if (self.lead_team or self.reading_all) and (self.reading is None or not self.reading.is_dir()):
            raise ValueError("A lead team needs its reading list: a directory of papers and notes (--reading)")
        self.session_counts = {}
        self.workdirs = {}
        self.tools_dir = None
        self.baseline = None
        self.token_budget = token_budget
        self.protected_paths = tuple(protected_paths)
        self.cached_weight = cached_weight
        self.session_tokens = session_tokens
        if selection not in SELECTIONS:
            raise ValueError(f"Unknown selection rule {selection!r}; choose from {tuple(SELECTIONS)}")
        self.selection, self.pool_cap = selection, pool_cap
        self.max_outstanding, self.queue_cap = max_outstanding, queue_cap
        self.visibility = visibility
        self.limits = limits          # watchdog.Limits; None runs without the resource guard
        self.resource_trace = resource_trace
        if resource_trace and limits is None:
            raise ValueError("Resource tracing requires the watchdog")
        self.watchdog = None
        if not 0 < cached_weight <= 1:
            raise ValueError("The cached-input weight must be in (0, 1]")
        if session_tokens is not None and (type(session_tokens) is not int or session_tokens < CONTINUE_MIN_TOKENS):
            raise ValueError(f"A session cap must be an integer of at least {CONTINUE_MIN_TOKENS} tokens")
        if config.structure == "token_team" and (type(token_budget) is not int or token_budget < 1):
            raise ValueError("Token teams require a positive token budget per agent")
        if config.spend_limit is not None:
            self.research_caps = allocate(config.researcher_budget * (config.matched_n or 1), config.rounds)
            self.lead_caps = allocate(config.lead_manage_budget, config.rounds)
            self.select_cap = allocate(config.lead_select_budget, 1)[0]
        if adapter.paid and config.spend_limit is not None:
            caps = [*self.research_caps, self.select_cap]
            if config.structure == "lead":
                caps.extend(self.lead_caps)
            if min(caps) < MIN_SESSION_USD:
                raise ValueError(f"Configured budget is below the {MIN_SESSION_USD:.2f} USD session minimum")
        if adapter.paid and evaluator.market.stores[0].split != "development":
            raise ValueError("Paid sessions require the frozen development store")

    def _session(self, broker, endpoint, phase, agent, budget, assignment=None, *, on_response=None,
                 token_budget=None, soft_budget=None, continuation=None, agent_used=0, round_context=None):
        # One researcher per ID runs per round. The lead's retries are sequential.
        key = (broker.round, phase, agent)
        number = self.session_counts.get(key, 0) + 1
        self.session_counts[key] = number
        root = self.directory / "sessions" / f"{broker.round:02}-{agent}-{phase}-{number}"
        root.mkdir(parents=True)
        workdir = self._workdir(agent)
        transcript = root / "transcript.jsonl"
        # `session_tokens` is the hard limit (what the agent has left in total); `soft` is this
        # session's own target (the rest of the round, or the session cap). The meter stops a session
        # at its target; only the hard limit keeps a reserve for the last response.
        session_tokens = token_budget if token_budget is not None else self.token_budget
        soft = soft_budget if soft_budget is not None else session_tokens
        capped = self.config.structure == "token_team" and (self.session_tokens is not None or self.config.rounds > 1)
        if self.watchdog is not None:
            self.watchdog.wait_until_resumed(agent)
        token = broker.open_session(agent, phase, budget, token_budget=soft,
                                    agent_budget=self._budget(agent) if capped else None, agent_used_before=agent_used,
                                    label=root.name)
        result = SessionResult(transcript, status="failed", estimated=self.adapter.paid)
        store = self.evaluator.market.stores[0].root
        try:
            brief = {**broker.brief(token, assignment), "seed": self.config.seed,
                     "session_in_round": number, "budget_usd": budget, "baseline": self.baseline}
            name = "researcher" if phase == "research" else f"lead_{phase}"
            seat_brief = self._seat_brief(broker, agent, phase)
            if seat_brief is not None:
                # A seat with a brief of its own (a manager of an organization template).
                brief = {**seat_brief, "token_budget": self._budget(agent) - agent_used if "rolling" in seat_brief
                         else session_tokens, "session_token_budget": soft,
                         "baseline": self.baseline, "round": round_context}
                if continuation is not None:
                    brief["continuation"] = continuation
                name = "org_manager"
            elif self.config.structure == "solo":
                brief["solo"] = True
                name = "solo"
            elif self.review_team and agent == REVIEWER:
                brief = {**broker.reviewer_brief(), "token_budget": session_tokens, "session_token_budget": soft,
                         "baseline": self.baseline, "round": round_context}
                if continuation is not None:
                    brief["continuation"] = continuation
                name = REVIEWER_PROMPT.removesuffix(".md")
            elif self.lead_team and agent == "lead":
                brief = {**broker.lead_brief(phase), "token_budget": session_tokens, "session_token_budget": soft,
                         "baseline": self.baseline, "round": round_context,
                         "reading": sorted(str(path.relative_to(workdir)) for path in (workdir / "reading").rglob("*")
                                           if path.is_file())}
                if continuation is not None:
                    brief["continuation"] = continuation
                name = LEAD_PROMPTS[self.visibility].removesuffix(".md")
            elif self.config.structure == "token_team":
                # The brief is the same for every team size: no agent number, no team size, no
                # replicate seed. Only the direction and the agent's own research seed differ.
                key, text = assignment or (None, None)
                # `token_budget` is what the agent has left in total. Under a session cap the
                # session's own allowance is given separately, so the agent plans for its whole budget.
                brief = {"direction": text, "research_seed": research_seed(self.config.seed, agent),
                         "token_budget": session_tokens, "baseline": self.baseline}
                if capped:
                    brief["session_token_budget"] = soft
                if round_context is not None:
                    brief["round"] = round_context
                if broker.shared:
                    brief["team"] = broker.team_view(agent)
                if broker.cards is not None:
                    brief.pop("direction")
                    brief["cards"] = broker.cards.assigned(agent)
                if self.reading_all:
                    brief["reading"] = sorted(str(path.relative_to(workdir))
                                              for path in (workdir / "reading").rglob("*") if path.is_file())
                if continuation is not None:
                    brief["continuation"] = continuation
                name = PROMPT_BASE.get(self.visibility, "token_team.md").removesuffix(".md")
                brief.update(self._brief_extra(broker, agent))
            if "adaptive" in brief:
                # Only the meter sees the hard ceiling, which includes a response reserve.
                target, brief["token_budget"] = broker.work_balance(agent, agent_used)
                if continuation is not None:
                    brief["continuation"] = {**continuation, "token_budget_total": target,
                                             "tokens_used_before": target - brief["token_budget"]}
            prompt_file = files("orchestrator") / "prompts" / f"{name}.md"
            write_json(root / "brief.json", brief)
            addenda = (PROMPT_ADDENDA.get(self.visibility, ())
                       if self.config.structure == "token_team" and agent not in {"lead", REVIEWER} else ())
            text = self._prompt_text(agent, phase)
            if text is None:
                text = prompt_file.read_text() + "".join(
                    "\n\n" + (files("orchestrator") / "prompts" / extra).read_text() for extra in addenda)
            prompt = text + "\n\n" + json.dumps(brief, ensure_ascii=False)
            # The exact input the model received, kept for the trajectory (brief.json holds only the brief).
            (root / "prompt.txt").write_text(prompt)
            model = (self.config.lead_model if agent == "lead" and seat_brief is None
                     else self.config.researcher_model)
            protected_paths = self.protected_paths
            if self.config.structure == "token_team":
                protected_paths += tuple(path.parent for owner, path in self.workdirs.items() if owner != agent)

            def report_tokens(usage):
                broker.update_tokens(token, usage)
                if on_response is not None and usage["total_tokens"] > 0:
                    on_response()

            watchdog = self.watchdog
            session = SessionSpec(
                agent, phase, broker.round, model, brief, prompt, workdir, transcript,
                budget, token, endpoint, store, lambda cost: broker.update_usage(token, cost), self.tools_dir,
                session_tokens, report_tokens, protected_paths, self.cached_weight,
                None if watchdog is None else (lambda pid: watchdog.register(agent, pid, workdir)), soft,
            )
            def request(action, data):
                if endpoint:
                    return post(endpoint, token, action, data)
                return broker.call(token, action, data)

            result = self.adapter.run(session, request)
        finally:
            if self.watchdog is not None:
                self.watchdog.unregister(agent)
            broker.close_session(token, result)
            # Keep a copy of the workdir with the trial; the live workdir stays outside it.
            archive_workdir(workdir, root / "work")
        audit = inspect(transcript, workdir, store, self.tools_dir)
        broker.log("transcript_audit", agent=agent, round=broker.round, phase=phase, **audit)
        if budget is not None and result.cost_usd > budget + 1e-8:
            broker.log("budget_overrun", agent=agent, round=broker.round, phase=phase,
                       spent_usd=result.cost_usd, budget_usd=budget)
        if self.adapter.paid and self.config.structure != "token_team" and result.status not in {"ok", "budget", "timeout"}:
            raise DispatchError(f"{agent} {phase} session failed ({result.status}). See {transcript}")
        return result

    # Hooks for a team run from an organization template (orchestrator/org/scheduler.py).
    def _seat_brief(self, broker, agent, phase):
        """A brief for a seat that is neither a researcher, a lead nor a reviewer; None otherwise."""
        return None

    def _brief_extra(self, broker, agent):
        """Fields added to a token-team researcher's brief."""
        return {}

    def _prompt_text(self, agent, phase=None):
        """A seat's whole prompt, when it does not come from the design's prompt files."""
        return None

    def _meta(self):
        """Fields added to `trial.json`."""
        return {}

    def _role(self, agent):
        return ("lead" if agent == "lead" else "engineer") if self.lead_team else (
            REVIEWER if agent == REVIEWER else "researcher")

    def _make_broker(self):
        return Broker(self.directory, self.evaluator, structure=self.config.structure,
                      researchers=self.researchers, fix=self.config.fix, workers=self.config.workers,
                      cached_weight=self.cached_weight,
                      reference=TEN_FACTORS if self.config.structure == "token_team" else None,
                      max_outstanding=self.max_outstanding, queue_cap=self.queue_cap,
                      visibility=self.visibility if self.config.structure == "token_team" else "isolated",
                      card_seed=self.config.seed, reading=self._reading_index())

    def _workdir(self, agent):
        """One workdir per agent for the whole trial, outside the trial directory, so that a
        relative path can never reach the event log, factor sources or another agent's files."""
        if agent not in self.workdirs:
            parent = Path(tempfile.mkdtemp(prefix="qr-"))
            if parent.resolve().is_relative_to("/private/tmp"):
                shutil.rmtree(parent, ignore_errors=True)
                raise DispatchError("Agent workdirs would sit under /tmp, which agent sessions may not write; "
                                    "set TMPDIR to a per-user directory (macOS sets one by default)")
            workdir = parent / "work"
            workdir.mkdir()
            (workdir / "TASK.md").write_text((files("orchestrator") / "prompts" / "TASK.md").read_text())
            if agent != "lead":
                (workdir / "example_factor.py").write_text(EXAMPLE)
                if self.reading_all:
                    shutil.copytree(self.reading, workdir / "reading")
            elif self.lead_team:
                shutil.copytree(self.reading, workdir / "reading")
            # Every agent in every arm gets the same baseline to beat.
            (workdir / "baseline_factors").mkdir()
            for name, source in TEN_FACTORS.items():
                (workdir / "baseline_factors" / f"{name}.py").write_text(source)
            self.workdirs[agent] = workdir
        return self.workdirs[agent]

    def _research(self, broker, endpoint, agent, cap, assignment):
        spent, sessions = 0, 0
        cap_micros = micros(cap)
        while True:
            remaining = allocate(max(0, cap_micros - spent) / 1e6, 1)[0]
            if sessions and (not self.adapter.paid or sessions >= MAX_RESEARCH_SESSIONS
                             or remaining < MIN_SESSION_USD):
                break
            before = broker.activity(agent)
            result = self._session(broker, endpoint, "research", agent, remaining if sessions else cap, assignment)
            spent += micros(result.cost_usd)
            sessions += 1
            if broker.activity(agent) == before:
                broker.log("research_idle", agent=agent, round=broker.round, sessions=sessions)
                break
        broker.log("research_done", agent=agent, round=broker.round, sessions=sessions,
                   spent_usd=spent / 1e6, cap_usd=cap)

    def _assign(self, broker, endpoint):
        phase = "plan" if broker.round == 0 else "review"
        broker.assigned = None
        remaining = self.lead_caps[broker.round]
        for attempt in range(2):
            if self.adapter.paid and remaining < MIN_SESSION_USD:
                break
            result = self._session(broker, endpoint, phase, "lead", remaining)
            if broker.assigned is not None:
                return broker.assigned
            remaining = allocate(max(0, micros(remaining) - micros(result.cost_usd)) / 1e6, 1)[0]
        assignments = {
            agent: DEFAULT_DIRECTIONS[(self.config.seed + broker.round + i) % len(DEFAULT_DIRECTIONS)]
            for i, agent in enumerate(self.researchers)
        }
        broker.log("lead_failure", round=broker.round, phase=phase)
        broker.record_assignments(assignments, source="fallback")
        return assignments

    def run(self, *, budget_book=None):
        if self.config.spend_limit is None:
            budget_book = None
        elif self.adapter.paid and budget_book is None:
            raise ValueError("Paid trials require a shared budget book")
        with tempfile.TemporaryDirectory(prefix="qr-tools-") as directory:
            self.tools_dir = Path(directory)
            install_tools(self.tools_dir)
            broker = self._make_broker()
            try:
                if budget_book:
                    budget_book.reserve(str(self.directory), self.config.spend_limit)
                try:
                    if self.limits is None:
                        return self._run(broker)
                    with Watchdog(broker, self.limits, resource_trace=self.resource_trace) as self.watchdog:
                        broker.log("watchdog_started", **self.limits.as_dict())
                        return self._run(broker)
                except BaseException as exc:
                    broker.log("trial_failed", error=f"{type(exc).__name__}: {exc}"[:500])
                    raise
                finally:
                    if budget_book:
                        budget_book.settle(str(self.directory), broker.spent)
            finally:
                broker.close()
                for workdir in self.workdirs.values():
                    shutil.rmtree(workdir.parent, ignore_errors=True)
                # Finished and failed trials both get a trajectory; a killed one is rebuilt with qr-trajectory.
                try:
                    trajectory.build(self.directory)
                except Exception as exc:   # never mask the trial's own outcome
                    print(f"qr trajectory: could not build for {self.directory}: {exc}", file=sys.stderr)

    def _run(self, broker):
        config = self.config
        meta = {
            **asdict(config), "data_id": self.evaluator.market.id, "model_id": self.evaluator.model.id,
            "adapter": type(self.adapter).__name__, "start": self.evaluator.market.dates[0],
            "end": self.evaluator.market.dates[-1],
        }
        if config.spend_limit is None:
            meta.update(researcher_budget=None, lead_manage_budget=None, lead_select_budget=None, lead_model=None)
        if self.token_budget is not None:
            meta.update(token_budget_per_agent=self.token_budget, cached_input_weight=self.cached_weight,
                        session_token_cap=self.session_tokens)
        if self.seat_models:
            meta["seat_models"] = self.seat_models
        meta["visibility"] = self.visibility if config.structure == "token_team" else "isolated"
        meta.update(self._meta())
        meta["code"] = trajectory.code_identity()
        write_json(self.directory / "trial.json", meta)
        broker.log("trial_started", **meta)
        # The ten-factor baseline's development CV, computed by the harness (not an agent try).
        score = self.evaluator.evaluate(list(TEN_FACTORS.values()))
        self.baseline = {
            "factors": "baseline_factors/ (ten files)",
            "cv_pnl_bps": score["pnl_bps"], "cv_se_bps": score["se_bps"], "cv_ic": score["ic"],
        }
        broker.log("baseline_scored", **self.baseline)
        solo_result = None
        team = None
        with serve(broker) if self.http else nullcontext() as endpoint:
            if config.structure == "solo":
                broker.open_round(1)
                solo_result = self._session(broker, endpoint, "research", self.researchers[0], None)
                broker.finish_round()
                if solo_result.status != "ok" or broker.selected is None:
                    raise DispatchError("Solo trial ended without a completed session and valid final set")
            elif config.structure == "token_team":
                team = self._run_token_team(broker, endpoint)
            else:
                self._run_rounds(broker, endpoint)
        sources = {key: broker.sources[key] for key in broker.library}
        selection_record = None
        lead_pick = broker.selected if self.lead_team else None
        if team is None:
            diagnostic = select_pool(self.evaluator, sources)
        else:
            many = broker.compute.evaluate_many
            nominated = sorted({key for agent in team.values() for key in agent["factor_ids"]})
            nomination_set = select_pool(self.evaluator, {key: sources[key] for key in nominated},
                                         evaluate_many=many)
            selection_record = {"rule": self.selection, "nominated": nominated, "nomination_greedy": {
                "factor_ids": nomination_set,
                "cv_pnl_bps": (self.evaluator.evaluate([sources[key] for key in nomination_set])["pnl_bps"]
                               if nomination_set else None),
            }}
            if self.selection == "nominations":
                diagnostic = nomination_set
            else:
                eligible = self._eligible(broker)
                pool, record = team_pool(self.evaluator, eligible, sources, set(nominated) & set(eligible),
                                         cap=self.pool_cap)
                diagnostic = select_pool(self.evaluator, {key: sources[key] for key in pool}, evaluate_many=many)
                selection_record["team_pool"] = record
                if self.review_team:
                    # The same rule without the vetoes: the reviewer's effect, scored on the OOS as the pool set.
                    pool, _ = team_pool(self.evaluator, broker.library, sources, set(nominated), cap=self.pool_cap)
                    without = select_pool(self.evaluator, {key: sources[key] for key in pool}, evaluate_many=many)
                    selection_record["vetoed"] = sorted(broker.reviews.vetoed)
                    selection_record["without_vetoes"] = {
                        "factor_ids": without,
                        "cv_pnl_bps": self.evaluator.evaluate([sources[key] for key in without])["pnl_bps"]
                        if without else None}
                if getattr(broker, "gate", None) is not None:
                    # The same rule over everything the program scored: the gate's effect, kept as the pool set.
                    pool, _ = team_pool(self.evaluator, broker.library, sources, set(nominated), cap=self.pool_cap)
                    without = select_pool(self.evaluator, {key: sources[key] for key in pool}, evaluate_many=many)
                    selection_record["without_gate"] = {
                        "factor_ids": without,
                        "cv_pnl_bps": self.evaluator.evaluate([sources[key] for key in without])["pnl_bps"]
                        if without else None}
            if self.lead_v2:
                # The team-union set is final, as in L3; the lead's pick is kept and scored beside it.
                pick = broker.lead_pick
                selection_record["lead_pick"] = None if pick is None else {
                    "factor_ids": pick, "cv_pnl_bps": self.evaluator.evaluate([sources[key] for key in pick])["pnl_bps"]}
            elif self.lead_team:
                # The lead's pick is the final set; the program's team-union set is kept beside it.
                selection_record["rule"] = "lead_pick"
                selection_record["team_union"] = {
                    "factor_ids": diagnostic,
                    "cv_pnl_bps": self.evaluator.evaluate([sources[key] for key in diagnostic])["pnl_bps"]
                    if diagnostic else None}
                selection_record["lead_pick"] = lead_pick
            write_json(self.directory / "selection.json", {**selection_record, "final_set": lead_pick or diagnostic})
            broker.log("selection_built", **selection_record, final_set=diagnostic)
        pool_set = ((selection_record or {}).get("without_vetoes", {}).get("factor_ids") if self.review_team
                    else (broker.lead_pick if self.lead_v2 else
                          (selection_record or {}).get("without_gate", {}).get("factor_ids")))
        final_set = broker.finalize(diagnostic, pool=pool_set)
        cv_score = self.evaluator.evaluate([sources[key] for key in final_set])
        result = {
            **meta, **broker.ledger(), "spent_usd": broker.spent, "final_set": final_set, "cv": cv_score,
            "select_failure": broker.selected is None,
        }
        if solo_result is not None:
            tokens = solo_result.tokens
            result["token_usage"] = {
                **tokens, "total_tokens": tokens.get("input_tokens", 0) + tokens.get("output_tokens", 0),
            }
            result["baseline"] = self.baseline
        if team is not None:
            result["agents"] = team
            result["baseline"] = self.baseline
            result["selection"] = selection_record
            result["total_tokens"] = sum(agent["tokens"].get("total_tokens", 0) for agent in team.values())
            result["charged_tokens"] = sum(charged_tokens(agent["tokens"]) for agent in team.values())
        result["infrastructure_events"] = infrastructure_events(self.directory / "events.jsonl")
        if team is not None:
            result["collaboration"] = collaboration_stats(broker)
        write_json(self.directory / "summary.json", result)
        broker.log("trial_finished", spent_usd=broker.spent, **broker.ledger())
        return result

    def _reading_index(self):
        if not self.lead_team:
            return ()
        return sorted(str(Path("reading") / path.relative_to(self.reading)) for path in self.reading.rglob("*")
                      if path.is_file())

    def _run_token_team(self, broker, endpoint):
        """Token teams over `rounds` rounds. Each round opens a snapshot of the team library, every
        agent works through its round budget (its remaining total split over the rounds left, so
        anything unspent carries forward), and the round closes by merging all submissions. Within a
        round no agent sees anything another agent did in that round, so the order and concurrency
        in which agents run do not change what any of them sees."""
        directions = assign_directions(self.config.division, self.config.n, self.config.seed)
        direction_keys = {agent: (d[0] if d else None) for agent, d in zip(self.researchers, directions)}
        broker.log("directions_assigned", division=self.config.division, seed=self.config.seed,
                   directions=direction_keys)
        for agent in self.researchers:
            self._workdir(agent)
        rounds = self.config.rounds
        seats = (*self.researchers, "lead") if self.lead_team else (
            (*self.researchers, REVIEWER) if self.review_team else self.researchers)
        state = {agent: {"totals": {}, "sessions": 0, "cost": 0.0, "round_charged": [], "last": None,
                         "error": None, "exhausted": False} for agent in seats}
        if self.lead_team:
            self._workdir("lead")
            direction_keys["lead"] = None
        if self.lead_v2:
            # The lead's secondary pick has a fixed share, taken equally from the engineers' base.
            share = SELECT_TOKENS // len(self.researchers)
            self.bonus = {**{agent: -share for agent in self.researchers}, "lead": share * len(self.researchers)}
            broker.log("seat_budgets", base=self.token_budget, bonus=dict(self.bonus),
                       lead_phase_cap=self.token_budget // rounds, select_tokens=self.bonus["lead"])
        if self.review_team:
            self._workdir(REVIEWER)
            direction_keys[REVIEWER] = None
        for number in range(1, rounds + 1):
            if self.lead_team:
                # The team's best set is fixed before the lead proposes, so the lead and the
                # engineers see the same one.
                self._on_round_open(broker, number)
                gift = self._lead_phase(broker, endpoint, "propose", number, state)
                lead = state["lead"]
                if lead["error"] is not None or (lead["last"] is not None and lead["last"].status not in GOOD_STATUSES):
                    break
            broker.open_round(number)
            if not self.lead_team:
                self._on_round_open(broker, number)
            # A round's target: what the agent has left, split over the rounds left. In L5 v2 the lead's
            # hand-over for this round (already in the agent's budget) is added to this round whole.
            handed = gift if self.lead_v2 else 0
            targets = {agent: (self._budget(agent) - handed - charged_tokens(entry["totals"])) // (rounds - number + 1)
                       + handed for agent, entry in state.items() if agent not in {"lead", REVIEWER}}
            playing = [(index, agent) for index, agent in enumerate(self.researchers)
                       if not state[agent]["exhausted"] and targets[agent] >= (1 if number == 1 else CONTINUE_MIN_TOKENS)]
            self._play_round(broker, endpoint, number, playing, directions, targets, state)
            broker.finish_round()
            for agent, entry in state.items():
                if agent in {"lead", REVIEWER}:
                    continue
                spent = charged_tokens(entry["totals"]) - sum(entry["round_charged"])
                entry["round_charged"].append(spent)
            broker.log("round_budgets", round=number, targets=targets,
                       charged={agent: entry["round_charged"][-1] for agent, entry in state.items()
                                if agent not in {"lead", REVIEWER}})
            if any(entry["error"] or (entry["last"] is not None and entry["last"].status not in GOOD_STATUSES)
                   for entry in state.values()):
                break
            if self.review_team:
                self._review_phase(broker, endpoint, number, state)
                reviewer = state[REVIEWER]
                if reviewer["error"] is not None or (reviewer["last"] is not None
                                                     and reviewer["last"].status not in GOOD_STATUSES):
                    break
        else:
            if self.lead_team:
                self._lead_phase(broker, endpoint, "select", None, state)
        return self._finish_token_team(broker, state, direction_keys)

    def _finish_token_team(self, broker, state, direction_keys, idle=()):
        """Each seat's record after the rounds, and the team's nominations. A seat in `idle` that
        never had work to do (a gate seat with empty queues) is not a failure."""
        team = {}
        for agent, entry in state.items():
            if entry["error"] is not None:
                exc = entry["error"]
                status = HOST_PRESSURE if isinstance(exc, HostPressure) else "failed"
                team[agent] = {"status": status, "tokens": {}, "error": str(exc)[:400]}
                continue
            last = entry["last"]
            team[agent] = {"status": last.status if last is not None else ("idle" if agent in idle else "not_started"),
                           "tokens": {**entry["totals"], "sessions": entry["sessions"]},
                           "estimated_usd": entry["cost"], "direction": direction_keys[agent],
                           "role": self._role(agent),
                           "research_seed": research_seed(self.config.seed, agent),
                           "round_charged_tokens": entry["round_charged"],
                           # Budget an agent could not spend (the reserve, a round it sat out). Under a
                           # fixed total this is lost once per agent, so it grows with N: compare
                           # designs on realized charged tokens, not only on allocation.
                           "unspent_charged_tokens": self._budget(agent) - charged_tokens(entry["totals"])}
            broker.log("agent_done", agent=agent, sessions=entry["sessions"], status=team[agent]["status"],
                       total_tokens=entry["totals"].get("total_tokens", 0),
                       charged_tokens=charged_tokens(entry["totals"]), token_budget=self._budget(agent),
                       round_charged_tokens=entry["round_charged"])
        if self.watchdog is not None and self.watchdog.aborted:
            for entry in team.values():
                if entry["status"] in GOOD_STATUSES or entry["status"] == "idle":
                    entry["status"] = HOST_PRESSURE   # the whole cell ran under a pause too long to trust
        for agent, entry in team.items():
            accepted = [
                factor for factor in broker.library.values()
                if any(submission["agent"] == agent for submission in factor["submissions"])
            ]
            ids = broker.nominations.get(agent, [])
            source = "agent" if ids else "none"
            if not ids and accepted:
                ids = [max(accepted, key=lambda factor: (factor["pnl_bps"], factor["id"]))["id"]]
                source = "best_single_cv"
            entry.update(factor_ids=ids, nomination_source=source, accepted_factors=len(accepted))
        write_json(self.directory / "agent_ledger.json", team)
        bad = [agent for agent, entry in team.items() if entry["status"] not in GOOD_STATUSES
               and not (agent in idle and entry["status"] == "idle")]
        if bad:
            details = ", ".join(f"{agent} ({team[agent]['status']})" for agent in bad)
            raise DispatchError(f"Incomplete token team sessions. {details}")
        return team

    def _review_phase(self, broker, endpoint, number, state):
        """After round `number` closes, the reviewer reviews its queue. Its budget is split evenly over
        the rounds, anything unspent carrying forward; up to REVIEWER_SESSIONS_PER_PHASE sessions until
        the queue is reviewed. An unreviewed queue after sessions that ended well fails the cell; an
        empty queue needs no session."""
        entry = state[REVIEWER]
        if not broker.reviews.pending(number):
            entry["round_charged"].append(0)
            broker.log("review_phase", round=number, sessions=0, skipped="empty queue")
            return
        used_before = charged_tokens(entry["totals"])
        target = (self.token_budget - used_before) // (self.config.rounds - number + 1)
        sessions = self._seat_sessions(broker, endpoint, REVIEWER, "critique", entry, target,
                                       lambda: not broker.reviews.pending(number),
                                       {"number": number, "of": self.config.rounds, "token_budget": target},
                                       REVIEWER_SESSIONS_PER_PHASE)
        if sessions is None:
            return
        entry["round_charged"].append(charged_tokens(entry["totals"]) - used_before)
        broker.log("review_phase", round=number, sessions=sessions, target=target,
                   charged=entry["round_charged"][-1], output=not broker.reviews.pending(number))
        if broker.reviews.pending(number) and (entry["last"] is None or entry["last"].status in GOOD_STATUSES):
            entry["error"] = DispatchError(f"The reviewer left round {number}'s queue unreviewed "
                                           f"after {sessions} session(s)")
            broker.log("reviewer_failure", round=number, sessions=sessions)

    def _budget(self, agent):
        """A seat's whole budget: the equal share, plus or minus what L5 v2 moved between seats."""
        return self.token_budget + self.bonus.get(agent, 0)

    def _seat_sessions(self, broker, endpoint, agent, phase, entry, target, done, context, limit,
                       stop_when_done=False):
        """Sessions of a between-rounds seat (lead, reviewer). The seat spends its phase share, as a
        researcher spends its round: fresh sessions continue while the phase share and the total
        have at least CONTINUE_MIN_TOKENS left, until `limit` sessions, as long as the output is
        still missing or the last session did work (a proposal, reflection, review, pick or
        evaluation). A later output in the same phase replaces the earlier one. With
        `stop_when_done` (L5 v2's lead) the phase ends as soon as a session ends with the output on
        record. Returns the number of sessions, or None after an exception (stored on the entry)."""
        used_before = charged_tokens(entry["totals"])
        sessions = 0
        soft = 0  # compared with the previous session only after its first result
        try:
            while sessions < limit:
                used = charged_tokens(entry["totals"])
                hard = self._budget(agent) - used
                phase_left = target - (used - used_before)
                if hard < CONTINUE_MIN_TOKENS:
                    break
                if sessions:
                    if phase_left < CONTINUE_MIN_TOKENS:
                        break
                    if done() and (stop_when_done or not broker.activity_in_last_session(agent)):
                        break                       # its output exists and it did nothing more
                    last = entry["last"]
                    if last.status == "token_budget" and charged_tokens(last.tokens) < soft:
                        break                       # stopped by the reserve against its whole budget
                continuation = None if not sessions else {
                    "session": entry["sessions"] + 1,
                    "previous_session_ended": "phase_budget_left" if done() else "phase_output_missing",
                    "phase_tokens_left": phase_left, "tokens_used_before": used,
                    "token_budget_total": self._budget(agent)}
                soft = self._soft(min(max(phase_left, 1), hard))
                result = self._session(broker, endpoint, phase, agent, None, token_budget=hard, soft_budget=soft,
                                       agent_used=used, round_context=context, continuation=continuation)
                if result.status == "timeout" and (done() or broker.activity_in_last_session(agent)):
                    # A timeout after real work is a valid end, as for researchers.
                    result = SessionResult(result.transcript, result.cost_usd, result.tokens, TIMEOUT_WITH_WORK,
                                           result.estimated, result.rate_limits, result.guard)
                for key, value in result.tokens.items():
                    if isinstance(value, (int, float)):
                        entry["totals"][key] = entry["totals"].get(key, 0) + value
                entry["sessions"] += 1
                entry["cost"] += result.cost_usd
                entry["last"] = result
                sessions += 1
                if result.status not in GOOD_STATUSES or not self.adapter.paid:
                    break
        except Exception as exc:
            entry["error"] = exc
            return None
        return sessions

    def _lead_phase(self, broker, endpoint, phase, number, state):
        """One lead phase: `propose` before each round, `select` after the last. The lead's budget is
        split evenly over its phases (rounds + 1), anything unspent carrying forward. A phase gets up
        to LEAD_SESSIONS_PER_PHASE sessions until its output exists (valid cards; a final set).
        Without valid cards the cell fails before the round opens; a lead session ending in a bad
        status (rate limit, no response) stops the cell as that status. Without a pick, the
        program's team-union set is the final set, logged as a select failure."""
        entry = state["lead"]
        rounds = self.config.rounds
        phases_left = (rounds - number + 2) if phase == "propose" else 1
        used_before = charged_tokens(entry["totals"])
        target = (self.token_budget - used_before) // phases_left
        done = (lambda: broker.cards.proposed is not None) if phase == "propose" else (lambda: broker.selected is not None)
        if self.lead_v2:
            # A fixed cap per propose phase (a seat's share of one round) and a fixed select share;
            # nothing carries forward inside the lead, because what a phase leaves is handed over.
            target = (self.token_budget // rounds if phase == "propose"
                      else max(0, min(SELECT_TOKENS, self._budget("lead") - used_before)))
            if phase == "select":
                def done():
                    return broker.lead_pick is not None
        context = {"number": number, "of": rounds, "token_budget": target} if phase == "propose" else None
        sessions = self._seat_sessions(broker, endpoint, "lead", phase, entry, target, done, context,
                                       LEAD_SESSIONS_PER_PHASE, stop_when_done=self.lead_v2)
        if sessions is None:
            return 0
        entry["round_charged"].append(charged_tokens(entry["totals"]) - used_before)
        broker.log("lead_phase", phase=phase, round=number, sessions=sessions, target=target,
                   charged=entry["round_charged"][-1], output=done())
        gift = 0
        if self.lead_v2 and phase == "propose" and done():
            # What the phase left goes equally to the engineers of the round it opens.
            leftover = max(0, target - entry["round_charged"][-1])
            gift = leftover // len(self.researchers)
            for agent in self.researchers:
                self.bonus[agent] += gift
            self.bonus["lead"] -= gift * len(self.researchers)
            broker.log("lead_handover", round=number, cap=target, charged=entry["round_charged"][-1],
                       per_engineer=gift, bonus=dict(self.bonus))
        if phase == "propose" and not done() and (entry["last"] is None or entry["last"].status in GOOD_STATUSES):
            # Fixed before any run: a lead that proposes no valid cards fails the cell as an agent
            # failure (not rerun). Running engineers on harness cards would not be an L5 observation.
            entry["error"] = DispatchError(f"The lead proposed no valid cards for round {number} "
                                           f"in {sessions} session(s)")
            broker.log("lead_failure", round=number, phase=phase, sessions=sessions)
        return gift

    def _on_round_open(self, broker, number):
        """In a shared design, fix the team's best set for this round from the round-open snapshot:
        the same team-union selection as the final one, over everything accepted so far. Marginal
        scores in this round are measured against it, whoever submits and whenever."""
        if not broker.shared:
            return
        library = self._eligible(broker)
        if not library:
            broker.set_team_base([], None)
            return
        sources = {key: broker.sources[key] for key in library}
        nominated = {key for ids in broker.nominations.values() for key in ids}
        pool, _ = team_pool(self.evaluator, library, sources, nominated, cap=self.pool_cap)
        ids = select_pool(self.evaluator, {key: sources[key] for key in pool}, evaluate_many=broker.compute.evaluate_many)
        broker.set_team_base(ids, self.evaluator.evaluate([sources[key] for key in ids]) if ids else None)

    @staticmethod
    def _eligible(broker, vetoes=True):
        """The library the team's best set and final set are drawn from: without vetoed factors in L4."""
        if getattr(broker, "gate", None) is not None and vetoes:
            return broker.eligible()
        if broker.reviews is None or not vetoes:
            return broker.library
        return {key: entry for key, entry in broker.library.items() if key not in broker.reviews.vetoed}

    def _soft(self, remaining):
        """A session's own target: what is left of the round, or the session cap if smaller."""
        return remaining if self.session_tokens is None else min(remaining, self.session_tokens)

    def _round_work_left(self, broker, agent):
        """Whether a researcher that ended its session by itself goes on in the round. A
        researcher's round has no finish line; a seat of an organization template may have one."""
        return True

    def _progress_counter(self, broker, agent):
        """Optional per-step counter. Unlike tool activity this measures completed work."""
        return None

    def _play_round(self, broker, endpoint, number, playing, directions, targets, state, announced=None):
        """`targets` is what each agent's sessions may use in the round. `announced`, when given, is
        what the brief states as the round's budget (an allocation that a granted draw can exceed)."""
        launch = Condition()
        blocked_by, next_launch = None, 0
        order = {agent: position for position, (_, agent) in enumerate(playing)}

        def add(agent, result):
            if result.status == "timeout" and broker.activity_in_last_session(agent):
                result = SessionResult(result.transcript, result.cost_usd, result.tokens, TIMEOUT_WITH_WORK,
                                       result.estimated, result.rate_limits, result.guard)
            entry = state[agent]
            for key, value in result.tokens.items():
                if isinstance(value, (int, float)):
                    entry["totals"][key] = entry["totals"].get(key, 0) + value
            entry["sessions"] += 1
            entry["cost"] += result.cost_usd
            entry["last"] = result
            return charged_tokens(result.tokens)

        def context(agent):
            if self.config.rounds == 1 and number == 1:
                return None
            return {"number": number, "of": max(number, self.config.rounds), "token_budget": (announced or targets)[agent]}

        def resume(agent, reason):
            return {"session": state[agent]["sessions"] + 1, "tokens_used_before": charged_tokens(state[agent]["totals"]),
                    "token_budget_total": self._budget(agent), "previous_session_ended": reason,
                    "my_factors": broker.own_submissions(agent), "my_nomination": broker.nominations.get(agent)}

        def play(index, agent):
            nonlocal blocked_by, next_launch
            position = order[agent]
            assignment = directions[index]
            with launch:
                launch.wait_for(lambda: blocked_by or position == next_launch)
                if blocked_by:
                    state[agent]["last"] = SessionResult(self.directory / "events.jsonl",
                                                         status=f"not_started_{blocked_by}")
                    return

            def responded():
                nonlocal next_launch
                with launch:
                    if position == next_launch:
                        next_launch += 1
                        launch.notify_all()

            hard = self._budget(agent) - charged_tokens(state[agent]["totals"])
            soft = self._soft(min(targets[agent], hard))
            try:
                progress = self._progress_counter(broker, agent)
                result = self._session(broker, endpoint, "research", agent, None, assignment,
                                       on_response=responded, token_budget=hard, soft_budget=soft,
                                       agent_used=charged_tokens(state[agent]["totals"]), round_context=context(agent),
                                       continuation=resume(agent, "round_end") if number > 1 else None)
            except Exception:
                with launch:
                    if position == next_launch:
                        blocked_by = blocked_by or "no_model_response"
                        launch.notify_all()
                raise
            with launch:
                if result.status in ADMISSION_FAILURES:
                    blocked_by = blocked_by or result.status
                elif position == next_launch:
                    if self.adapter.paid:
                        blocked_by = blocked_by or "no_model_response"
                    else:
                        next_launch += 1
                launch.notify_all()
            used_in_round = add(agent, result)
            result = state[agent]["last"]
            # Within the round: continue while the round and the total have budget left and the
            # agent keeps working.
            while self.adapter.paid:
                total_left = self._budget(agent) - charged_tokens(state[agent]["totals"])
                round_left = targets[agent] - used_in_round
                if progress is not None and not progress(result, min(total_left, round_left), soft,
                                                         state[agent]["sessions"]):
                    break
                if state[agent]["sessions"] >= MAX_TOKEN_SESSIONS:
                    break
                if total_left < CONTINUE_MIN_TOKENS:
                    state[agent]["exhausted"] = True
                    break
                if round_left < CONTINUE_MIN_TOKENS:
                    break
                status, spent = result.status, charged_tokens(result.tokens)
                if status == "token_budget":
                    if spent < soft:
                        # Stopped by the reserve against the agent's whole budget, not by its target:
                        # another session would be stopped at once.
                        state[agent]["exhausted"] = True
                        break
                    reason = "session_cap"
                elif status in {"ok", TIMEOUT_WITH_WORK}:
                    # A timed-out session continues only if it did tool work (otherwise its status
                    # stays "timeout"), so a hanging agent cannot hold the sweep.
                    if progress is None and status == "ok" and not (broker.activity_in_last_session(agent)
                                                                    and self._round_work_left(broker, agent)):
                        break
                    reason = "timeout" if status == TIMEOUT_WITH_WORK else "agent_stopped"
                else:
                    break
                soft = self._soft(min(round_left, total_left))
                result = self._session(broker, endpoint, "research", agent, None, assignment,
                                       token_budget=total_left, soft_budget=soft, continuation=resume(agent, reason),
                                       agent_used=charged_tokens(state[agent]["totals"]), round_context=context(agent))
                used_in_round += add(agent, result)
                result = state[agent]["last"]

        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            futures = {agent: pool.submit(play, index, agent) for index, agent in playing}
            for agent, future in futures.items():
                try:
                    future.result()
                except Exception as exc:
                    state[agent]["error"] = exc

    def _run_rounds(self, broker, endpoint):
        config = self.config
        for round_number in range(1, config.rounds + 1):
            lead_cap = self.lead_caps[round_number - 1] if config.structure == "lead" else 0
            research_total = self.research_caps[round_number - 1] * config.n
            if self.adapter.paid and broker.spent + lead_cap + research_total + self.select_cap > (
                config.spend_limit + 1e-8
            ):
                broker.log("budget_stop", round=broker.round, reason="Next round reservation unavailable")
                break
            assignments = self._assign(broker, endpoint) if config.structure == "lead" else {}
            if self.adapter.paid and broker.spent + research_total + self.select_cap > config.spend_limit + 1e-8:
                broker.log("budget_stop", round=broker.round, reason="Research session reservation unavailable")
                break
            broker.open_round(round_number)
            with ThreadPoolExecutor(max_workers=self.jobs) as pool:
                futures = [
                    pool.submit(self._research, broker, endpoint, agent,
                                self.research_caps[round_number - 1], assignments.get(agent))
                    for agent in self.researchers
                ]
                for future in futures:
                    future.result()
            broker.finish_round()
            if self.adapter.paid and broker.spent >= config.spend_limit:
                broker.log("budget_stop", round=round_number, reason="Trial spend exhausted")
                break
        if not self.adapter.paid or broker.spent + self.select_cap <= config.spend_limit + 1e-8:
            self._session(broker, endpoint, "select", "lead", self.select_cap)
        else:
            broker.log("budget_stop", round=broker.round, reason="Selection budget unavailable")
