"""Run one team from an organization template, under soft or hard binding.

The run is a token team on the shared_ledger design (AlphaLadder's L3) with the template's seats
and phases around each round:

    before a round   directions and advice (seats that direct or advise), then the allocation
                     (the seat that holds allocate, from round 2)
    the round        every worker spends its allocation for the round; in a team with stages the
                     stages work one after another, each on what the stage before handed it, and
                     the last stage votes on what reaches it
    after a round    the gate (manager seats that hold accept) votes on the round's scored factors

Fixed budgets. The team's budget is what the flat team has: `token_budget` for each of the template's
workers. A role's `budget_share` of it is split equally over the role's seats, so management is
paid out of the same total. A worker's allocation for a round is what it has left, split over the
rounds left, plus or minus this round's move by the allocator. Its sessions stop at the allocation
under both bindings. A worker whose allocation was moved below its own share of the round may ask
for the difference (`qr-budget --draw`): under hard binding the request is refused, under soft
binding it is granted and comes out of the same seat's later rounds. A move always changes the two
seats' totals, under both bindings, so no seat ever spends more than its own total and the team
total holds whatever the seats do and whatever the concurrency. It follows that a draw only pulls a
seat's own spending forward, and that there is nothing to draw on in the last round.

Rolling budgets use the same team total. The scheduler assigns disjoint grants to the current
stage and settles against charged usage. Prior shares, queue lengths and the previous round's
workload guide the next grant. The director retains only its existing right to direct work.

Adaptive budgets apply to non-staged teams. Each phase has a protected response reserve.
Management refunds go back to workers by template weight. Workers carry balances forward,
retaining only the allocator's existing authority to move funds between them.

A template whose machinery is not built refuses to start (`Rules.unbuilt`).
"""
from analysis.pool_diagnostic import select_pool, team_pool
from orchestrator.org import adaptive, prompts, rolling
from orchestrator.org.broker import OrgBroker
from orchestrator.org.rules import BINDINGS, Rules
from orchestrator.directions import assign as assign_directions
from orchestrator.adapter import SessionResult
from orchestrator.scheduler import (CONTINUE_MIN_TOKENS, GOOD_STATUSES, MAX_TOKEN_SESSIONS, TIMEOUT_WITH_WORK, Scheduler,
                                    charged_tokens)
from orchestrator.token_sweep import reserve
from baselines.factors import TEN_FACTORS

# A manager's phase is short work on a small brief (a queue to vote on, a table of scores), so its
# sessions may be much smaller than a researcher's. Below this many tokens a phase is not started.
MANAGER_MIN_TOKENS, MANAGER_SESSIONS_PER_PHASE = 50_000, 4


class OrgScheduler(Scheduler):
    def __init__(self, config, evaluator, adapter, directory, *, template, binding, token_budget,
                 manager_min_tokens=MANAGER_MIN_TOKENS, budget_policy="fixed", roll_until_spent=False,
                 shared_runtime=False, **kwargs):
        rules = Rules(template)
        missing = rules.unbuilt()
        if missing:
            raise ValueError(f"Template {template.name!r} cannot run yet. Not built: " + "; ".join(missing))
        if binding not in BINDINGS:
            raise ValueError(f"Unknown binding {binding!r}; choose from {BINDINGS}")
        if config.structure != "token_team" or config.n != template.workers:
            raise ValueError(f"Template {template.name!r} runs as a token team of {template.workers} workers")
        for name in ("visibility", "selection"):
            if name in kwargs:
                raise ValueError(f"A template fixes {name}: the shared_ledger design and the team_union selection")
        super().__init__(config, evaluator, adapter, directory, token_budget=token_budget,
                         visibility="shared_ledger", selection="team_union", **kwargs)
        self.rules, self.binding, self.template = rules, binding, template
        self.team_tokens = token_budget * template.workers
        self.seat_budgets = rules.budgets(self.team_tokens)
        self.manager_min_tokens = manager_min_tokens
        if budget_policy not in rolling.POLICIES or (roll_until_spent and budget_policy != "rolling"):
            raise ValueError("Use --budget-policy rolling with --roll-until-spent")
        self.budget_policy, self.roll_until_spent = budget_policy, roll_until_spent
        self.shared_runtime = shared_runtime or budget_policy == "adaptive"
        self.developer_tools = bool(template.knob.get("developer_tools"))
        if self.developer_tools and (template.name != "functional" or binding != "hard" or budget_policy != "rolling"):
            raise ValueError("Developer tools require rolling Functional hard")
        self.pool = (rolling.RollingPool(rules, self.seat_budgets, config.rounds, reserve(self.cached_weight),
                                         manager_min_tokens)
                     if budget_policy == "rolling" else None)
        self.stage_limits = dict.fromkeys(rules.seats, 0)
        if rules.allocator is not None and config.rounds < 2:
            raise ValueError("A template with an allocator needs at least two rounds")
        for agent in rules.managers:
            phases = self._phases(agent)
            if phases and self.seat_budgets[agent] // phases < manager_min_tokens:
                raise ValueError(f"The team budget is too small for seat {agent}: {self.seat_budgets[agent]} tokens "
                                 f"over {phases} phases, and a phase needs {manager_min_tokens}")
        self.adaptive = (adaptive.AdaptivePool(rules, self.seat_budgets, {a: self._phases(a) for a in rules.managers},
                                               config.rounds, reserve(self.cached_weight))
                         if budget_policy == "adaptive" else None)
        self.active_limits = {}

    # ---- hooks of the base scheduler -----------------------------------------------------------

    def _make_broker(self):
        if self.shared_runtime and self.tools_dir is not None:
            from orchestrator.batch_tools import install_batch_tools
            install_batch_tools(self.tools_dir)
        return OrgBroker(self.directory, self.evaluator, structure="token_team", researchers=self.researchers,
                         workers=self.config.workers, cached_weight=self.cached_weight, reference=TEN_FACTORS,
                         max_outstanding=self.max_outstanding, queue_cap=self.queue_cap,
                         visibility="shared_ledger", card_seed=self.config.seed,
                         rules=self.rules, binding=self.binding, budget_policy=self.budget_policy,
                         shared_runtime=self.shared_runtime)

    def _budget(self, agent):
        if self.pool:
            return self.stage_limits[agent]
        if self.adaptive:
            return self.active_limits.get(agent, self.adaptive.limits[agent] + self.bonus.get(agent, 0))
        return self.seat_budgets[agent] + self.bonus.get(agent, 0)

    def _seat_brief(self, broker, agent, phase):
        if phase == "support":
            return {"phase": phase, "org": {"seat": "code", "toolbox": broker.toolbox.brief(agent)},
                    "support_target": broker.tool_budget}
        if agent not in self.rules.managers:
            return None
        brief = broker.manager_brief(agent, phase)
        if self.adaptive:
            brief["adaptive"] = {"response_reserve": self.adaptive.reserve}
            if phase == "direct" and agent in self.rules.directors:
                brief["delivery"] = self._delivery(broker, agent, broker.round + 1)
                brief["delivery"].pop("can_renew", None)
            # The gate queue retains its full evidence. Omit repeated library source only.
            for row in brief.get("library", {}).get("factors", []):
                row.pop("source", None)
        if self.developer_tools:
            brief["toolbox"] = {**broker.toolbox.brief(agent), "maximum": broker.tool_maximum,
                                "current_target": broker.tool_budget}
        if self.pool:
            brief["rolling"] = {"team_tokens": self.team_tokens, "remaining_before_phase": self.phase_remaining,
                                "last_stage_costs": dict(self.pool.history), "planned_rounds": self.config.rounds,
                                "may_extend": self.roll_until_spent, "response_reserve": self.pool.reserve}
            brief["delivery"] = self._delivery(broker, agent, broker.round + 1)
            # Source and long evidence remain accessible via the same authorized tools.
            # Re-reading them on every decision retry consumed most of the director phase.
            for row in brief.get("library", {}).get("factors", []):
                row.pop("source", None)
                row.pop("stages", None)
            if self.direct_attempt > 1:
                brief["complete_assignment_now"] = True
                for key in ("library", "ledger", "board"):
                    brief.pop(key, None)
        return brief

    def _delivery(self, broker, agent, number):
        return broker.directives.delivery(agent, number, self.rules.directs(agent))

    def _brief_extra(self, broker, agent):
        extra = {"org": broker.seat_brief(agent)}
        if self.adaptive:
            extra["adaptive"] = {"response_reserve": self.adaptive.reserve}
        return extra

    def _prompt_text(self, agent, phase=None):
        if phase == "support":
            return prompts.support_prompt()
        return prompts.prompt(self.rules, agent, self.budget_policy, self.shared_runtime)

    def _role(self, agent):
        return self.rules.seats[agent].role

    def _meta(self):
        return {"org": {"template": self.template.as_dict(), "binding": self.binding,
                        "budget_policy": self.budget_policy, "roll_until_spent": self.roll_until_spent,
                        **({"runtime": adaptive.RUNTIME} if self.shared_runtime else {}),
                        "team_token_budget": self.team_tokens,
                        "seats": {agent: {"role": seat.role, "kind": seat.kind, "groups": dict(seat.groups),
                                          "token_budget": self.seat_budgets[agent]}
                                  for agent, seat in self.rules.seats.items()}}}

    def _on_round_open(self, broker, number):
        """Fix a best set for every reading of the library the seats have: the whole team's where
        a seat reads it, and one for each group that reads only its own. Marginal scores in the
        round are measured against the set of the submitter's own reading."""
        scopes = {}
        for agent in (*self.rules.workers, *self.rules.managers):
            # A manager has a best set where it reads a library: the team's, or its own group's.
            if self.rules.seats[agent].kind == "worker" or self.rules.reads(agent, "library") is not None:
                scopes.setdefault(self.rules.scope_key(agent), agent)
        nominated = {key for ids in broker.nominations.values() for key in ids}
        for key, agent in sorted(scopes.items()):
            library = broker.scope_library(agent)
            if not library:
                broker.set_scope_base(key, [], None, number)
                continue
            sources = {name: broker.sources[name] for name in library}
            pool, _ = team_pool(self.evaluator, library, sources, nominated & set(library), cap=self.pool_cap)
            ids = select_pool(self.evaluator, {name: sources[name] for name in pool},
                              evaluate_many=broker.compute.evaluate_many)
            broker.set_scope_base(key, ids, self.evaluator.evaluate([sources[name] for name in ids]) if ids else None,
                                  number)

    # ---- the run -------------------------------------------------------------------------------

    def _phases(self, agent, after=0, closed=False):
        """How many phases a manager seat still has before round `after + 1` opens or, with
        `closed`, once that round has closed and only its gate is left of it."""
        rules, rounds = self.rules, self.config.rounds
        first = after + 2 if closed else after + 1       # the first round whose phases before it are still to come
        count = 0
        if agent in rules.gate_seats:
            count += rounds - after
        if agent == rules.allocator:
            count += rounds - max(first, 2) + 1
        if agent in rules.directors:
            count += rounds - first + 1
        if agent in rules.advisors:
            every = int(self.template.knob.get("review_every", 1))
            count += sum((number - 1) % every == 0 for number in range(first, rounds + 1))
        return count

    def _manager_phase(self, broker, endpoint, agent, phase, number, state, done, phases_left):
        """One phase of one manager seat. The seat gets what it has left split over its phases
        left, in up to MANAGER_SESSIONS_PER_PHASE sessions, and the phase ends as soon as a session
        ends with its output on record (`done`). A phase without output is the organization's own
        doing and the run goes on: a gate seat that did not vote gave no vote. Returns False when
        a session failed, which stops the run as an incomplete cell."""
        entry = state[agent]
        used_before = charged_tokens(entry["totals"])
        if self.adaptive:
            target = self.adaptive.targets[agent]
            if self._budget(agent) - used_before < target + self.adaptive.reserve:
                raise RuntimeError(f"Missing protected {phase} grant for {agent}")
            broker.work_limits[agent] = (used_before, target)
        elif self.pool:
            target = self.direct_targets[agent]
        else:
            target = (self._budget(agent) - used_before) // max(1, phases_left)
        context = {"number": number, "of": max(number, self.config.rounds), "token_budget": target}
        sessions = 0
        try:
            while sessions < MANAGER_SESSIONS_PER_PHASE:
                used = charged_tokens(entry["totals"])
                left = min(target - (used - used_before), self._budget(agent) - used)
                if left < self.manager_min_tokens or (sessions and done()):
                    break
                # Leave one recovery attempt inside the same target. The hard response
                # cushion is *additional*, remains locked and is never offered as work.
                session_target = left
                if self.pool:
                    self.direct_attempt = sessions + 1
                    if not sessions and left >= 2 * self.manager_min_tokens:
                        session_target -= max(self.manager_min_tokens, left // 3)
                continuation = None if not sessions else {
                    "session": entry["sessions"] + 1, "previous_session_ended": "phase_output_missing",
                    "phase_tokens_left": left, "tokens_used_before": used,
                    "token_budget_total": self._budget(agent)}
                pool = self.pool or self.adaptive
                hard = left + pool.reserve if pool else self._budget(agent) - used
                result = self._session(broker, endpoint, phase, agent, None, token_budget=hard,
                                       soft_budget=self._soft(session_target), agent_used=used, round_context=context,
                                       continuation=continuation)
                if result.status == "timeout" and (done() or broker.activity_in_last_session(agent)):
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
            return False
        entry["round_charged"].append(charged_tokens(entry["totals"]) - used_before)
        delivery = self.pool or (self.adaptive and phase == "direct" and agent in self.rules.directors)
        broker.log("org_phase", phase=phase, round=number, agent=agent, sessions=sessions, target=target,
                   charged=entry["round_charged"][-1], output=bool(done()),
                   **({"hard_limit": target + self.adaptive.reserve} if self.adaptive else {}),
                   **(self._delivery(broker, agent, number) if delivery else {}))
        if self.adaptive and entry["round_charged"][-1] > target + self.adaptive.reserve:
            raise RuntimeError(f"{agent} exceeded its {phase} grant")
        return entry["last"] is None or entry["last"].status in GOOD_STATUSES

    def _base_targets(self, number, state):
        """Each worker's share of the round before the allocator moves anything."""
        left = self.config.rounds - number + 1
        if self.adaptive:
            balances = {a: self._budget(a) - charged_tokens(state[a]["totals"]) for a in self.researchers}
            return self.adaptive.base(balances, left - 1)
        return {agent: (self._budget(agent) - charged_tokens(state[agent]["totals"])) // left
                for agent in self.researchers}

    def _before_round(self, broker, endpoint, number, state):
        rules = self.rules
        every = int(self.template.knob.get("review_every", 1))
        for agent in (*rules.directors, *rules.advisors):
            if agent in rules.advisors and (number - 1) % every:
                continue
            binds = agent in rules.directors
            if binds and broker.directives.standing(agent) and not broker.may_change_direction():
                broker.log("org_phase", phase="direct", round=number, agent=agent, sessions=0, target=0, charged=0,
                           output=False, skipped="the direction stands")
                continue
            def issued(agent=agent, binds=binds):
                if self.pool or (self.adaptive and binds):
                    return not self._delivery(broker, agent, number)["pending_seats"]
                return agent in broker.directives.issued.get(number, ()) or (
                    binds and broker.directives.standing(agent))
            if not self._manager_phase(broker, endpoint, agent, "direct", number, state, issued,
                                       self._phases(agent, number - 1)):
                return False
        if rules.allocator is not None and number >= 2:
            base = self._base_targets(number, state)
            if self.adaptive:
                self.planned_base = base
            kind = next(kind for spec in self.template.seats for kind, _ in spec.groups)
            groups = {}
            for group in rules.groups(kind):
                members = [agent for agent in rules.members(group) if agent in base]
                score = broker.bases.get(group, {})
                groups[group] = {
                    "members": members, "round_budget": sum(base[agent] for agent in members),
                    "tokens_used": sum(charged_tokens(state[agent]["totals"]) for agent in members),
                    "best_set_cv_pnl_bps": score.get("cv_pnl_bps"), "best_set_cv_se_bps": score.get("cv_se_bps"),
                    "best_set_factors": len(score.get("factor_ids", [])),
                    "accepted_factors": len(broker.scope_library(members[0])) if members else 0}
            rate = float(self.template.knob.get("reallocation_rate", 0.25))
            broker.plan_allocation(number, groups, rate * sum(base.values()))

            def moved():
                return number in broker.moves

            if not self._manager_phase(broker, endpoint, rules.allocator, "allocate", number, state, moved,
                                       self._phases(rules.allocator, number - 1)):
                return False
        return True

    def _round_work_left(self, broker, agent):
        # A stage's seat that ends its session with everything it was handed dealt with has
        # finished its step: it is not started again on the same work.
        return broker.step_work_left(agent) if self.rules.stages else True

    def _after_round(self, broker, endpoint, number, state):
        if broker.gate is None:
            return True
        ok = True
        # A stage that holds the gate has voted inside the round; manager seats vote now.
        if broker.pipeline is None and broker.gate.queues.get(number):
            for agent in self.rules.gate_seats:
                if not broker.gate.queue_of(agent, number):
                    broker.log("org_phase", phase="gate", round=number, agent=agent, sessions=0, target=0, charged=0,
                               output=False, skipped="nothing in its queue")
                    continue

                def voted(agent=agent):
                    return broker.gate.voted_all(agent, number)

                if not self._manager_phase(broker, endpoint, agent, "gate", number, state, voted,
                                           self._phases(agent, number - 1, closed=True)):
                    ok = False
                    break
        broker.close_gate(number)
        return ok

    def _release_management(self, broker, number, state, *, before_work):
        """Return unused funds only between phases, including skipped directions and empty gates."""
        used = {a: charged_tokens(state[a]["totals"]) for a in self.rules.managers}
        after = number - 1 if before_work else number
        pending = {a: self._phases(a, after, closed=before_work) for a in used}
        returned, credits = self.adaptive.release(used, pending)
        broker.log("adaptive_release", round=number, before_work=before_work, pending=pending,
                   returned=returned, credits=credits)

    def _run_token_team(self, broker, endpoint):
        rules, rounds = self.rules, self.config.rounds
        directions = assign_directions(self.config.division, self.config.n, self.config.seed)
        direction_keys = {agent: (d[0] if d else None) for agent, d in zip(self.researchers, directions)}
        broker.log("directions_assigned", division=self.config.division, seed=self.config.seed,
                   directions=direction_keys)
        seats = (*self.researchers, *rules.managers)
        for agent in seats:
            self._workdir(agent)
            direction_keys.setdefault(agent, None)
        state = {agent: {"totals": {}, "sessions": 0, "cost": 0.0, "round_charged": [], "last": None,
                         "error": None, "exhausted": False} for agent in seats}
        broker.log("org_seats", template=self.template.name, binding=self.binding, team_tokens=self.team_tokens,
                   budgets=dict(self.seat_budgets))
        if self.pool:
            return self._run_rolling(broker, endpoint, state, directions, direction_keys)
        # Seats that act before a round need the best sets first, as the lead of L5 does; without
        # such seats the order is L3's: the round opens, then its best set is fixed.
        early = bool(rules.directors or rules.advisors or rules.allocator)
        for number in range(1, rounds + 1):
            self.planned_base = None
            if early:
                self._on_round_open(broker, number)
                if not self._before_round(broker, endpoint, number, state):
                    break
            broker.open_round(number)
            if not early:
                self._on_round_open(broker, number)
            if self.adaptive:
                self._release_management(broker, number, state, before_work=True)
            # Once the allocator has seen the plan, its own unspent tokens cannot
            # retroactively change the groups' weights or the permitted transfers.
            base = self.planned_base or self._base_targets(number, state)
            moves = broker.seat_moves(number, base) if rules.allocator is not None else {}
            for agent, move in moves.items():
                self.bonus[agent] = self.bonus.get(agent, 0) + move
            allocation = {agent: max(0, base[agent] + moves.get(agent, 0)) for agent in self.researchers}
            # A draw restores a seat's own share of the round, as far as its own total allows. Less
            # than a session's worth could not be spent in the round, so it is no room at all.
            if self.adaptive:
                used = {a: charged_tokens(state[a]["totals"]) for a in self.researchers}
                balances = {a: self._budget(a) - used[a] for a in used}
                room, hard = self.adaptive.grants(balances, allocation, base, rounds - number)
                self.active_limits = {a: used[a] + hard[a] for a in used}
                for a in used:
                    broker.work_limits[a] = (used[a], allocation[a])
                    state[a]["exhausted"] = state[a]["sessions"] >= MAX_TOKEN_SESSIONS
                broker.log("adaptive_grant", round=number, balances=balances, targets=allocation, hard=hard,
                           response_reserve=self.adaptive.reserve, draw_room=room)
            else:
                room = {agent: max(0, min(base[agent], self._budget(agent) - charged_tokens(state[agent]["totals"]))
                                   - allocation[agent]) for agent in self.researchers}
                room = {agent: tokens if tokens >= CONTINUE_MIN_TOKENS else 0 for agent, tokens in room.items()}
            targets = dict(allocation)
            broker.open_allocations(targets, room)
            # Without stages the round is one step for every worker. With stages each stage has
            # its step, in order, for the seats that were handed something to work on.
            for stage in rules.stages or (None,):
                handed = self.researchers if stage is None else broker.open_step(stage, number)
                playing = [(index, agent) for index, agent in enumerate(self.researchers)
                           if agent in handed and not state[agent]["exhausted"]
                           and targets[agent] >= (1 if number == 1 else CONTINUE_MIN_TOKENS)]
                self._play_round(broker, endpoint, number, playing, directions, targets, state, announced=allocation)
                if stage is not None:
                    broker.close_step(stage, number)
                if any(entry["error"] or (entry["last"] is not None and entry["last"].status not in GOOD_STATUSES)
                       for entry in state.values()):
                    break
            broker.finish_round()
            for agent in self.researchers:
                entry = state[agent]
                entry["round_charged"].append(charged_tokens(entry["totals"]) - sum(entry["round_charged"]))
            broker.log("round_budgets", round=number, targets=allocation,
                       charged={agent: state[agent]["round_charged"][-1] for agent in self.researchers})
            if self.adaptive:
                self.active_limits.clear()
                charged = {a: state[a]["round_charged"][-1] for a in used}
                returned = {a: hard[a] - charged[a] for a in used}
                broker.log("adaptive_settle", round=number, charged=charged, returned=returned,
                           remaining=self.team_tokens - sum(charged_tokens(s["totals"]) for s in state.values()))
                if any(n < 0 for n in returned.values()):
                    raise RuntimeError("Worker exceeded its adaptive grant")
            if moves or any(room.values()):
                broker.log("org_round_budgets", round=number, base=base, moves=moves, allocation=allocation,
                           draw_room=room, drawn=dict(broker.drawn))
            if any(entry["error"] or (entry["last"] is not None and entry["last"].status not in GOOD_STATUSES)
                   for entry in state.values()):
                break
            if not self._after_round(broker, endpoint, number, state):
                break
            if self.adaptive:
                self._release_management(broker, number, state, before_work=False)
        # A seat that never had work is not a failure: a manager whose phases were all empty, or a
        # stage's seat that was never handed anything.
        may_be_idle = seats if rules.stages or self.adaptive else rules.managers
        idle = tuple(agent for agent in may_be_idle
                     if state[agent]["last"] is None and state[agent]["error"] is None)
        return self._finish_token_team(broker, state, direction_keys, idle=idle)

    # ---- rolling stage grants -----------------------------------------------------------------

    def _progress_counter(self, broker, agent):
        if not (self.pool or self.adaptive):
            return None
        progress = broker.step_progress if self.pool else broker.research_progress
        previous, stalled = progress(agent), 0

        def check(result, left, target, sessions):
            nonlocal previous, stalled
            count = progress(agent)
            stalled = 0 if count > previous else stalled + 1
            previous = count
            if result.status not in GOOD_STATUSES:
                reason = result.status
            elif self.pool and not broker.step_work_left(agent):
                reason = "capacity" if broker.step_at_capacity(agent) else "work_complete"
            elif left < CONTINUE_MIN_TOKENS:
                reason = "grant_spent" if left <= 0 else "below_session_minimum"
            elif result.status == "token_budget" and charged_tokens(result.tokens) < target:
                reason = "meter_reserve"
            elif sessions >= MAX_TOKEN_SESSIONS:
                reason = "session_limit"
            elif self.developer_tools and agent in broker.tool_waiters and broker.tool_budget >= self.manager_min_tokens:
                reason = "developer_requested"
            elif stalled >= rolling.STALL_SESSIONS:
                reason = "no_progress"
            else:
                return True
            broker.log("rolling_stop" if self.pool else "adaptive_stop", round=broker.round, agent=agent,
                       stage=self.rules.stage(agent) if self.pool else "research", reason=reason,
                       completed=count, remaining=left, stalled=stalled)
            return False

        return check

    def _support_session(self, broker, endpoint, agent, state, target, number):
        """Temporarily assign an existing code seat. Its other role is never active concurrently."""
        entry = state[agent]
        broker.support_agent = agent
        try:
            context = {"number": number, "of": max(number, self.config.rounds), "token_budget": target}
            result = self._session(broker, endpoint, "support", agent, None, round_context=context,
                                   token_budget=target + self.pool.reserve, soft_budget=self._soft(target),
                                   agent_used=charged_tokens(entry["totals"]))
            if result.status == "timeout" and broker.activity_in_last_session(agent):
                result = SessionResult(result.transcript, result.cost_usd, result.tokens, TIMEOUT_WITH_WORK,
                                       result.estimated, result.rate_limits, result.guard)
            for key, value in result.tokens.items():
                if isinstance(value, (int, float)):
                    entry["totals"][key] = entry["totals"].get(key, 0) + value
            entry["sessions"] += 1
            entry["cost"] += result.cost_usd
            entry["last"] = result
            return result.status in GOOD_STATUSES
        except Exception as exc:
            entry["error"] = exc
            return False
        finally:
            broker.support_agent = None

    def _run_rolling(self, broker, endpoint, state, directions, direction_keys):
        """Only the current stage holds grants. Settle after the thread barrier, including
        idle seats and the director, before lending any of those tokens to another stage."""
        pool, rounds = self.pool, self.config.rounds

        def balances():
            return {a: charged_tokens(entry["totals"]) for a, entry in state.items()}

        def grant(stage, grants, inbox, **fields):
            before = balances()
            self.phase_remaining = self.team_tokens - sum(before.values())
            if sum(grants.values()) > self.phase_remaining:
                raise RuntimeError("Rolling grants exceed the remaining team budget")
            for agent, amount in grants.items():
                self.stage_limits[agent] = before[agent] + (self.direct_targets[agent] if stage == "direct" else amount)
                state[agent]["exhausted"] = False
            broker.log("rolling_grant", round=number, stage=stage, grants=grants, inbox=inbox,
                       remaining=self.phase_remaining, pressure=dict(pool.pressure), **fields)
            return before

        def settle(stage, grants, before):
            after = balances()
            charged = {a: after[a] - before[a] for a in grants}
            returned = {a: max(0, grants[a] - charged[a]) for a in grants}
            over = {a: charged[a] - grants[a] for a in grants if charged[a] > grants[a]}
            self.stage_limits.update(after)  # released balances belong only to the team
            left = self.team_tokens - sum(after.values())
            broker.log("rolling_settle", round=number, stage=stage, charged=charged, returned=returned,
                       overrun=over, remaining=left)
            if left < 0:
                broker.log("rolling_close", reason="budget_overrun", rounds=broker.round, remaining=left)
                raise RuntimeError(f"Rolling team budget exceeded by {-left} charged tokens")
            return left, charged

        def service(protected):
            # At a barrier all ongoing research grants have settled. Old tickets that
            # went unanswered get another opportunity next round, never a polling loop.
            nonlocal remaining
            pending = {row["name"] for row in broker.toolbox.brief(None)["pending"]}
            available = remaining - protected - pool.reserve
            target = min(broker.tool_budget, available)
            eligible = [a for a in pool.stages["code"] if state[a]["sessions"] < MAX_TOKEN_SESSIONS - 1]
            if not eligible or target < self.manager_min_tokens or not pending - seen:
                return True
            seen.update(pending)
            agent = min(eligible, key=lambda a: (support_spend[a], a))
            grants = {agent: target + pool.reserve}
            before = grant("support", grants, {agent: len(pending)}, work_targets={agent: target})
            self.stage_limits[agent] = before[agent] + target
            ok = self._support_session(broker, endpoint, agent, state, target, number)
            remaining, charge = settle("support", grants, before)
            support_spend[agent] += charge[agent]
            targets[agent] += target
            broker.tool_budget = max(0, broker.tool_budget - charge[agent])
            return ok

        support_spend = dict.fromkeys(self.researchers, 0)
        remaining, number, reason = self.team_tokens, 0, "session_failure"
        scored = set()
        while True:
            number += 1
            future = max(0, rounds - number)
            self._on_round_open(broker, number)
            ceilings, self.direct_targets = pool.director_grants(remaining, future)
            if self.developer_tools:
                seen = set()
                broker.tool_budget = 0
                slack = remaining - sum(ceilings.values()) - future * pool.minimum_cycle - len(self.researchers) * pool.floor
                broker.tool_maximum = max(0, min(slack - pool.reserve, sum(pool.managers.values())))
                if broker.tool_maximum < self.manager_min_tokens:
                    broker.tool_maximum = 0
            before = grant("direct", ceilings, {}, work_targets=self.direct_targets, response_reserve=pool.reserve)
            ok = self._before_round(broker, endpoint, number, state)
            remaining, _ = settle("direct", ceilings, before)
            if not ok:
                break
            broker.open_round(number)
            targets = dict.fromkeys(self.researchers, 0)
            broker.open_allocations(targets, dict(targets))
            for index, stage in enumerate(self.rules.stages):
                protected = future * pool.minimum_cycle + pool.floor * sum(
                    len(pool.stages[s]) for s in self.rules.stages[index + 1:])
                if self.developer_tools:
                    if not service(protected + len(pool.stages[stage]) * pool.floor):
                        ok = False
                        break
                    broker.tool_waiters.clear()
                    broker.can_pause = broker.tool_budget >= self.manager_min_tokens
                handed = broker.open_step(stage, number)
                inbox = {a: len(broker.pipeline.inbox[a]) for a in handed
                         if state[a]["sessions"] < MAX_TOKEN_SESSIONS}
                hold = 0
                if self.developer_tools and broker.tool_budget >= self.manager_min_tokens:
                    hold = min(broker.tool_budget + pool.reserve,
                               max(0, remaining - protected - len(inbox) * pool.floor))
                grants = pool.grants(remaining - hold, stage, inbox, future)
                for agent in handed:
                    if agent not in grants:
                        stop = "session_limit" if agent not in inbox else "insufficient_reserve"
                        broker.log("rolling_stop", round=number, stage=stage, agent=agent, reason=stop, remaining=0)
                for agent, amount in grants.items():
                    targets[agent] += amount
                before = grant(stage, grants, inbox)
                playing = [(i, a) for i, a in enumerate(self.researchers) if a in grants]
                self._play_round(broker, endpoint, number, playing, directions, grants, state)
                remaining, charged = settle(stage, grants, before)
                if self.developer_tools:
                    broker.can_pause = False
                if self.developer_tools and broker.tool_waiters and not any(
                        s["error"] or (s["last"] and s["last"].status not in GOOD_STATUSES) for s in state.values()):
                    # A requester may leave a session early. Keep its unused allocation,
                    # dispatch support once and resume from its own notes, with no polling.
                    resume = {a: grants[a] - charged[a] for _, a in playing if a in broker.tool_waiters
                              and broker.step_work_left(a) and state[a]["sessions"] < MAX_TOKEN_SESSIONS
                              and grants[a] - charged[a] >= CONTINUE_MIN_TOKENS}
                    ok = service(protected + sum(resume.values()))
                    broker.tool_waiters.clear()
                    if ok and resume and sum(resume.values()) + protected <= remaining:
                        before = grant(stage, resume, inbox, resumed=True)
                        returning = [(i, a) for i, a in playing if a in resume]
                        self._play_round(broker, endpoint, number, returning, directions, resume, state)
                        remaining, more = settle(stage, resume, before)
                        for a in more:
                            charged[a] += more[a]
                unfinished = sum(broker.step_work_left(a) and grants[a] - charged[a] < CONTINUE_MIN_TOKENS
                                 for a in grants)
                broker.close_step(stage, number)
                pool.observe(stage, grants, charged, unfinished)
                if not ok or any(entry["error"] or (entry["last"] and entry["last"].status not in GOOD_STATUSES)
                       for entry in state.values()):
                    ok = False
                    break
            broker.finish_round()
            for a in self.researchers:
                entry = state[a]
                entry["round_charged"].append(charged_tokens(entry["totals"]) - sum(entry["round_charged"]))
            broker.log("round_budgets", round=number, targets=targets,
                       charged={a: state[a]["round_charged"][-1] for a in self.researchers})
            if not ok or not self._after_round(broker, endpoint, number, state):
                break
            current = {r["id"] for r in broker.trials if r["round"] == number and r["status"] == "accepted"
                       and not r.get("same_round_duplicate_of")}
            produced = len(current - scored)
            scored.update(current)
            if number < rounds:
                if remaining < future * pool.minimum_cycle:
                    reason = "insufficient_for_planned_rounds"
                    break
                continue
            if not self.roll_until_spent:
                reason = "planned_rounds_complete"
                break
            reason = pool.extension_stop(remaining, {a: s["sessions"] for a, s in state.items()}, produced)
            if reason:
                break
            broker.log("rolling_extend", round=number + 1, remaining=remaining, minimum=pool.minimum_cycle,
                       new_scored=produced)

        broker.log("rolling_close", rounds=broker.round, remaining=remaining, reason=reason)
        idle = tuple(a for a, entry in state.items() if entry["last"] is None and entry["error"] is None)
        return self._finish_token_team(broker, state, direction_keys, idle=idle)
