"""Research windows around a live, bounded, peer-created team."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from orchestrator.org.codex import PipedScriptedOrg
from orchestrator.org.rolling import split
from orchestrator.scheduler import GOOD_STATUSES, TIMEOUT_WITH_WORK, charged_tokens
from research_runtime.host.team import ResearchScheduler
from swarm import client
from .pool import Pool


class SwarmScheduler(ResearchScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.template.name != "swarm" or self.binding != "hard" or not self.adaptive
                or self.config.division != "open" or self.config.rounds != 2 or self.session_tokens
                or self.rules.binds() or self.rules.managers or self.rules.advisors):
            raise ValueError("Swarm needs equal open seats, shared adaptive funds and two research windows")

    def _make_broker(self):
        if self.tools_dir:
            client.install(self.tools_dir)
        broker = super()._make_broker()
        broker.swarm = Pool(broker, self.team_tokens, self.config.rounds, self.adaptive.reserve)
        return broker

    def _brief_extra(self, broker, agent):
        return {**super()._brief_extra(broker, agent), "swarm": broker.swarm_brief(agent)}

    def _meta(self):
        meta = super()._meta()
        meta["org"]["swarm"] = dict(initial_member=self.researchers[0], accounting="shared",
                                     seat_budgets="nominal only", max_active=self.jobs)
        return meta

    def _turn(self, broker, endpoint, grant, entry):
        agent = grant.agent
        used = charged_tokens(entry["totals"])
        continuation = None
        if entry["sessions"]:
            continuation = dict(session=entry["sessions"] + 1, tokens_used_before=used,
                                previous_session_ended=entry["last"].status,
                                my_factors=broker.own_submissions(agent), my_nomination=broker.nominations.get(agent))
        result = self._session(
            broker, endpoint, "research", agent, None, on_response=lambda: broker.swarm.responded(grant),
            token_budget=grant.hard, soft_budget=grant.target, continuation=continuation, agent_used=used,
            round_context={"number": broker.round, "of": self.config.rounds, "token_budget": grant.target})
        if result.status == "timeout" and broker.activity_in_last_session(agent):
            result = replace(result, status=TIMEOUT_WITH_WORK)
        return result

    def _run_window(self, broker, endpoint, state):
        pool = broker.swarm
        futures = {}

        def notify(_):
            with pool.changed:
                pool.changed.notify_all()

        # Reap under the same lock as spawn, peer wakeups and admission. Neither
        # the Agent nor a waiter needs to poll or hold a worker thread for a child.
        with ThreadPoolExecutor(max_workers=self.jobs) as executor, pool.changed:
            pool.begin()
            while True:
                for future in tuple(futures):
                    if not future.done():
                        continue
                    grant = futures.pop(future)
                    entry = state[grant.agent]
                    try:
                        result = future.result()
                        for key, value in result.tokens.items():
                            if isinstance(value, (int, float)):
                                entry["totals"][key] = entry["totals"].get(key, 0) + value
                        entry["sessions"] += 1
                        entry["cost"] += result.cost_usd
                        entry["last"] = result
                        pool.settle(grant, charged_tokens(result.tokens), result.status in GOOD_STATUSES)
                    except Exception as exc:
                        # Never release or recycle any unknown liability on an error.
                        pool.failed = True
                        entry["error"] = exc
                        pool.log("failed", agent=grant.agent, grant_id=grant.grant_id,
                                 error=type(exc).__name__)
                if len(futures) < self.jobs and (grant := pool.next_grant()):
                    agent = grant.agent
                    self.active_limits[agent] = pool.charged[agent] + grant.hard
                    future = executor.submit(self._turn, broker, endpoint, grant, state[agent])
                    futures[future] = grant
                    future.add_done_callback(notify)
                    continue
                if not futures:
                    return
                pool.changed.wait()

    def _run_token_team(self, broker, endpoint):
        keys = dict.fromkeys(self.researchers)
        state = {a: dict(totals={}, sessions=0, cost=0., round_charged=[], last=None, error=None)
                 for a in self.researchers}
        # Establish all private paths before the first session's deny list is built.
        # Empty directories confer no membership and incur no model spend.
        for agent in self.researchers:
            self._workdir(agent)
        broker.log("directions_assigned", division="open", seed=self.config.seed, directions=keys)
        broker.log("org_seats", template=self.template.name, binding=self.binding, team_tokens=self.team_tokens,
                   budgets=self.seat_budgets, accounting="nominal")
        pool = broker.swarm
        for number in range(1, self.config.rounds + 1):
            broker.open_round(number)
            self._on_round_open(broker, number)
            broker.open_allocations(dict.fromkeys(keys, 0), dict.fromkeys(keys, 0))
            self._run_window(broker, endpoint, state)
            broker.finish_round()
            if pool.failed:
                for entry in state.values():
                    if entry["error"]:
                        raise entry["error"]
                raise RuntimeError("Swarm dispatch failed")
            for a, entry in state.items():
                entry["round_charged"].append(pool.charged[a] - sum(entry["round_charged"]))
            unused = {a: 0 for a in self.researchers if a not in pool.offers}
            if unused:
                broker.log("adaptive_grant", round=number, hard=unused, targets=unused,
                           response_reserve=pool.reserve)
                broker.log("adaptive_settle", round=number, charged=unused, returned=unused, remaining=pool.free)
            broker.log("round_budgets", round=number, targets={a: pool.targets[a] for a in keys},
                       charged={a: s["round_charged"][-1] for a, s in state.items()})
        if pool.running or pool.free < 0 or pool.settled != sum(charged_tokens(s["totals"]) for s in state.values()):
            raise RuntimeError("Unreconciled Swarm charges")
        # The generic agent ledger needs the sum of closing balances to match
        # the original budget. Attribute residual team credit only after work ends.
        residual = split(pool.free, dict.fromkeys(keys, 1))
        self.active_limits = {a: pool.charged[a] + residual[a] for a in keys}
        pool.log("close", charged=pool.settled, remaining=pool.free, residual_attribution=residual)
        idle = [a for a in keys if state[a]["last"] is None]
        return self._finish_token_team(broker, state, keys, idle=idle)


class ScriptedSwarm(PipedScriptedOrg):
    """Only for fixtures. Recruit recursively through the same local command as the model."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{**kwargs, "subprocess_tools": True})

    def _worker(self, session, tool):
        capacity = session.brief["swarm"]["capacity"]
        if session.round == 1 and int(session.agent[1:]) < capacity:
            child = tool("swarm", "spawn", "Explore independently and recruit the next peer.")
            if child["replayed"]:
                raise ValueError("Duplicate scripted spawn")
        tool("swarm", "peers")
        tool("swarm", "send", "all", f"Researching from {session.agent}.")
        record = super()._worker(session, tool)
        tool("swarm", "inbox")
        tool("swarm", "rest")
        return record
