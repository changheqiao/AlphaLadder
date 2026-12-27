"""Resume the original initiator on voluntary quiescence under the broker lock."""
from collections import Counter
from dataclasses import replace

from orchestrator.org.codex import PipedScriptedOrg
from orchestrator.scheduler import MAX_TOKEN_SESSIONS
from swarm.host.api import SwarmBroker
from swarm.host.pool import Pool
from swarm.host.team import ScriptedSwarm, SwarmScheduler


WORK = ("quick", "submit", "evaluate")
INSTRUCTION = (
    "Everyone rested. You have been called back in the SAME round to organize further exploration. "
    "team_remaining and window_remaining are shared folded tokens just before this grant. "
    "The latter is available this round, including your grant. These are ceilings, not quotas. "
    "quick, submit and evaluate count this round's requests, not successful results. "
    "Review NOTES.md and team evidence, then organize a new wave of distinct research. "
    "Choose the directions and collaborators yourself. Use qr-swarm send rXX 'TEXT' to wake "
    "individual existing teammates. A broadcast cannot wake them. All eight places are filled. "
    "Avoid repeated checks of the same sets or minor parameter tweaks. Leave useful notes and "
    "yield when appropriate. Do not wait or poll for replies."
)


class RecallPool(Pool):
    def begin(self):
        self.voluntary = set()
        self.work = Counter()
        self.recall = None
        super().begin()

    def rest(self, agent):
        super().rest(agent)
        self.voluntary.add(agent)

    def wake(self, agent):
        super().wake(agent)
        if agent not in self.resting:
            self.voluntary.discard(agent)

    def next_grant(self):
        # The inherited scheduler settles completed futures and calls this method
        # under the same lock used for direct messages. A final rest alone is
        # insufficient: its sender may still incur charges or wake a peer.
        first = self.seats[0]
        if (self.failed or self.admitting is not None or self.running or self.ready
                or self.voluntary != self.resting or self.resting != self.members.keys()
                or len(self.members) != len(self.seats) or self.counts[first] >= MAX_TOKEN_SESSIONS):
            return super().next_grant()

        remaining = self.limit - self.settled
        if remaining < self.floor:
            return None
        previous, idle = self.recall, 0
        if previous and all(previous[k] == self.work[k] for k in WORK):
            idle = previous["idle_cycles"] + 1
        # Allow a coordination-only wave. Don't burn the pool on repeated
        # calls to rest without a single scoring request from any teammate.
        if idle >= 2:
            return None
        self.recall = dict(agent=first, grant_id=self.serial + 1, cycle=previous["cycle"] + 1 if previous else 1,
                           team_cap=self.total, settled=self.settled, team_remaining=self.total - self.settled,
                           window_remaining=remaining, target=min(self.quantum, remaining - self.reserve),
                           reserve=self.reserve, resting=sorted(self.resting), idle_cycles=idle,
                           **{k: self.work[k] for k in WORK})
        self.log("recall", **self.recall)
        self.wake(first)
        grant = super().next_grant()
        if (not grant or grant.agent != first or grant.grant_id != self.recall["grant_id"]
                or grant.target != self.recall["target"]):
            raise RuntimeError("Unmatched Swarm recall grant")
        return grant

    def recall_brief(self, agent):
        grant = self.running.get(agent)
        if self.recall and grant and self.recall["grant_id"] == grant.grant_id:
            return dict(self.recall, instruction=INSTRUCTION)


class RecallBroker(SwarmBroker):
    def log(self, event_type, **fields):
        with self.lock:
            super().log(event_type, **fields)
            if event_type in WORK:
                self.swarm.work[event_type] += 1


class RecallScheduler(SwarmScheduler):
    def _make_broker(self):
        broker = super()._make_broker()
        broker.swarm = RecallPool(broker, self.team_tokens, self.config.rounds, self.adaptive.reserve)
        return broker

    def _brief_extra(self, broker, agent):
        extra = super()._brief_extra(broker, agent)
        with broker.lock:
            if recall := broker.swarm.recall_brief(agent):
                extra["swarm"]["recall"] = recall
        return extra

    def _meta(self):
        meta = super()._meta()
        meta["org"]["swarm"]["recall"] = "all-rest-v1"
        return meta


class ScriptedRecall(ScriptedSwarm):
    """Fixture only. Leave enough simulated credit for a recall and a peer wake."""
    def run(self, session, request):
        result = super().run(session, request)
        if self.counts[session.agent, session.phase, session.round] == 1:
            cost = min(result.tokens["charged_tokens"], 500_000)
            return replace(result, status="ok", tokens=dict(total_tokens=cost, charged_tokens=cost))
        return result

    def _worker(self, session, tool):
        if self.counts[session.agent, session.phase, session.round] == 1:
            return super()._worker(session, tool)
        recall = session.brief["swarm"].get("recall")
        if recall and recall["cycle"] == 1:
            tool("swarm", "send", "r02", "Try another independent factor and report it.")
        record = PipedScriptedOrg._worker(self, session, tool)
        while tool("swarm", "inbox")["more"]:
            pass
        tool("swarm", "rest")
        return record
