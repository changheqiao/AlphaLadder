"""Two protected research windows per round, with an actual PI and guest turn."""
import shlex
import sys

from orchestrator.directions import assign
from orchestrator.scheduler import GOOD_STATUSES, charged_tokens
from research_runtime.host.team import PROJECT, ResearchScheduler
from . import prompts
from .broker import MEETING_PHASES


def window_target(balance, target, reserve, minimum, first):
    """Keep the talk and a second work window possible for every potential speaker."""
    protected = reserve + (2 * (minimum + reserve) if first else 0)
    work = min(target // 2 if first else target, balance - protected)
    if work < minimum:
        raise ValueError("Missing protected research or seminar allowance")
    return work


def used(state, agent):
    return charged_tokens(state[agent]["totals"])


class LabScheduler(ResearchScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.template.name != "lab" or not self.adaptive or self.binding != "hard"
                or set(self.rules.managers) != {"pi"} or self.rules.allocator or self.rules.stages):
            raise ValueError("Expected adaptive Lab hard")
        pool = self.adaptive
        pool.floor = max(pool.floor, 3 * (pool.reserve + self.manager_min_tokens))
        if min(pool.limits[a] for a in self.researchers) < self.config.rounds * pool.floor:
            raise ValueError("Cannot protect both work periods and seminar in every round")
        self.starters = {a: item[1] if item else None for a, item in zip(
            self.researchers, assign(self.config.division, self.config.n, self.config.seed), strict=True)}

    def _phases(self, agent, after=0, closed=False):
        # The native release hook passes closed=True just after opening advice.
        return max(0, 3 * (self.config.rounds - after) - int(closed))

    def _make_broker(self):
        if self.tools_dir:
            client = self.tools_dir / "qr-lab"
            client.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(PROJECT))} exec '
                              f'{shlex.quote(sys.executable)} -m lab_v2.client "$@"\n')
            client.chmod(0o700)
        return super()._make_broker()

    def _prompt_text(self, agent, phase=None):
        if phase in MEETING_PHASES:
            return prompts.phase_prompt(phase)
        return super()._prompt_text(agent, phase)

    def _seat_brief(self, broker, agent, phase):
        if phase in MEETING_PHASES:
            return {"phase": phase, "meeting": broker.meeting_view(agent),
                    "adaptive": {"response_reserve": self.adaptive.reserve}}
        brief = super()._seat_brief(broker, agent, phase)
        if phase == "direct":
            brief.update(starting_points=self.starters, previous_feedback=broker.meeting.feedback,
                         reference_folds=broker.folds)
        return brief

    def _brief_extra(self, broker, agent):
        return {**super()._brief_extra(broker, agent), "meeting": broker.meeting_view(agent)}

    def _before_round(self, broker, endpoint, number, state):
        broker.meeting.reset(number)
        if not super()._before_round(broker, endpoint, number, state):
            return False
        broker.scope = {}
        for a in self.researchers:
            advice = broker.directives.advice_for(a, number)
            if not advice:
                raise ValueError(f"Missing Lab opening advice to {a}")
            broker.scope[a] = advice[0]["text"][:100]
        return True

    def _progress_counter(self, broker, agent):
        check = super()._progress_counter(broker, agent)

        def continue_work(*args):
            if agent in broker.meeting.reports:
                return False
            return check(*args)
        return continue_work

    def _meeting(self, broker, endpoint, number, state, phase):
        meet = broker.meeting
        meet.stage = phase
        speaker_turn = phase == "seminar"
        agent = meet.speaker if speaker_turn else "pi"
        if speaker_turn:
            # The speaker is an existing researcher. Reserve is already inside that
            # researcher's active grant. Never charge a second copy to the PI.
            self.adaptive.targets[agent] = self.manager_min_tokens

        def done():
            return meet.talk is not None if speaker_turn else meet.reviewed

        try:
            ok = self._manager_phase(broker, endpoint, agent, phase, number, state, done, 1)
        finally:
            if speaker_turn:
                del self.adaptive.targets[agent]
        if not ok or not done():
            raise ValueError(f"Missing {phase} delivery from {agent}") from state[agent]["error"]
        if speaker_turn:
            # Native worker settlement computes the whole round from the session ledger.
            state[agent]["round_charged"].pop()

    def _play_round(self, broker, endpoint, number, playing, directions, targets, state, announced=None):
        if {a for _, a in playing} != set(self.researchers):
            raise ValueError("Cannot schedule a full Lab meeting")
        outer = self.active_limits.copy()
        starts = {a: used(state, a) for a in self.researchers}
        reserve = self.adaptive.reserve
        for first in (True, False):
            if not first:
                broker.meeting.stage = "second"
            work = {}
            for a in self.researchers:
                current = used(state, a)
                work[a] = window_target(outer[a] - current, targets[a] - (current - starts[a]),
                                        reserve, self.manager_min_tokens, first)
                broker.work_limits[a] = (current, work[a])
                self.active_limits[a] = current + work[a] + reserve
            broker.log("lab_window", round=number, stage=broker.meeting.stage, work=work,
                       caps=dict(self.active_limits), round_caps=outer)
            try:
                super()._play_round(broker, endpoint, number, playing, directions, work, state, announced=work)
                for a in self.researchers:
                    if state[a]["error"] or state[a]["last"].status not in GOOD_STATUSES:
                        raise ValueError(f"Research session failed for {a}") from state[a]["error"]
                    if used(state, a) > self.active_limits[a]:
                        raise ValueError(f"Work period overrun for {a}")
            finally:
                self.active_limits = outer.copy()
            if first:
                self._meeting(broker, endpoint, number, state, "midpoint")
                if broker.meeting.speaker:
                    self._meeting(broker, endpoint, number, state, "seminar")

    def _after_round(self, broker, endpoint, number, state):
        self._meeting(broker, endpoint, number, state, "closing")
        charges = state["pi"]["round_charged"]
        charges[-3:] = [sum(charges[-3:])]
        return super()._after_round(broker, endpoint, number, state)
