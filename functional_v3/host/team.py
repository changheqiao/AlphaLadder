"""Compose compact sessions with the existing stage allocator and hard meter."""
from contextlib import contextmanager
from copy import copy
import json
from pathlib import Path
import shlex
import sys
import tempfile

from orchestrator.org import rolling
from orchestrator.org.codex import PipedScriptedOrg
from research_runtime.host.team import PROJECT, ResearchScheduler
from .broker import short


class FocusPool(rolling.RollingPool):
    def grants(self, remaining, stage, inbox, future_rounds):
        # Apply the current director's preferences to this forecast only. Keep
        # the observed pressures, floors, future-cycle reserve and meter intact.
        view = copy(self)
        view.pressure = {s: p * self.weights.get(s, 1) for s, p in self.pressure.items()}
        return rolling.RollingPool.grants(view, remaining, stage, inbox, future_rounds)


class FocusScheduler(ResearchScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.developer_tools and self.pool and self.shared_runtime):
            raise ValueError("Functional V3 requires developer tools, rolling and shared runtime")
        self.pool = FocusPool(self.rules, self.seat_budgets, self.config.rounds, self.pool.reserve,
                              self.manager_min_tokens)
        self.pool.weights = {}

    def _before_round(self, broker, endpoint, number, state):
        ok = super()._before_round(broker, endpoint, number, state)
        self.pool.weights = broker.weights.get(number, {})
        broker.log("context_allocation", round=number, pressure=dict(self.pool.pressure),
                   weights={s: self.pool.weights.get(s, 1) for s in self.pool.stages}, floor=self.pool.floor)
        return ok

    def _make_broker(self):
        if self.tools_dir:
            client = self.tools_dir / "qr-context"
            client.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(PROJECT))} exec '
                              f'{shlex.quote(sys.executable)} -m functional_v3.client "$@"\n')
            client.chmod(0o700)
        return super()._make_broker()

    def _seat_brief(self, broker, agent, phase):
        brief = super()._seat_brief(broker, agent, phase)
        if phase == "direct":
            for key in ("library", "ledger", "board"):
                brief.pop(key, None)
            for entries in brief["standing"].values():
                for i, item in enumerate(entries):
                    # Copy first. The broker may renew the full standing direction.
                    entries[i] = {**item, "text": short(item["text"])}
            brief["research_summary"] = broker.research_summary()
            brief["rolling"].update(pressure=dict(self.pool.pressure), floor=self.pool.floor,
                                    weights=broker.weights.get(broker.round + 1, {}))
        return brief

    def _brief_extra(self, broker, agent):
        extra = super()._brief_extra(broker, agent)
        if self._role(agent) == "idea" and "private" in extra["research_tools"]:
            from functional_v3.seat import route_hint
            hints = extra["research_tools"]
            hints["private"] = route_hint(hints["private"])
        return extra

    def _workdir(self, agent):
        if agent not in self.rules.managers:
            return super()._workdir(agent)
        if agent not in self.workdirs:
            path = Path(tempfile.mkdtemp(prefix="qr-lead-")) / "work"
            path.mkdir()
            self.workdirs[agent] = path
        return self.workdirs[agent]

    @contextmanager
    def _isolated(self, agent, phase):
        if phase not in ("direct", "support"):
            yield
            return
        # These phases run exclusively at scheduler barriers, never alongside a worker.
        # Preserve the original code seat's research files and its lifetime token meter.
        work = self._workdir(agent)
        paths, baseline = self.protected_paths, self.baseline
        with tempfile.TemporaryDirectory(prefix="qr-desk-") as temp:
            try:
                self.protected_paths = (*paths, *(s.root for s in self.evaluator.market.stores))
                self.baseline = None
                if phase == "support":
                    self.protected_paths += (work.parent,)
                    self.workdirs[agent] = Path(temp) / "work"
                    self.workdirs[agent].mkdir()
                yield
            finally:
                self.workdirs[agent] = work
                self.protected_paths, self.baseline = paths, baseline

    def _session(self, broker, endpoint, phase, agent, budget, assignment=None, **kwargs):
        if kwargs.get("continuation"):
            kwargs["continuation"] = {k: v for k, v in kwargs["continuation"].items()
                                      if k not in {"my_factors", "my_nomination"}}
        with self._isolated(agent, phase):
            result = super()._session(broker, endpoint, phase, agent, budget, None, **kwargs)
        root = result.transcript.parent
        brief = json.loads((root / "brief.json").read_text())
        broker.log("context_dispatch", session=root.name, agent=agent, phase=phase, round=broker.round,
                   role="support" if phase == "support" else self._role(agent),
                   brief_chars=len(json.dumps(brief, ensure_ascii=False)),
                   prompt_chars=len((root / "prompt.txt").read_text()))
        return result


class ScriptedRehearsal(PipedScriptedOrg):
    """Exercise the actual per-seat FIFO client on the synthetic data path."""
    def _stage_worker(self, session, tool, number, first, salt):
        org = session.brief["org"]
        if org.get("my_ideas"):
            tool("context", org["my_ideas"][0]["item"])
        if org["inbox"]:
            row = org["inbox"][0]
            if "id" in row:
                tool("context", row["id"], "--source", f"review-{number}-{salt}.py")
            else:
                tool("context", row["item"])
        return super()._stage_worker(session, tool, number, first, salt)
