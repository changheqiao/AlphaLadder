"""Synthetic participants, using the same FIFO command channel and meeting rules."""
from orchestrator.org.codex import PipedScriptedOrg


class LabScripted(PipedScriptedOrg):
    def _send(self, session, tool, **fields):
        meeting = session.brief["meeting"]
        data = dict(round=meeting["round"], stage=meeting["stage"], **fields)
        return tool("lab", self._write(session, "meeting.json", data))

    def _worker(self, session, tool):
        record = super()._worker(session, tool)
        result = record["fresh"].get("result", {})
        ref = result.get("factor_id")
        record["report"] = self._send(
            session, tool, hypothesis=f"Different synthetic rank for {session.agent}",
            evidence="Checked generated ranking" if ref else "Insufficient evidence", ref=ref,
            next="Check an alternative mechanism", response="Checked my own assigned direction")
        return record

    def _manager(self, session, tool):
        if session.phase == "direct":
            return super()._manager(session, tool)
        meeting = session.brief["meeting"]
        if session.phase == "seminar":
            return self._send(session, tool, ref=meeting["own_report"]["ref"],
                              method="Check each validation fold", evidence="Synthetic control",
                              limits="Fixture only", avoid="Use a different underlying signal")
        reports = meeting["reports"]
        feedback = {}
        eligible = []
        for agent in self.researchers:
            if reports.get(agent, {}).get("ref"):
                eligible.append(agent)
            feedback[agent] = dict(assessment="negative" if agent in eligible else "insufficient",
                                   comment=f"Check stability for {agent}", direction=f"Research alternative {agent}")
        invitation = {}
        if session.phase == "midpoint":
            if not eligible:
                raise ValueError("Synthetic seminar needs a scored report")
            invitation = dict(speaker=eligible[(session.round - 1) % len(eligible)],
                              reason="Teach the method for ruling out unstable hypotheses")
        return self._send(session, tool, feedback=feedback, **invitation)

    researchers = tuple(f"r{i:02d}" for i in range(1, 9))
