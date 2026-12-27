"""Scripted seats exercise real report files, FIFO delivery and a low-cost opening round."""
from dataclasses import replace

from orchestrator.org.codex import PipedScriptedOrg
from .reports import INSUFFICIENT


class MatrixScripted(PipedScriptedOrg):
    def _worker(self, session, tool):
        record = super()._worker(session, tool)
        ref = record["fresh"].get("result", {}).get("factor_id")
        name = f"REPORT-{session.round}.json"
        self._write(session, name, dict(
            round=session.round, headline=f"Synthetic ranking for {session.agent}",
            finding="Ranking scored on fixture data only" if ref else INSUFFICIENT,
            decision="continue" if ref else "blocked", ref=ref,
            next="Check stability under a different synthetic ranking", ask="None"))
        record["report"] = tool("report", name)
        return record

    def run(self, session, request):
        result = super().run(session, request)
        if session.phase == "direct" and session.brief["for_round"] == 1:
            spent = min(result.tokens["charged_tokens"], 30_000)
            return replace(result, tokens={"total_tokens": spent, "charged_tokens": spent}, status="ok")
        return result
