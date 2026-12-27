"""Preserve V3 metering. A normal exit can yield an idea seat's remaining grant."""
import shlex
import sys

from functional_v3.host.broker import FocusBroker
from functional_v3.host.team import FocusScheduler, ScriptedRehearsal
from research_runtime.host.team import PROJECT
from .continuity import Continuity
from .idle import IdleLedgerMixin
from .rights import ReviewRights


class EvidenceBroker(Continuity, ReviewRights, FocusBroker):
    pass


class EvidenceScheduler(IdleLedgerMixin, FocusScheduler):
    def _make_broker(self):
        if self.tools_dir:
            path = self.tools_dir / "qr-path"
            path.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(PROJECT))} exec '
                            f'{shlex.quote(sys.executable)} -m functional_v4.client "$@"\n')
            path.chmod(0o700)
        return super()._make_broker()

    def _meta(self):
        meta = super()._meta()
        meta["org"]["functional_v4"] = dict(private_path=True, negative_reviews_per_validator=4)
        return meta

    def _seat_brief(self, broker, agent, phase):
        data = super()._seat_brief(broker, agent, phase)
        if phase == "direct":
            data["v4_review"] = broker.review_totals.get(broker.round, {})
        return data

    def _progress_counter(self, broker, agent):
        inherited = super()._progress_counter(broker, agent)
        if self._role(agent) != "idea":
            return inherited

        def check(result, left, target, sessions):
            # All reserve, tool, failure and no-progress protections retain priority.
            if not inherited(result, left, target, sessions):
                return False
            if result.status != "ok":
                return True
            saved = broker.paths.get(agent, {})
            label = result.transcript.parent.name
            decision = saved.get("decision") if saved.get("session") == label else None
            broker.log("v4_continuation", agent=agent, round=broker.round, session=label,
                       decision=decision, renewed=decision == "resume", remaining=left)
            if decision == "resume":
                return True
            broker.log("rolling_stop", agent=agent, round=broker.round, stage="idea",
                       reason="proposer_finished" if decision else "normal_exit", remaining=left,
                       completed=broker.step_progress(agent))
            return False

        return check


class ScriptedEvidence(ScriptedRehearsal):
    """Fixture only. Exercise dissent, source lookup and independent scoring via a real FIFO."""
    def _stage_worker(self, session, tool, number, first, salt):
        org = session.brief["org"]
        role = org["seat"]
        if role == "idea":
            state = super()._stage_worker(session, tool, number, first, salt)
            assert "refused" not in state["handover"], state["handover"]
            tool("path", "resume" if self.early and first else "finish",
                 f"Private finding for {session.agent} in {number}", "Exclude the prior proxy", "Study participation")
            return state
        if role == "code":
            return super()._stage_worker(session, tool, number, first, salt)
        rows = org["inbox"]
        if role == "test":
            results = {}
            for i, row in enumerate(rows):
                fid = row["id"]
                defect = i == 2
                if defect:
                    tool("context", fid, "--source", f"test-{salt}-{i}.py")
                else:
                    tool("context", fid)
                results[fid] = dict(result="fail" if i == 0 or defect else "pass",
                                    integrity="defect" if defect else "clear",
                                    hypothesis="contradicted" if not i else "supported",
                                    statistics="strong", marginal="positive",
                                    note=f"Fixture evidence for {fid[:8]}")
            if results:
                tool("handover", self._write(session, "results.json", {"results": results}))
            return results
        votes = {}
        for i, row in enumerate(rows):
            fid = row["id"]
            if row["contested"]:
                tool("context", fid, "--source", f"review-{salt}-{i}.py")
                job = tool("evaluate", fid, "--wait")
                if job["status"] != "done":
                    raise RuntimeError("Scripted review did not finish")
            approve = not row["contested"] or session.agent == "r07"
            votes[fid] = dict(vote="approve" if approve else "reject", reason=f"Independent review of {fid[:8]}")
        if votes:
            tool("vote", self._write(session, "votes.json", {"votes": votes}))
        return votes
