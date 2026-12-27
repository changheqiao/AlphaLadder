"""Only the PI gets individual reports. The seminar is the public method handoff."""
import secrets

from orchestrator.broker import Session
from research_runtime.host.progress import ResearchBroker
from .meeting import Meeting


MEETING_PHASES = {"midpoint", "seminar", "closing"}


class LabBroker(ResearchBroker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meeting = Meeting(self.researchers)
        self.refs = {}
        self.folds = []
        self.scope = {}
        self.report_notices = set()

    def set_team_base(self, ids, score):
        super().set_team_base(ids, score)
        # Publish only the existing development CV aggregates. No extra evaluation.
        self.folds = [{k: fold[k] for k in ("valid_start", "valid_end", "days", "pnl_bps", "se_bps")}
                      for fold in (score or {}).get("folds", [])]
        if ids and not self.folds:
            raise ValueError("Missing reference folds")

    def open_session(self, agent, phase, budget, **kwargs):
        if phase not in MEETING_PHASES:
            return super().open_session(agent, phase, budget, **kwargs)
        # These short meetings have neither a scoring view nor access to live submissions.
        with self.lock:
            expected = self.meeting.speaker if phase == "seminar" else "pi"
            if (phase != self.meeting.stage or agent != expected or self.sessions
                    or self.meeting.round != self.round or self.round_open != (phase != "closing")):
                raise ValueError("Out-of-turn Lab meeting")
            token = secrets.token_urlsafe(32)
            self.last_session_actions[agent] = 0
            self.sessions[token] = Session(agent, phase, budget, self.round, {}, [], {}, **kwargs)
            self.log("session_started", agent=agent, phase=phase, round=self.round, budget_usd=budget,
                     token_budget=kwargs["token_budget"], session=kwargs["label"])
            return token

    def brief(self, token, assignment=None):
        if self.sessions[token].phase in MEETING_PHASES:
            return {}
        return super().brief(token, assignment)

    def work_balance(self, agent, used):
        start, target = self.work_limits[agent]
        return target, max(0, target - (used - start))

    def _enqueue(self, token, action, task):
        job = super()._enqueue(token, action, task)
        owner = self.sessions[token].agent
        self.refs[(self.round, self.meeting.stage, owner, job)] = (job, action)
        return job

    def proof(self, agent, stage, ref):
        if ref is None:
            return None
        if not isinstance(ref, str) or (self.round, stage, agent, ref) not in self.refs:
            raise ValueError("Use your own completed job or submitted factor in this work period")
        job, action = self.refs[self.round, stage, agent, ref]
        future = self.jobs[job][1]
        if not future.done() or future.cancelled() or future.exception() is not None:
            raise ValueError("Job has no completed score. Supply a different ref or null")
        result = future.result()
        metrics = {k: result[k] for k in ("pnl_bps", "se_bps", "ic", "days") if k in result}
        if isinstance(result.get("marginal"), dict):
            metrics["marginal_bps"] = result["marginal"].get("marginal_bps")
        return dict(job=job, action=action, metrics=metrics)

    def _call(self, token, session, action, data):
        if action == "lab_meeting":
            proof = None
            if session.phase == "research":
                proof = self.proof(session.agent, self.meeting.stage, data.get("ref"))
            payload = self.meeting.accept(session.agent, session.phase, data)
            self._act(session)
            self.log("lab_message", session=session.label, payload=payload, proof=proof, **self._actor(session))
            return {"accepted": True, "stage": self.meeting.stage, "round": self.round}
        if session.phase in MEETING_PHASES and (action != "budget" or data):
            raise ValueError("Meetings permit qr-lab and qr-budget only")
        if (session.phase == "research" and session.agent in self.meeting.reports
                and action in {"submit", "quick", "evaluate", "select", "post"}):
            raise ValueError("Report filed. End this work period now")
        result = super()._call(token, session, action, data)
        if action == "research_check":
            _, left = self.work_balance(session.agent, session.agent_used_before + session.used_tokens)
            key = (self.round, self.meeting.stage, session.agent)
            if session.agent in self.meeting.reports:
                result["reminder"] = "Lab report accepted. End the work period now."
            elif left <= 50_000:
                result["reminder"] = (f"Meeting due. {left} charged tokens left. File your "
                                      f"{self.meeting.stage} qr-lab report now and end the session.")
                if key not in self.report_notices:
                    self.report_notices.add(key)
                    self.log("lab_report_due", remaining=left, stage=self.meeting.stage, **self._actor(session))
        if action == "submit":
            key = (self.round, self.meeting.stage, session.agent)
            self.refs[(*key, result["factor_id"])] = (result["job"], action)
        return result

    def meeting_view(self, agent):
        meet = self.meeting
        view = meet.brief(agent)
        view["opening_scopes"] = self.scope
        if agent == "pi" and meet.stage in {"midpoint", "closing"}:
            period = "first" if meet.stage == "midpoint" else "second"
            view["verified_jobs"] = {a: self.proof(a, period, row["ref"]) for a, row in meet.reports.items()}
        if meet.stage in {"first", "second"}:
            view["reference"] = {**self.team_base, "folds": self.folds}
        self.log("lab_brief", round=meet.round, stage=meet.stage, agent=agent,
                 feedback_stage=view.get("feedback_stage"), feedback_round=view.get("feedback_round"),
                 speaker=view.get("speaker"), has_talk=bool(view.get("talk")), folds=len(self.folds))
        return view
