"""Capture agent submissions on their own authenticated channel and route at round close."""
from qrbase.artifacts import write_json
from research_runtime.host.progress import ResearchBroker
from .reports import validate


def _local(entry, authors):
    # Equal source shares one score, but the first author's rationale may be out of scope.
    local = [s for s in entry["submissions"] if s["agent"] in authors]
    return {**local[0], "submissions": local, "max_abs_corr": None,
            **{k: entry[k] for k in ("pnl_bps", "se_bps", "ic")}}


class MatrixBroker(ResearchBroker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reports = {}
        self.refs = {}
        self.notices = set()
        self.folds = {}

    def _scoped(self, library, agent, scope="template"):
        seen = super()._scoped(library, agent, scope)
        authors = self.rules.authors(agent, "library", scope)
        if authors is None:
            return seen
        return {key: _local(entry, authors) for key, entry in seen.items()}

    def scope_library(self, agent):
        return self._scoped(self.library, agent)

    def own_accepted(self, agent):
        return [_local(entry, {agent}) for entry in super().own_accepted(agent)]

    def set_scope_base(self, key, ids, score, number):
        super().set_scope_base(key, ids, score, number)
        fields = ("valid_start", "valid_end", "days", "pnl_bps", "se_bps")
        self.folds[key] = [{k: f[k] for k in fields} for f in (score or {}).get("folds", [])]

    def _enqueue(self, token, action, task):
        job = super()._enqueue(token, action, task)
        seat = self.sessions[token]
        if seat.phase == "research":
            self.refs[seat.round, seat.agent, job] = (job, action)
        return job

    def proof(self, number, agent, ref):
        if ref is None:
            return None
        entry = self.refs.get((number, agent, ref))
        if entry is None:
            raise ValueError("Use your own job or submitted factor from this round")
        job, action = entry
        future = self.jobs[job][1]
        if not future.done() or future.cancelled() or future.exception() is not None:
            raise ValueError("Report evidence must have a completed score")
        value = future.result()
        # No time series, position arrays, source, or IDs of other authors.
        metrics = {k: value[k] for k in ("pnl_bps", "se_bps", "ic", "days", "rank_ic", "rank_ic_se")
                   if type(value.get(k)) in (float, int)}
        if isinstance(value.get("marginal"), dict):
            for k in ("marginal_bps", "marginal_se_bps"):
                if type(value["marginal"].get(k)) in (float, int):
                    metrics[k] = value["marginal"][k]
        return dict(job=job, action=action, metrics=metrics)

    def _file(self, session, data):
        number, agent = session.round, session.agent
        if (session.phase != "research" or agent not in self.rules.workers or not self.round_open
                or self.round != number):
            raise ValueError("Only researchers working in the open round may file a report")
        payload = validate(data, number)
        proof = self.proof(number, agent, payload["ref"])
        current = self.reports.get((number, agent))
        if current and payload == current["payload"]:
            return dict(accepted=True, revision=current["revision"], unchanged=True)
        revision = current["revision"] + 1 if current else 1
        record = dict(agent=agent, revision=revision, payload=payload, proof=proof)
        write_json(self.directory / "reports" / f"round-{number}" / f"{agent}.json", record)
        self.reports[number, agent] = record
        self.log("research_report", session=session.label, revision=revision, payload=payload,
                 proof=proof, **self._actor(session))
        # A summary is a handoff. It cannot reset research stall counters or buy a new session.
        return dict(accepted=True, round=number, revision=revision, proof=proof)

    def _call(self, token, session, action, data):
        if action == "research_report":
            return self._file(session, data)
        result = super()._call(token, session, action, data)
        agent = session.agent
        if session.phase == "research" and action == "submit":
            self.refs[session.round, agent, result["factor_id"]] = (result["job"], action)
        used = session.agent_used_before + session.used_tokens
        if action == "budget" and session.phase == "direct":
            result["management_budget"] = self.manager_pool.view(agent, used)
        if action == "research_check":
            target, left = self.work_balance(agent, used)
            key = session.round, agent
            due = "closing" if left <= max(60_000, target // 5) else "first"
            if ((due == "closing" or (key not in self.reports and left <= target * .65))
                    and (key, due) not in self.notices):
                self.notices.add((key, due))
                instruction = "Update if conclusions changed" if key in self.reports else "File a short report now"
                text = f"{instruction} for both leads with qr-report REPORT-{session.round}.json. {left} tokens left."
                result["reminder"] = (result.get("reminder", "") + " " + text).strip()
                self.log("research_report_due", remaining=left, when=due, session=session.label, **self._actor(session))
        return result

    def packet(self, lead, number):
        if lead not in self.rules.directors or number > self.round or (self.round_open and number == self.round):
            raise ValueError("Only closed reports for this lead are available")
        return {a: self.reports[number, a] for a in self.rules.directs(lead) if (number, a) in self.reports}

    def finish_round(self):
        result = super().finish_round()
        for lead in self.rules.directors:
            reports = self.packet(lead, self.round)
            write_json(self.directory / "reports" / f"round-{self.round}" / f"{lead}.json", reports)
            self.log("reports_compiled", round=self.round, lead=lead, authors=sorted(reports),
                     missing=sorted(set(self.rules.directs(lead)) - reports.keys()))
        return result
