"""Replay Lab V2 messages, deliveries, job references and costs without running seat code."""
from collections import Counter
import json
from pathlib import Path

from orchestrator.events import read_events
from qrbase.artifacts import json_bytes, write_json
from .meeting import Meeting


WORKERS = tuple(f"r{i:02}" for i in range(1, 9))
STAGES = ("direct", "first", "midpoint", "seminar", "second", "closing")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b, message):
    require(json_bytes(a) == json_bytes(b), message)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe receipt: {path.name}")
    return json.loads(path.read_bytes())


class Replay:
    def __init__(self, trial):
        self.trial = trial
        self.meet = Meeting(WORKERS)
        self.active, self.jobs = {}, {}
        self.labels, self.windows, self.deliveries = set(), set(), set()
        self.reviews, self.proofs, self.costs = {}, {}, []
        self.base = self.folds = self.advice = None

    def start(self, e):
        m = self.meet
        phase, agent, label = e["phase"], e["agent"], e["session"]
        number = e["round"] + int(phase == "direct")
        require(agent not in self.active and label not in self.labels and phase in
                ("research", "direct", "midpoint", "seminar", "closing"), "Invalid session")
        require(isinstance(label, str) and label not in ("", ".", "..") and Path(label).name == label,
                "Invalid session path")
        folder = self.trial / "sessions" / label
        require(not folder.is_symlink(), "Invalid session directory")
        brief = read(folder / "brief.json")
        prompt = folder / "prompt.txt"
        require(prompt.is_file() and not prompt.is_symlink(), "Missing model prompt")
        same(json.loads(prompt.read_text().rsplit("\n\n", 1)[-1]), brief, "Prompt and brief differ")
        if phase != "research":
            require(not self.active, "Overlapping meeting and research sessions")
        if phase == "direct":
            if number != m.round:
                m.reset(number)
                self.reviews[number] = {}
                self.advice = None
                self.folds = brief["reference_folds"]
            require(agent == "pi" and m.stage == "first" and (number, "first") not in self.windows,
                    "Out of order opening")
            same(brief["previous_feedback"], m.feedback, "Previous PI review missing at opening")
            same(brief["reference_folds"], self.folds, "Reference changed")
        else:
            require(number == m.round and self.advice is not None, "Missing opening")
            if phase == "research":
                require(agent in WORKERS and (number, m.stage) in self.windows
                        and agent not in m.reports, "Research outside work period")
                same(brief["org"]["advice"], [{"from": "pi", "round": number, "text": self.advice[agent]}],
                     "Opening advice not delivered")
            else:
                if m.stage != phase:
                    m.stage = phase
                require(agent == (m.speaker if phase == "seminar" else "pi"), "Wrong meeting participant")
                if phase in ("midpoint", "closing"):
                    require(set(m.reports) == set(WORKERS), f"Incomplete reports before {phase}")
            expected = m.brief(agent)
            expected["opening_scopes"] = {a: self.advice[a][:100] for a in WORKERS}
            if phase == "research":
                expected["reference"] = {**self.base, "folds": self.folds}
            if phase in ("midpoint", "closing"):
                expected["verified_jobs"] = self.proofs.copy()
            same(brief["meeting"], expected, f"Meeting material not delivered as recorded: {label}")
            if m.stage == "second":
                self.deliveries.add((number, agent))
        self.labels.add(label)
        self.active[agent] = dict(session=label, round=number, phase=phase,
                                  stage="direct" if phase == "direct" else m.stage, seen=phase == "direct")

    def session_event(self, e):
        row = self.active[e["agent"]]
        require(row["round"] == e["round"] + int(row["phase"] == "direct")
                and row["phase"] == e["phase"] and row["session"] == e.get("session", row["session"])
                and row["seen"], "Session receipt mismatch")
        return row

    def job(self, e):
        key, kind = e["job"], e["type"]
        if kind == "job_queued":
            row = self.session_event(e)
            require(row["phase"] == "research" and key not in self.jobs, "Unexpected job")
            self.jobs[key] = dict(agent=e["agent"], round=e["round"], stage=row["stage"], action=e["action"],
                                  status=kind)
            return
        job = self.jobs[key]
        require(e["phase"] == "research" and job["agent"] == e["agent"] and job["round"] == e["round"],
                "Wrong job owner")
        if kind in ("submit", "quick", "evaluate"):
            require(kind == job["action"] and "request" not in job, "Inconsistent job action")
            job["request"] = kind
            if kind == "submit":
                job["factor"] = e["factor_id"]
        else:
            previous = "job_queued" if kind == "job_started" else "job_started"
            require(job["status"] == previous and job["action"] == e["action"], "Job lifecycle mismatch")
            job["status"] = kind

    def message(self, e):
        m, agent, phase = self.meet, e["agent"], e["phase"]
        self.session_event(e)
        proof = e["proof"]
        payload = m.accept(agent, phase, e["payload"])
        same(payload, e["payload"], "Unexpected message contents")
        if phase == "research" and payload["ref"] is not None:
            require(isinstance(proof, dict) and isinstance(proof.get("metrics"), dict), "Missing evidence")
            job = self.jobs[proof["job"]]
            require(job["status"] == "job_finished" and job["agent"] == agent and job["round"] == m.round
                    and job["stage"] == m.stage and job["request"] == proof["action"]
                    and payload["ref"] in (proof["job"], job.get("factor")), "Unverified work reference")
        else:
            require(proof is None, "Unexpected work evidence")
        review = self.reviews[m.round]
        if phase == "research":
            self.proofs[agent] = proof
            review.setdefault(m.stage, {})[agent] = dict(seq=e["seq"], report=payload, proof=proof)
        else:
            review[phase] = dict(seq=e["seq"], **payload)

    def consume(self, e):
        kind, agent, m = e["type"], e.get("agent"), self.meet
        if kind == "team_base":
            self.base = {key: e[key] for key in ("factor_ids", "cv_pnl_bps", "cv_se_bps")}
        elif kind == "directions":
            require(agent == "pi" and self.active[agent]["phase"] == "direct" and e["round"] == m.round
                    and e["binds"] is False, "Unexpected advice")
            self.advice = e["given"]
        elif kind == "lab_window":
            require(not self.active and e["round"] == m.round and set(self.advice or {}) == set(WORKERS)
                    and set(e["work"]) == set(WORKERS), "Incomplete opening or work window")
            if e["stage"] == "second":
                m.stage = "second"
            require(e["stage"] == m.stage and (m.round, m.stage) not in self.windows,
                    "Unexpected work window")
            self.windows.add((m.round, m.stage))
            self.proofs = {}
        elif kind == "session_started":
            self.start(e)
        elif kind == "lab_brief":
            row = self.active[agent]
            view = m.brief(agent)
            require(not row["seen"] and row["stage"] == e["stage"] == m.stage and e["round"] == m.round
                    and e["speaker"] == m.speaker and e["has_talk"] is bool(m.talk)
                    and e["feedback_stage"] == view.get("feedback_stage")
                    and e["feedback_round"] == view.get("feedback_round") and e["folds"] == len(self.folds),
                    "Missing or mismatched delivery receipt")
            row["seen"] = True
        elif kind in ("job_queued", "job_started", "job_finished", "job_failed", "submit", "quick", "evaluate"):
            self.job(e)
        elif kind == "lab_message":
            self.message(e)
        elif kind == "session_ended":
            row = self.session_event(e)
            tokens = e["tokens"]
            raw, charged = tokens["total_tokens"], tokens["charged_tokens"]
            require(type(raw) is int and type(charged) is int and 0 <= charged <= raw, "Invalid session spend")
            self.costs.append(dict(session=e["session"], round=row["round"], stage=row["stage"], agent=agent,
                                   raw_tokens=raw, charged_tokens=charged))
            del self.active[agent]


def total(costs):
    result = Counter(dict(sessions=0, raw_tokens=0, charged_tokens=0))
    for row in costs:
        result.update(sessions=1, raw_tokens=row["raw_tokens"], charged_tokens=row["charged_tokens"])
    return dict(result)


def report(trial: Path, out: Path) -> dict:
    trial, out = Path(trial), Path(out)
    meta = read(trial / "trial.json")
    adapter = meta["adapter"]
    simulated = "Scripted" in adapter or adapter == "FakeAdapter"
    require(meta["rounds"] == 2 and not (trial / "sessions").is_symlink(), "Expected two Lab rounds")
    replay = Replay(trial)
    started = finished = False
    for event in read_events(trial / "events.jsonl"):
        if event["type"] == "trial_started":
            require(not started and event["adapter"] == adapter, "Trial adapter mismatch")
            started = True
        elif event["type"] == "trial_finished":
            require(started and not finished, "Unexpected trial finish")
            finished = True
        else:
            replay.consume(event)
    m = replay.meet
    require(finished and not replay.active and m.round == 2 and m.stage == "closing" and m.reviewed
            and len(replay.windows) == 4 and len(replay.deliveries) == 16, "Incomplete Lab meetings")
    results = read(trial / "summary.json")
    totals = total(replay.costs)
    for k in ("raw_tokens", "charged_tokens"):
        require(totals[k] == results["total_tokens" if k == "raw_tokens" else k], "Meeting spend mismatch")
    by_stage = {stage: total(r for r in replay.costs if r["stage"] == stage) for stage in STAGES}
    invitations = [record["midpoint"]["speaker"] for record in replay.reviews.values()]
    reviews = [record[phase] for record in replay.reviews.values() for phase in ("midpoint", "closing")]
    summary = dict(status="verified", verified=True, simulated=simulated, rounds=m.round, **totals,
                   by_stage=by_stage, reports=sum(len(record[stage]) for record in replay.reviews.values()
                                                  for stage in ("first", "second")),
                   assessments=sum(len(r["feedback"]) for r in reviews), deliveries=len(replay.deliveries),
                   seminars=sum("seminar" in record for record in replay.reviews.values()),
                   declined=invitations.count(None), speakers=invitations)
    write_json(out / "reviews.json", replay.reviews)
    write_json(out / "sessions.json", replay.costs)
    write_json(out / "summary.json", summary)
    return summary
