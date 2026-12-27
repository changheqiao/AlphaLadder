"""Test evidence and bounded independent second looks in the Functional V4 profile.

Native handover results stay pass/fail. Reconsideration adds a factor only to a
validator's inbox. The original one-vote gate still decides library admission.
"""
from orchestrator.org.broker import Pipeline
from qrbase.artifacts import write_json


EVIDENCE = {
    "integrity": ("clear", "defect", "unknown"),
    "hypothesis": ("supported", "contradicted", "unknown"),
    "statistics": ("strong", "weak", "unknown"),
    "marginal": ("positive", "nonpositive", "unknown"),
}
SECOND_LOOKS_PER_VALIDATOR = 4


def review_queue(scored, results):
    """Map scores (factor ID to solo bp/day) and last filed reports to disjoint lists."""
    if not results.keys() <= scored.keys():
        raise ValueError("Test result without a score in this round")
    passed, excluded, eligible = [], [], []
    for key, result in results.items():
        if result["integrity"] == "defect":
            if result["result"] != "fail":
                raise ValueError("A confirmed implementation or timing defect must fail")
            excluded.append(key)
        elif result["result"] == "pass":
            passed.append(key)
        elif result["result"] == "fail":
            eligible.append(key)
        else:
            raise ValueError("Unexpected tester decision")

    def rank(key):
        report = results[key]
        return (("positive", "unknown", "nonpositive").index(report["marginal"]),
                ("strong", "unknown", "weak").index(report["statistics"]), -scored[key], key)

    eligible.sort(key=rank)
    limit = SECOND_LOOKS_PER_VALIDATOR * 2
    return dict(passed=sorted(passed, key=lambda k: (-scored[k], k)), reconsider=eligible[:limit],
                excluded=sorted(excluded), deferred=eligible[limit:], missing=sorted(scored.keys() - results.keys()))


class ReviewPipeline(Pipeline):
    def open_step(self, stage, score):
        if stage == "validation":
            # Deal the contiguous second-look block first, then passes. Sorting
            # the combined queue by solo score could put all appeals on one seat.
            return super().open_step(stage, self.review_priority.__getitem__)
        return super().open_step(stage, score)


class ReviewRights:
    """Mixin before FocusBroker. All mutations run under the original broker lock."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.binding != "hard" or self.budget_policy != "rolling" or self.gate.mode != "votes"
                or len(self.pipeline.seats["validation"]) != 2):
            raise ValueError("V4 requires rolling hard Functional with two voting validators")
        self.pipeline = ReviewPipeline(self.rules, rolling=True)
        self._v4_reports = {}
        self._v4_sources = {}
        self._v4_pending = {}
        self._v4_retrieved = {}

    def _handover(self, session, data):
        results = data.get("results")
        if not isinstance(results, dict) or not results:
            return super()._handover(session, data)
        # Check the entire batch before the native pipeline commits any part.
        reports = {}
        for key, row in results.items():
            if not isinstance(row, dict) or set(row) != {"result", "note", *EVIDENCE}:
                raise ValueError(f"{key}: give result, note and {', '.join(EVIDENCE)}")
            for name, options in EVIDENCE.items():
                if row[name] not in options:
                    raise ValueError(f"{key}: {name} must be one of {', '.join(options)}")
            source = self._v4_sources.get((self.round, session.agent, key))
            if row["integrity"] == "defect":
                if row["result"] != "fail":
                    raise ValueError(f"{key}: a confirmed implementation or timing defect must fail")
                if not source:
                    raise ValueError(f"{key}: retrieve qr-context {key} --source fresh.py before filing a defect")
            reports[key] = dict(row, source_session=source)
        receipt = super()._handover(session, data)
        for row in reports.values():
            row["note"] = row["note"].strip()
        self._v4_reports.setdefault(self.round, {}).update(reports)
        self.log("v4_test_evidence", results=reports, **self._actor(session))
        return receipt

    def open_step(self, stage, number):
        if stage != "validation":
            return super().open_step(stage, number)
        with self.lock:
            pipe = self.pipeline
            testers = {key: seat for seat in pipe.seats["test"] for key in pipe.factors(seat)}
            scores = {key: self._score_of(key) for key in testers}
            plan = review_queue(scores, self._v4_reports.get(number, {}))
            arrivals = pipe.arrivals[stage]
            if sorted(row["id"] for row in arrivals) != sorted(plan["passed"]):
                raise RuntimeError("Native test handoffs differ from V4 evidence")
            arrivals.extend({"kind": "factor", "id": key, "from": testers[key]} for key in plan["reconsider"])
            order = plan["reconsider"] + plan["passed"]
            pipe.review_priority = {key: -i for i, key in enumerate(order)}
            self.log("v4_review_queue", round=number, **plan)
            active = super().open_step(stage, number)
            for i, seat in enumerate(pipe.seats[stage]):
                if pipe.factors(seat) != order[i::2]:
                    raise RuntimeError("V4 review routing differs from the gate inbox")
            return active

    def _evidence(self, key, number):
        row = self._v4_reports[number][key]
        return {name: row[name] for name in EVIDENCE}

    def _review_view(self, agent, rows):
        if self._role(agent) == "validation":
            for row in rows:
                key = row["id"]
                identity = self.round, agent, key
                row.update(contested=self._v4_reports[self.round][key]["result"] == "fail",
                           evidence=self._evidence(key, self.round),
                           source_session=self._v4_sources.get(identity),
                           review_job=self._v4_retrieved.get(identity))
        return rows

    def _inbox_view(self, agent):
        return self._review_view(agent, super()._inbox_view(agent))

    def seat_brief(self, agent):
        with self.lock:
            brief = super().seat_brief(agent)
            # V3 compacts full records into an index; put the review labels
            # back only on the judge's own, unfinished entries.
            self._review_view(agent, brief.get("inbox", ()))
            return brief

    def _context(self, session, data):
        row = super()._context(session, data)
        if data.get("source"):
            self._v4_sources[self.round, session.agent, data["key"]] = session.label
        return row

    def _call(self, token, session, action, data):
        result = super()._call(token, session, action, data)
        # A queued or failed job cannot support an override. The native job
        # handler authenticates the session and returns done only on success.
        if self._role(session.agent) == "validation":
            if action == "evaluate":
                self._v4_pending[result["job"]] = tuple(data["ids"])
            elif action == "job" and result.get("status") == "done":
                job = data["job"]
                for key in self._v4_pending.pop(job, ()):
                    self._v4_retrieved[self.round, session.agent, key] = job
        return result

    def _vote(self, session, data):
        agent, votes = session.agent, data.get("votes")
        assigned = set(self.gate.queue_of(agent, self.round))
        if not isinstance(votes, dict) or not votes or votes.keys() - assigned:
            return super()._vote(session, data)
        reconsidered = []
        for key, ballot in votes.items():
            row = self._v4_reports[self.round][key]
            if row["integrity"] == "defect":
                raise ValueError("Defective factors cannot be admitted")
            identity = self.round, agent, key
            source, job = self._v4_sources.get(identity), self._v4_retrieved.get(identity)
            yes = isinstance(ballot, dict) and ballot.get("vote") == "approve"
            contested = row["result"] == "fail"
            if not source and (contested or (yes and row["integrity"] == "unknown")):
                raise ValueError(f"{key}: retrieve qr-context {key} --source fresh.py before this vote")
            if contested:
                if yes and not job:
                    raise ValueError(f"{key}: complete qr-evaluate {key} [other IDs] --wait-for 600 before approval")
                reconsidered.append((key, source, job if yes else None))
        receipt = super()._vote(session, data)
        for key, source, job in reconsidered:
            self.log("v4_reconsideration", factor_id=key, vote=votes[key]["vote"], source_session=source,
                     job=job, **self._actor(session))
        return receipt

    def close_gate(self, number):
        # Keep the native test result, user note and independent vote intact.
        # Only add labels to feedback for the factor's original proposer.
        result = super().close_gate(number)
        for agent in self.pipeline.seats["idea"]:
            rows = self.feedback[agent, number]
            for item in rows.values():
                for factor in item["factors"]:
                    key = factor["factor_id"]
                    if not factor.get("duplicate") and key in self._v4_reports.get(number, {}):
                        factor["test_evidence"] = self._evidence(key, number)
            write_json(self.directory / "feedback" / f"round-{number:02}" / f"{agent}.json", rows)
        return result
