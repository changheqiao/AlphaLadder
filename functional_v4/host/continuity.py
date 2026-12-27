"""Per-proposer path and the decision to continue a naturally completed session."""
from qrbase.artifacts import digest


class Continuity:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.paths = {}
        self.presented = set()
        self.review_totals = {}

    def log(self, event_type, **fields):
        super().log(event_type, **fields)
        if event_type == "v4_review_queue":
            self.review_totals[fields["round"]] = {k: len(fields[k]) for k in
                                                   ("passed", "reconsider", "excluded", "deferred", "missing")}

    def _call(self, token, session, action, data):
        if action != "proposal_path":
            return super()._call(token, session, action, data)
        if (session.phase != "research" or self._role(session.agent) != "idea" or
                self.pipeline.open != "idea" or not self.round_open or session.round != self.round):
            raise ValueError("Only the current idea seat can record its own path")
        if (not isinstance(data, dict) or set(data) != {"decision", "finding", "avoid", "next"}
                or data["decision"] not in ("finish", "resume")
                or not all(isinstance(data[k], str) and 1 <= len(data[k].strip()) <= 280 and "\0" not in data[k]
                           for k in ("finding", "avoid", "next"))):
            raise ValueError("Use qr-path finish|resume 'finding' 'avoid' 'next', 1-280 chars per string")
        entry = {k: v.strip() for k, v in data.items()}
        entry.update(round=self.round, session=session.label, agent=session.agent)
        self.log("v4_path_saved", session=session.label, decision=entry["decision"], digest=digest(entry),
                 **self._actor(session))
        self.paths[session.agent] = entry
        return {"saved": True, "decision": entry["decision"], "private": True}

    def seat_brief(self, agent):
        with self.lock:
            result = super().seat_brief(agent)
            if self._role(agent) == "idea":
                key = (self.round, agent)
                if key in self.presented:
                    result["my_ideas"] = [{k: v[k] for k in ("item", "title", "family")}
                                          for v in result["my_ideas"]]
                result["feedback_index_only"] = key in self.presented
                self.presented.add(key)
                result["research_path"] = self.paths.get(agent)
            return result
