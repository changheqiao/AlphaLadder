"""Stage-scoped reads, closed feedback, and bounded director choices."""
from collections import defaultdict
import json

from qrbase.artifacts import write_json
from qrbase.runner import factor_id
from research_runtime.host.progress import ResearchBroker


def short(value, limit=180):
    return value[:limit] + ("…" if len(value) > limit else "")


def index_entry(row):
    if "id" not in row:
        return {k: row[k] for k in ("item", "title", "family")} | {"hypothesis": short(row["hypothesis"])}
    index = {k: row[k] for k in ("id", "name", "family", "pnl_bps", "se_bps", "marginal_bps",
                                  "marginal_se_bps", "max_abs_corr_seen", "verdict") if k in row}
    index["hypothesis"] = short((row.get("idea") or row).get("hypothesis") or "")
    index["stages"] = [{**s, "note": short(s["note"])} for s in row["stages"]]
    return index


class FocusBroker(ResearchBroker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = {}
        self.feedback = {}

    def team_view(self, agent):
        # Preserve the scheduler's envelope. No unsolicited library/ledger/source digest.
        return {"factors": [], "digest_omitted": True}

    def _library(self, session, *, top=None, include_source=False):
        # Bulk reads retain template visibility, without a second path for
        # downloading every factor. Source must be requested by assigned ID.
        return super()._library(session, top=top, include_source=False)

    def _org_submit(self, token, session, data):
        # The pipeline and its ledger identify work by content. A second round
        # using the exact same bytes would otherwise inherit old notes and IDs.
        if isinstance(data.get("source"), str):
            old = self.pipeline.work.get(factor_id(data["source"]))
            if old and old["round"] < self.round:
                raise ValueError("Exact implementation submitted in an earlier round. Reassess this item.")
        return super()._org_submit(token, session, data)

    def _direct(self, session, data):
        data = dict(data)
        specified = "stage_weights" in data
        weights = data.pop("stage_weights", None)
        if "tool_budget" in data and type(data["tool_budget"]) is int and 0 < data["tool_budget"] < 50_000:
            raise ValueError("Set tool_budget to zero or at least 50000")
        if specified and (not isinstance(weights, dict) or set(weights) != set(self.pipeline.stages)
                          or any(type(w) is not int or not 1 <= w <= 4 for w in weights.values())):
            raise ValueError("stage_weights requires one integer 1..4 per stage")
        result = super()._direct(session, data)
        if weights is not None:
            self.weights[self.round + 1] = dict(weights)
            self.log("stage_weights", agent=session.agent, round=self.round + 1, weights=weights)
        return result

    def close_gate(self, number):
        result = super().close_gate(number)
        # Freeze after the tally. Do not attach a later decision or another item's
        # comments when multiple submissions have the same source hash.
        pipe = self.pipeline
        scores = {r["id"]: r for r in self.trials if r["round"] == number and r["status"] == "accepted"}
        votes = {k: v for seat in self.gate.votes.get(number, {}).values() for k, v in seat.items()}
        stops = {k: v for (_, n), entries in pipe.stopped.items() if n == number for k, v in entries.items()}
        for agent in pipe.seats["idea"]:
            rows = {}
            for key, item in sorted(pipe.items.items()):
                if item["agent"] != agent or item["round"] != number:
                    continue
                row = {"item": key, "round": number, "title": item["title"], "family": item["family"],
                       "hypothesis": item["hypothesis"], "note": item["note"],
                       "taken_up": bool(item["factors"]), "factors": []}
                if key in stops:
                    row["stopped"] = stops[key]
                for fid in item["factors"]:
                    work = pipe.work[fid]
                    factor = {"factor_id": fid, "gate": None, "stages": []}
                    row["factors"].append(factor)
                    if work["item"] != key or work["round"] != number:
                        factor["duplicate"] = True
                        continue
                    score = scores.get(fid, {})
                    factor.update({k: score.get(k) for k in ("pnl_bps", "se_bps", "marginal_bps", "marginal_se_bps")})
                    factor["stages"] = [{k: n[k] for k in ("stage", "result", "note")}
                                        for n in work["notes"] if n["round"] == number]
                    if fid in votes:
                        factor["validation"] = dict(votes[fid])
                    verdict = self.gate.results[number].get(fid)
                    if verdict:
                        factor["gate"] = "joined" if verdict["result"] == "approved" else "rejected"
                        factor["reviewed"] = verdict["reviewed"]
                rows[key] = row
            self.feedback[agent, number] = rows
            write_json(self.directory / "feedback" / f"round-{number:02}" / f"{agent}.json", rows)

        return result

    def _my_ideas(self, agent):
        rows = []
        for row in self.feedback.get((agent, self.round - 1), {}).values():
            small = {k: row[k] for k in ("item", "round", "title", "family", "taken_up")}
            if "stopped" in row:
                small["stopped"] = {"reason": row["stopped"]["reason"]}
            small["factors"] = [
                {**f, "stages": [{**s, "note": short(s["note"])} for s in f["stages"]]} for f in row["factors"]]
            rows.append(small)
        return rows

    def research_summary(self):
        summary = defaultdict(lambda: dict(proposed=0, implemented=0, scored=0, test_failed=0,
                                           validated=0, joined=0, stopped=0, best_pnl_bps=None))
        for (_, n), rows in self.feedback.items():
            if n != self.round:
                continue
            for row in rows.values():
                counts = summary[row["family"]]
                counts["proposed"] += 1
                counts["stopped"] += "stopped" in row
                counts["implemented"] += row["taken_up"]
                for f in row["factors"]:
                    if f.get("pnl_bps") is not None:
                        counts["scored"] += 1
                        best = counts["best_pnl_bps"]
                        if best is None or f["pnl_bps"] > best:
                            counts["best_pnl_bps"] = f["pnl_bps"]
                    counts["test_failed"] += any(s["result"] == "fail" for s in f["stages"])
                    counts["validated"] += "validation" in f
                    counts["joined"] += f["gate"] == "joined"
        return dict(summary)

    def seat_brief(self, agent):
        with self.lock:
            brief = super().seat_brief(agent)
            done = set(brief.get("items_taken_this_round", ())) | set(brief.get("my_votes", ()))
            done.update(brief.get("results_filed_this_round", ()))
            brief["inbox"] = [index_entry(r) for r in brief["inbox"]
                              if r.get("id", r.get("item")) not in done]
            # Continuations need completion IDs only.
            for key in ("my_votes", "stopped_this_round"):
                if key in brief:
                    brief[key] = sorted(brief[key])
            return brief

    def _context(self, session, data):
        agent = session.agent
        role = self._role(agent)
        key, source = data.get("key"), data.get("source", False)
        if (session.phase != "research" or self.pipeline.open != role or not isinstance(key, str)
                or type(source) is not bool or set(data) - {"key", "source"}
                or (source and role not in {"test", "validation"})):
            raise ValueError("Invalid context request for this role")
        if role == "idea":
            row = next((rows[key] for (owner, n), rows in self.feedback.items()
                        if owner == agent and n < self.round and key in rows), None)
        else:
            row = next((r for r in self._inbox_view(agent) if r.get("id", r.get("item")) == key), None)
        if row is None:
            raise ValueError("No such item in your assigned context")
        if not source:
            row = {k: v for k, v in row.items() if k != "source"}
        self.log("context_read", key=key, source=source, session=session.label,
                 chars=len(json.dumps(row, ensure_ascii=False)), **self._actor(session))
        return row

    def _call(self, token, session, action, data):
        if session.phase in {"direct", "support"}:
            if not ((action == "budget" and not data) or action == "toolbox"
                    or (action == "direct" and session.phase == "direct")):
                raise ValueError("Only budget, toolbox and authorized directions are available here")
        if action == "context":
            return self._context(session, data)
        if action in {"quick", "submit"} and self._role(session.agent) != "code":
            raise ValueError("Only factor implementers can run quick checks or submit")
        if action == "quick" and not data.get("item"):
            raise ValueError("Supply your assigned --item for this check")
        if action == "evaluate" and self._role(session.agent) not in {"test", "validation"}:
            raise ValueError("Only test and validation seats can evaluate")
        return super()._call(token, session, action, data)
