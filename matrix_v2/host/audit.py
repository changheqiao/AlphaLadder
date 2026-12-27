"""Offline replay of researcher handoffs, manager prompts and actual session charges."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from orchestrator.events import read_events
from orchestrator.org.rules import Rules
from orchestrator.org.template import from_dict
from orchestrator.token_sweep import reserve
from qrbase.artifacts import json_bytes, write_json
from .budget import ManagerPool
from .reports import LIMITS, index, validate


METRICS = {"pnl_bps", "se_bps", "ic", "days", "rank_ic", "rank_ic_se", "marginal_bps", "marginal_se_bps"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(actual, expected, message):
    require(json_bytes(actual) == json_bytes(expected), message)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe receipt: {path.name}")
    return json.loads(path.read_bytes())


def totals(rows):
    # Session costs include research, decisions and other work, not just writing/reading reports.
    counts = Counter(sessions=0, raw_tokens=0, charged_tokens=0)
    for row in rows:
        counts.update(sessions=1, raw_tokens=row["raw_tokens"], charged_tokens=row["charged_tokens"])
    return dict(counts)


class Replay:
    def __init__(self, trial, meta):
        self.trial = trial
        org = meta["org"]
        rules = self.rules = Rules(from_dict(org["template"]))
        require(rules.template.name == "matrix" and not rules.gate_seats and
                rules.template.rights["accept"] == rules.template.rights["select"] == "program"
                and org["budget_policy"] == "adaptive" and org["binding"] == "hard"
                and len(rules.workers) == 8 and len(rules.managers) == 4 and meta["rounds"] == 2,
                "Expected two hard Matrix V2 rounds with program selection")
        self.groups = {m: rules.directs(m) for m in rules.managers}
        for worker in rules.workers:
            roles = [rules.seats[m].role for m, group in self.groups.items() if worker in group]
            require(sorted(roles) == ["division_lead", "function_lead"], "Expected both reporting lines")
        require(all(len(group) == 4 for group in self.groups.values()), "Unexpected manager scope")
        self.pool = ManagerPool(rules, rules.budgets(org["team_token_budget"]),
                                dict.fromkeys(rules.managers, meta["rounds"]), meta["rounds"],
                                reserve(meta["cached_input_weight"]))
        self.labels, self.phases, self.opened, self.closed = set(), set(), set(), set()
        self.compiled, self.released = set(), set()
        self.sessions, self.active, self.used = [], {}, Counter()
        self.jobs, self.submissions, self.deliveries = {}, {}, {}
        self.latest, self.versions = {}, defaultdict(list)

    def packet(self, number, manager):
        if not number:
            return {}
        return {worker: self.latest[number, worker] for worker in self.groups[manager]}

    def manager_brief(self, row, folder):
        number, manager = row["round"], row["agent"]
        brief = read(folder / "brief.json")
        prompt = folder / "prompt.txt"
        require(prompt.is_file() and not prompt.is_symlink(), "Missing or unsafe manager prompt")
        text = prompt.read_text()
        same(json.loads(text.rsplit("\n\n", 1)[-1]), brief, "Manager prompt and brief differ")
        require(brief["for_round"] == number and sorted(brief["workers"]) == sorted(self.groups[manager]),
                "Manager roster or round mismatch")
        budget = self.pool.view(manager, used=self.used[manager])
        same(brief["management_budget"], budget, "Manager received an incorrect budget")
        require(brief.get("token_budget", budget["current_work"]) == budget["current_work"]
                and not brief.get("missing_reports"), "Inconsistent manager brief")
        for field in ("standing", "starting_points"):
            if field in brief:
                same(sorted(brief[field]), sorted(self.groups[manager]), "Out-of-scope manager brief")
        if number > 1:
            require((number - 1, manager) in self.compiled, "Reports not compiled before handoff")
        packet = self.packet(number - 1, manager)
        same(brief["previous_reports"], index(packet), "Missing, stale or out-of-scope report index")
        if packet:
            name = brief.get("report_file")
            require(isinstance(name, str) and re.fullmatch(r"reports-[a-z0-9_]+/details\.json", name),
                    "Missing or unsafe manager report file")
            path = folder / "work" / name
            require(not path.parent.is_symlink() and not path.parent.parent.is_symlink(),
                    "Unsafe manager report path")
            same(read(path), packet, "Manager received missing, stale or out-of-scope reports")
        else:
            require("report_file" not in brief, "Unexpected report file before the first round")
        row.update(prompt_chars=len(text), brief_chars=len(json.dumps(brief, ensure_ascii=False)),
                   management_budget=budget, reports_received=len(packet))
        for worker, report in packet.items():
            # A phase retry receives the same packet. Count the worker-manager pair only once.
            key = (number, worker, manager)
            delivery = self.deliveries.setdefault(key, dict(report_round=number - 1, received_round=number,
                                                            worker=worker, manager=manager,
                                                            revision=report["revision"], sessions=[]))
            delivery["sessions"].append(row["session"])

    def start(self, event):
        agent, phase, label = event["agent"], event["phase"], event["session"]
        require(agent not in self.active and agent in self.rules.seats and isinstance(label, str)
                and label not in self.labels and label not in ("", ".", "..") and Path(label).name == label,
                "Unexpected session identity")
        require(phase == ("direct" if agent in self.groups else "research"), "Unexpected phase")
        number = event["round"] + int(phase == "direct")
        require(number == len(self.closed) + 1 <= 2, "Unexpected session round")
        row = dict(round=number, session=label, agent=agent, phase=phase)
        if phase == "direct":
            folder = self.trial / "sessions" / label
            require(not self.active and number not in self.opened and not folder.is_symlink()
                    and (number, agent) not in self.phases, "Invalid manager session")
            self.manager_brief(row, folder)
        else:
            require((number, True) in self.released, "Research outside funded round")
        self.active[agent] = row
        self.labels.add(label)

    def session(self, event):
        row = self.active.get(event["agent"])
        require(row and row["session"] == event["session"] and row["phase"] == event["phase"]
                and row["round"] == event["round"] + int(row["phase"] == "direct"), "Session mismatch")
        return row

    def message(self, event):
        agent, number = event["agent"], event["round"]
        require(self.session(event)["phase"] == "research", "Only researchers can file reports")
        payload = validate(event["payload"], number)
        same(event["payload"], payload, "Unnormalized report")
        proof, ref = event["proof"], payload["ref"]
        if ref is None:
            require(proof is None, "Unexpected proof for missing reference")
        else:
            require(isinstance(proof, dict) and proof.keys() == {"job", "action", "metrics"}
                    and isinstance(proof["metrics"], dict) and proof["metrics"].keys() <= METRICS
                    and all(type(v) in (int, float) for v in proof["metrics"].values()), "Invalid report evidence")
            job = proof["job"]
            require(self.jobs.get(job) == (number, agent, proof["action"], "job_finished") and
                    (ref == job or (proof["action"] == "submit" and ref == self.submissions.get(job))),
                    "Wrong owner, round, status or factor for reported job")
        key = number, agent
        versions = self.versions[key]
        revision = event["revision"]
        require(type(revision) is int and revision == len(versions) + 1, "Report revision gap or duplicate")
        require(not versions or self.latest[key]["payload"] != payload, "Duplicate report accepted as new")
        versions.append(dict(seq=event["seq"], session=event["session"], revision=revision))
        self.latest[key] = dict(agent=agent, payload=payload, proof=proof, revision=revision)

    def observe(self, e):
        kind, agent, n = e["type"], e.get("agent"), e.get("round")
        if kind == "session_started":
            self.start(e)
        elif kind == "session_ended":
            row = self.session(e)
            raw, charged = (e["tokens"][k] for k in ("total_tokens", "charged_tokens"))
            require(type(raw) is int and type(charged) is int and 0 <= charged <= raw, "Invalid session cost")
            self.sessions.append(dict(row, raw_tokens=raw, charged_tokens=charged))
            self.used[agent] += charged
            del self.active[agent]
        elif kind == "org_phase":
            usage = totals(r for r in self.sessions if r["agent"] == agent and r["round"] == n)
            require(e["phase"] == "direct" and agent in self.groups and (n, agent) not in self.phases
                    and e["output"] is True and e["sessions"] == usage["sessions"] > 0
                    and e["charged"] == usage["charged_tokens"] <= e["hard_limit"]
                    and e["hard_limit"] == e["target"] + self.pool.reserve
                    and e["target"] == self.pool.targets[agent], "Incomplete or mismatched manager phase")
            self.phases.add((n, agent))
        elif kind == "adaptive_release":
            before = e["before_work"]
            require(n in self.opened and before is (n not in self.closed) and (n, before) not in self.released,
                    "Unexpected manager settlement")
            self.released.add((n, before))
            used = {m: self.used[m] for m in self.groups}
            pending = {m: 2 - n for m in self.groups}
            same(e["pending"], pending, "Unexpected pending management phases")
            returned, credits = self.pool.release(used, pending)
            same([e["returned"], e["credits"]], [returned, credits], "Incorrect release of manager funds")
        elif kind == "round_opened":
            require(not self.active and n == len(self.opened) + 1 <= 2 and all(
                (n, m) in self.phases for m in self.groups), "Missing manager phase at round opening")
            self.opened.add(n)
        elif kind == "round_closed":
            require(not self.active and n in self.opened and n not in self.closed and all(
                (n, w) in self.latest for w in self.rules.workers), "Incomplete research reports")
            self.closed.add(n)
        elif kind in ("gate_vote", "gate_queue", "gate_result"):
            raise ValueError("Unexpected voting in Matrix V2")
        elif kind in ("job_queued", "job_started", "job_finished", "job_failed") and e["phase"] == "research":
            key = e["job"]
            previous = {"job_queued": None, "job_started": "job_queued"}.get(kind, "job_started")
            identity = (n, agent, e["action"])
            require(self.jobs.get(key) == ((*identity, previous) if previous else None), "Job receipt mismatch")
            self.jobs[key] = (*identity, kind)
        elif kind == "submit":
            job = e["job"]
            require(job in self.jobs and self.jobs[job][:3] == (n, agent, kind) and job not in self.submissions,
                    "Invalid submission reference")
            self.submissions[job] = e["factor_id"]
        elif kind == "research_report":
            self.message(e)
        elif kind == "reports_compiled":
            lead = e["lead"]
            require(n in self.closed and (n, lead) not in self.compiled and lead in self.groups
                    and e["authors"] == sorted(self.groups[lead]) and e["missing"] == [],
                    "Invalid manager report compilation")
            self.compiled.add((n, lead))

    def reconcile(self, ledger, summary):
        require(self.closed == {1, 2} and not self.active and len(self.latest) == 16
                and len(self.released) == 4 and len(self.compiled) == 8
                and len(self.deliveries) == 16, "Missing Matrix handoffs")
        require(set(ledger) == set(self.rules.seats) and summary["agents"] == ledger, "Missing or changed ledger")
        for agent, seat in ledger.items():
            rows = [r for r in self.sessions if r["agent"] == agent]
            counts = totals(rows)
            charges = [sum(r["charged_tokens"] for r in rows if r["round"] == n) for n in (1, 2)]
            require(charges == seat["round_charged_tokens"] and counts["sessions"] == seat["tokens"]["sessions"]
                    and counts["raw_tokens"] == seat["tokens"]["total_tokens"]
                    and counts["charged_tokens"] == seat["tokens"]["charged_tokens"], "Seat costs differ")
        counts = totals(self.sessions)
        require(counts["charged_tokens"] == summary["charged_tokens"] <= self.pool.total
                and counts["raw_tokens"] == summary["total_tokens"], "Team costs differ")
        return counts

    def archive(self):
        reports = []
        for n in (1, 2):
            folder = self.trial / "reports" / f"round-{n}"
            require(not folder.is_symlink() and not folder.parent.is_symlink(), "Unsafe report directory")
            for manager in self.groups:
                same(read(folder / f"{manager}.json"), self.packet(n, manager), "Wrong archived manager packet")
            for worker in self.rules.workers:
                item = self.latest[n, worker]
                same(read(folder / f"{worker}.json"), item, "Wrong archived research report")
                data = item["payload"]
                chars = sum(len(data[k]) for k in LIMITS)
                reports.append(dict(round=n, worker=worker, revision=item["revision"], text_chars=chars,
                                    missing_ref=data["ref"] is None, decision=data["decision"],
                                    submissions=self.versions[n, worker]))
        return reports


def report(trial: Path, out: Path) -> dict:
    trial, out = Path(trial), Path(out)
    require(out.resolve() != trial.resolve() and not (trial / "sessions").is_symlink()
            and not (trial / "events.jsonl").is_symlink(), "Invalid replay path")
    meta, summary = read(trial / "trial.json"), read(trial / "summary.json")
    replay = Replay(trial, meta)
    started = finished = False
    for event in read_events(trial / "events.jsonl"):
        if event["type"] == "watchdog_started":
            # The CLI starts resource monitoring before opening the trial.
            require(event["seq"] == 1 and not started, "Unexpected watchdog start")
        elif event["type"] == "trial_started":
            require(not started and event["org"] == meta["org"] == summary["org"]
                    and event["adapter"] == meta["adapter"] == summary["adapter"], "Trial metadata mismatch")
            started = True
        elif event["type"] == "trial_finished":
            require(started and not finished, "Duplicate or unexpected finish")
            finished = True
        else:
            require(started and not finished and event["type"] != "trial_failed", "Event outside successful trial")
            replay.observe(event)
    require(started and finished, "Incomplete trial")
    costs = replay.reconcile(read(trial / "agent_ledger.json"), summary)
    reports = replay.archive()
    managers = [s for s in replay.sessions if s["phase"] == "direct"]
    management = totals(managers)
    by_round = {}
    for n in (1, 2):
        rows = [s for s in managers if s["round"] == n]
        by_round[str(n)] = dict(management=totals(rows), team=totals(s for s in replay.sessions if s["round"] == n),
                                leads={a: totals(s for s in rows if s["agent"] == a) for a in replay.groups})
    result = dict(status="verified", verified=True, template="matrix", rounds=2, **costs, by_round=by_round,
                  simulated="Scripted" in meta["adapter"] or meta["adapter"] == "FakeAdapter",
                  management_raw_tokens=management["raw_tokens"], management_charged_tokens=management["charged_tokens"],
                  reports=len(reports), revisions=sum(r["revision"] - 1 for r in reports),
                  missing_refs=sum(r["missing_ref"] for r in reports), deliveries=len(replay.deliveries))
    write_json(out / "sessions.json", replay.sessions)
    write_json(out / "reports.json", reports)
    write_json(out / "deliveries.json", list(replay.deliveries.values()))
    write_json(out / "summary.json", result)
    return result
