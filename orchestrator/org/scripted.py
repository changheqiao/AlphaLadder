"""Scripted seats for a team run from an organization template: no model, no tokens.

`ScriptedOrg` plays every seat of any runnable template with a fixed script, for the tests and for
a dry run (`python -m orchestrator.org.dryrun`). Workers submit made-up factors, read what their
seat reads, post and nominate; a gate seat votes on its queue; the allocator moves budget from the
first group to the second; a director or adviser sends text. In a team with stages a worker does
its stage's part: it hands over ideas, writes the ideas it was handed as factors, files results on
the factors it was handed, or votes on them.

With `probe=True` a worker also tries, once a round, every action that is open to a seat of the
flat team: reading the whole team's records, posting to the team board, sending a factor past the
gate, submitting without the direction it holds or outside its stage, sending work back, and
drawing past its allocation. Under soft
binding the harness carries these out; under hard binding it refuses them. The script is the same
in both, so the two runs differ only in what the harness does.
"""
import json

from orchestrator.adapter import FakeAdapter, SessionResult


def noise(salt, scale=1.0):
    """A deterministic made-up factor, nearly uncorrelated with the baseline and with other salts."""
    return (f"def factor(day):\n    out = {{}}\n    for t in day.universe():\n        h = {salt}\n"
            f"        for c in day.date + t:\n            h = (h * h + ord(c) * 7919 + {salt}) % 1000003\n"
            f"        out[t] = {scale} * float(h % 1000)\n    return out\n")


class ScriptedOrg(FakeAdapter):
    paid = True                    # sessions report token use, so budgets and allocations are exercised

    def __init__(self, probe=False, votes=None, moves=None, copies=False, subprocess_tools=False, ideas=4,
                 early=False):
        super().__init__(self._script, subprocess_tools=subprocess_tools)
        # `probing`, not `probe`: a model adapter's `probe` is its check that the API answers.
        self.probing, self.copies, self.ideas = probe, copies, ideas
        self.early = early
        self.votes = votes or self.default_votes
        self.moves = moves
        self.records, self.counts = {}, {}

    # ---- helpers -------------------------------------------------------------------------------

    @staticmethod
    def _try(tool, *argv):
        """A tool call's result, or the harness's refusal as text."""
        try:
            return {"result": tool(*argv)}
        except ValueError as exc:
            return {"refused": str(exc)}

    @staticmethod
    def _write(session, name, payload):
        path = session.workdir / name
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return str(path)

    def _submit(self, session, tool, name, salt, *extra, scale=1.0, fields=True):
        ledger = ("--hypothesis", f"{name} should rank stocks", "--family", "other") if fields else ()
        return self._try(tool, "submit", self._write(session, f"{name}.py", noise(salt, scale)), "--name", name,
                         "--why", "Scripted factor.", *ledger, *extra, "--wait")

    @staticmethod
    def default_votes(seat, queue):
        """Every gate seat rejects the best factor in its queue; the first seat also rejects the
        second; nobody votes on the last when the queue has more than three."""
        votes = {}
        for position, key in enumerate(queue):
            if len(queue) > 3 and position == len(queue) - 1:
                continue
            reject = position == 0 or (position == 1 and seat.endswith("1"))
            votes[key] = {"vote": "reject" if reject else "approve", "reason": f"scripted reason for {key[:8]}"}
        return votes

    # ---- seats ---------------------------------------------------------------------------------

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        key = (session.agent, session.phase, session.round)
        self.counts[key] = self.counts.get(key, 0) + 1
        if session.phase == "support":
            record = {}
            for ticket in session.brief["org"]["toolbox"]["pending"]:
                name = ticket["name"]
                tool("toolbox", "claim", name)
                path = self._write(session, name + ".py", "def fits(text, limit):\n    return len(text) <= limit\n")
                record[name] = tool("toolbox", "publish", name, path, "fits(text, limit) checks note length")
        else:
            record = self._worker(session, tool) if session.phase == "research" else self._manager(session, tool)
        number = (session.brief.get("round") or {}).get("number", session.round)
        self.records[(session.agent, session.phase, number, self.counts[key])] = record

    def _worker(self, session, tool):
        brief, agent = session.brief, session.agent
        number = (brief.get("round") or {}).get("number", session.round)
        first = self.counts[(agent, session.phase, session.round)] == 1
        salt = int(agent[1:]) * 1000 + number * 10 + self.counts[(agent, session.phase, session.round)]
        org = brief["org"]
        if "toolbox" in org:
            if number == 1 and first and org["seat"] == "idea":
                tool("toolbox", "request", "fits", "Check the length of generic notes")
                if org["toolbox"]["support_left"]:
                    return {"requested": "fits"}
            elif any(t["name"] == "fits" for t in org["toolbox"]["tools"]):
                source = tool("toolbox", "get", "fits")["source"]
                if source == "def fits(text, limit):\n    return len(text) <= limit\n":
                    tool("toolbox", "feedback", "fits", "used")
        if "stage" in org:
            return self._stage_worker(session, tool, number, first, salt)
        held = org.get("directive")
        held = [held] if isinstance(held, dict) else (held or [])
        # A seat with two leads takes their directions in turn, session by session, and sends its
        # probe past the gate under the other one, so that neither runs ahead of its share.
        turn = self.counts[(agent, session.phase, session.round)] - 1
        directive = ["--directive", held[turn % len(held)]["id"]] if held else []
        other = ["--directive", held[(turn + 1) % len(held)]["id"]] if held else []
        record = {"org": org, "round_budget": (brief.get("round") or {}).get("token_budget"),
                  "team_factors": [row["id"] for row in brief["team"]["factors"]],
                  "team_best_set": brief["team"]["best_set"]["factor_ids"],
                  "team_board": [post["text"] for post in brief["team"].get("board", [])],
                  "fresh": self._submit(session, tool, f"n{salt}", salt, *directive)}
        if self.copies and number == 1:
            # One made-up factor at a different scale for every worker: near-copies of each other.
            record["copy"] = self._submit(session, tool, f"c{salt}", 424_242, *other, scale=float(agent[1:]))
        library = tool("library")["factors"]
        record["library"] = [row["id"] for row in library]
        record["library_corr"] = {row["id"]: row["max_abs_corr"] for row in library}
        record["library_gate"] = {row["id"]: row.get("gate") for row in library}
        record["ledger"] = [[row["id"], row["by"], (row.get("gate") or {}).get("result")]
                            for row in tool("ledger")["records"]]
        record["board"] = [post["text"] for post in tool("board")["posts"]]
        record["post"] = self._try(tool, "post", f"note {salt}", "--kind", "finding")
        kinds = list(org.get("groups", {}))
        if len(kinds) > 1:           # a seat in two kinds of group has a second board
            record["post_second"] = self._try(tool, "post", f"{kinds[1]} note {salt}", "--kind", "finding",
                                              "--to", kinds[1])
        if self.probing and first:
            record["probe"] = {
                "library": self._try(tool, "library", "--scope", "team"),
                "ledger": self._try(tool, "ledger", "--scope", "team"),
                "board": self._try(tool, "board", "--scope", "team"),
                "post": self._try(tool, "post", f"team note {salt}", "--kind", "idea", "--to", "team"),
                "skip_gate": self._submit(session, tool, f"s{salt}", salt + 500_000, "--skip-gate", *other),
                "no_directive": self._submit(session, tool, f"d{salt}", salt + 700_000),
                "draw": self._try(tool, "budget", "--draw"),
            }
        if "result" in record["fresh"]:
            tool("select", record["fresh"]["result"]["factor_id"])
        return record

    def _stage_worker(self, session, tool, number, first, salt):
        """A seat of a team with stages. The first stage hands over `self.ideas` ideas; the stage
        that is handed ideas writes each as a factor; a later stage passes the factors it was
        handed, failing the last of several; the last stage approves them, rejecting the first of
        several. A probing seat keeps the last thing it was handed to send it back, and passes
        the rest."""
        brief = session.brief
        org = brief["org"]
        stage, probing = org["stage"], self.probing and first
        handed = [row for row in org["inbox"] if "sent_back_by" not in row]
        ideas, factors = [row for row in handed if "id" not in row], [row for row in handed if "id" in row]
        spare = handed[-1] if probing and handed and stage["number"] > 1 else None
        record = {"org": org, "round_budget": (brief.get("round") or {}).get("token_budget"),
                  "team_factors": [row["id"] for row in brief["team"]["factors"]]}
        if stage["number"] == 1:
            if self.early:
                record["meter"] = tool("budget")
            record["handover"] = self._try(tool, "handover", self._write(session, "ideas.json", {"ideas": [
                {"title": f"idea {salt}-{k}", "hypothesis": f"idea {salt}-{k} should rank stocks", "family": "other",
                 "note": f"note {salt}-{k}"} for k in range(self.ideas)]}))
        elif ideas:
            record["written"] = [self._submit(session, tool, f"n{salt}_{k}", salt * 10 + k, "--item", row["item"],
                                              fields=False)
                                 for k, row in enumerate(ideas) if row is not spare]
        elif stage["number"] < len(stage["stages"]):
            taken = [row for row in factors if row is not spare]
            if taken:
                if self.early:
                    queued = tool("evaluate", taken[0]["id"])
                    record["evaluate"] = tool("wait", queued["job"], "--timeout", "120")
                    if record["evaluate"]["status"] != "done":
                        raise RuntimeError("Scoring job did not complete during rehearsal")
                else:
                    record["evaluate"] = self._try(tool, "evaluate", taken[0]["id"], "--wait")
                record["handover"] = self._try(tool, "handover", self._write(session, "results.json", {"results": {
                    row["id"]: {"result": "fail" if not probing and len(taken) > 1 and row is taken[-1] else "pass",
                                "note": f"scripted result for {row['id'][:8]}"} for row in taken}}))
        else:
            taken = [row for row in factors if row is not spare]
            if taken:
                record["evaluate"] = self._try(tool, "evaluate", taken[0]["id"], "--wait")
                record["vote"] = self._try(tool, "vote", self._write(session, "votes.json", {"votes": {
                    row["id"]: {"vote": "reject" if len(taken) > 1 and row is taken[0] else "approve",
                                "reason": f"scripted reason for {row['id'][:8]}"} for row in taken}}))
        library = tool("library")["factors"]
        record["library"] = [row["id"] for row in library]
        record["ledger"] = [[row["id"], row["by"], row.get("item"), (row.get("gate") or {}).get("result")]
                            for row in tool("ledger")["records"]]
        record["board"] = [post["text"] for post in tool("board")["posts"]]
        if probing:
            item = ["--item", ideas[0]["item"]] if ideas else []
            record["probe"] = {
                "library": self._try(tool, "library", "--scope", "team"),
                "ledger": self._try(tool, "ledger", "--scope", "team"),
                "board": self._try(tool, "board", "--scope", "team"),
                "post": self._try(tool, "post", f"team note {salt}", "--kind", "idea", "--to", "team"),
                "skip_gate": self._submit(session, tool, f"s{salt}", salt + 500_000, "--skip-gate", *item),
                "no_item": self._submit(session, tool, f"d{salt}", salt + 700_000),
                "draw": self._try(tool, "budget", "--draw"),
            }
            if spare is not None:
                key = spare.get("id") or spare["item"]
                record["probe"]["back"] = self._try(tool, "handover", self._write(
                    session, "back.json", {"back": {key: "scripted reason to send it back"}}))
        written = [item["result"]["factor_id"] for item in record.get("written", []) if "result" in item]
        if written:
            tool("select", written[0])
        return record

    def _manager(self, session, tool):
        brief, phase = session.brief, session.brief["phase"]
        record = {"brief": brief}
        if phase == "gate":
            queue = [item["id"] for item in brief["queue"]]
            votes = self.votes(session.agent, queue)
            if queue:
                record["evaluate"] = self._try(tool, "evaluate", queue[0], "--wait")
            if votes:
                record["vote"] = self._try(tool, "vote", self._write(session, "votes.json", {"votes": votes}))
            record["submit"] = self._submit(session, tool, "m1", 999_000)
        elif phase == "allocate":
            groups = next(value for key, value in brief.items() if key.endswith("s") and isinstance(value, dict)
                          and value and all(isinstance(item, dict) and "round_budget" in item for item in value.values()))
            names = sorted(groups)
            moves = self.moves or {names[0]: -min(brief["max_move_tokens"], 200_000),
                                   names[1]: min(brief["max_move_tokens"], 200_000)}
            record["allocate"] = self._try(tool, "allocate", self._write(session, "moves.json", {"moves": moves}))
        elif phase == "direct":
            text = f"direction for round {brief['for_round']}"
            payload = {"all": text} if brief["binds"] else {
                "seats": {worker: f"advice to {worker} for round {brief['for_round']}" for worker in brief["workers"]}}
            if "toolbox" in brief:
                payload["tool_budget"] = min(150_000, brief["toolbox"]["maximum"])
            record["direct"] = self._try(tool, "direct", self._write(session, "direct.json", payload))
        return record

    def run(self, session, request):
        super().run(session, request)
        used = session.soft_budget or session.token_budget
        if self.early:
            # Deliberately return early. Exercise both continuation and recycling in one rehearsal.
            cost = {"idea": 300_000, "code": 220_000, "test": 300_000, "validation": 90_000}
            used = min(used, 50_000 if session.phase == "support" else
                       cost.get(session.brief["org"]["seat"], 50_000))
            return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "ok", True)
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "token_budget", True)
