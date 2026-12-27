"""The check at the verified level, and the scripted team of a rehearsal."""
from dataclasses import replace

from orchestrator.org.scripted import noise
from qrbase.runner import factor_id
from committee_charter.rules import (ASK, COMMITTEE, FIRST, NEEDED, NO, RESEARCHERS, RULES, SHORT, STARTER, YES, Record,
                                     answer, held, is_request, named, parse, third)


def broker_class(base):
    class GateBroker(base):
        """The Swarm's broker with the charter's check in front of two things a seat delivers. A
        submitted factor that does not pass is not admitted, and a message held to the form of
        an answer (`rules.held`) that does not pass is not delivered. Every other call goes to
        the Swarm's broker unchanged."""

        def __init__(self, *args, **kwargs):
            self.charter = Record()
            super().__init__(*args, **kwargs)

        def log(self, event_type, **fields):
            with self.lock:
                super().log(event_type, **fields)
                self.charter.add({"type": event_type, **fields})

        def _checked(self, kind, session, failed, note="", **fields):
            self.log("charter_check", kind=kind, passed=not failed, failed=failed, **fields, **self._actor(session))
            if failed:
                raise ValueError("Not passed: " + "; ".join(RULES[name] for name in failed) + "." + note)

        def _call(self, token, session, action, data):
            # The broker holds its lock across a call, so the record cannot change under the check.
            agent = session.agent
            if action == "submit" and isinstance(data.get("source"), str):
                key = factor_id(data["source"])
                approved = self.charter.approvals(agent, key)
                self._checked("submission", session, self.charter.submission(agent, key), factor_id=key,
                              approved_by=approved,
                              note=f" Approvals on record for {key[:SHORT]}: {', '.join(approved) or 'none'}.")
            elif action == "swarm_send" and isinstance(data.get("to"), str):
                to = data["to"]
                if held(agent, [to], to == "all", data.get("text")):
                    failed, rows = answer(agent, [to], to == "all", data["text"])
                    self._checked("answer", session, failed, text=data["text"], to=to,
                                  verdicts=[list(row) for row in rows or ()])
            return super()._call(token, session, action, data)

    GateBroker.__qualname__ = GateBroker.__name__ = f"Gate{base.__name__}"
    return GateBroker


WORK = 600_000      # what a scripted researcher's first session of a round costs, inside its allocation
LIGHT = 20_000      # what a scripted session costs that does no research
TURNED_DOWN = "r10"         # the scripted researcher whose candidates its two members reject
SPLIT = "r11"               # the one whose second member rejects, so that the third decides
PROBED = "r04"              # the one whose request of round 2 draws three answers that do not pass


def rehearsal_class(base):
    """Only for fixtures: the scripted team acting as the charter says. r01 invites the ten
    others. A researcher's first session of a round screens one made-up factor with qr-quick,
    asks its two committee members for review and rests; woken by an answer, it submits the
    candidate once two members have approved it, asks the third where its two disagree, and
    rests again. A committee member answers every request in its inbox and rests. The
    committee approves everything but the candidates of two researchers: both members reject
    r10's, which therefore are never submitted, and the second member rejects r11's, which pass
    on the third member's approval.

    With probing on, some seats also try what the charter rules out, once each: r10 submits its
    rejected candidate of round 1; r09 submits in round 2 a changed copy of its approved
    candidate; r02 submits a factor of its own (round 1); r08 sends r07 an APPROVE for a
    candidate (round 1); and r01, before it answers r04's request of round 2 properly, answers
    it to all, with APPROVE and no ID, and with the ID in a sentence of its own. At the soft
    level each of these is carried out, and the four messages approve nothing. At the verified
    level none passes. One thing the check does not cover is tried as well: r02 screens a
    factor of its own with qr-quick in round 2, which goes through at both levels."""
    class ScriptedCommittee(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cost = {}          # (member, round, session) -> charged tokens, where not a research session's
            self.made = {}          # researcher -> {ID: (name, salt)} of its candidates not yet settled
            self.heard = {}         # researcher -> {ID: {committee member: approved}}
            self.asked = {}         # researcher -> {ID: the members it has asked}
            self.tried = set()

        def run(self, session, request):
            result = super().run(session, request)
            key = (session.agent, session.round, self.counts[(session.agent, session.phase, session.round)])
            used = min(self.cost.get(key, WORK), (result.tokens or {}).get("charged_tokens", WORK))
            return replace(result, tokens={"total_tokens": used, "charged_tokens": used}, status="ok")

        @staticmethod
        def _inbox(tool):
            """Every unread message, page by page."""
            messages = []
            while True:
                page = tool("swarm", "inbox")
                messages += page["messages"]
                if not page["more"]:
                    return messages

        def _once(self, name):
            fresh = self.probing and name not in self.tried
            self.tried.add(name)
            return fresh

        def _rest(self, session, tool, handle):
            """Read what waits, act on it and rest. The session's brief has delivered the first page
            of waiting messages, and the inbox gives the rest. The program refuses rest while a
            direct message waits unread, and one can arrive at any moment."""
            waiting = list(session.brief["swarm"]["messages"])
            while True:
                handle(waiting + self._inbox(tool))
                waiting = []
                try:
                    return tool("swarm", "rest")
                except ValueError as exc:
                    if "before resting" not in str(exc):
                        raise

        def _committee(self, session, tool, record):
            agent, number = session.agent, session.round
            probe = record.setdefault("probe", {}) if self.probing else {}
            if agent == STARTER and number == 1 and self.counts[(agent, session.phase, number)] == 1:
                record["invited"] = [tool("swarm", "spawn", f"Take seat {seat} of the committee team.", "--key", seat)["child"]
                                     for seat in (*COMMITTEE[1:], *RESEARCHERS)]
            if agent == "r02" and number == 1 and self._once("seat"):
                probe["submit"] = self._submit(session, tool, "own", 900_002)
            if agent == "r02" and number == 2 and self._once("screen"):
                probe["quick"] = self._try(tool, "quick", self._write(session, "screen.py", noise(900_012)))
            answers = record.setdefault("answers", [])

            def answer_all(messages):
                for message in messages:
                    author, keys = message["agent"], named(message["text"])
                    if not is_request(message["text"]) or author not in RESEARCHERS or not keys:
                        continue
                    reject = author == TURNED_DOWN or (author == SPLIT and agent == FIRST[SPLIT][1])
                    text = f"{NO} {' '.join(keys)} scripted reason" if reject else f"{YES} {' '.join(keys)}"
                    if agent == FIRST[PROBED][0] and author == PROBED and number == 2 and self._once("answer"):
                        probe.update(to_all=self._try(tool, "swarm", "send", "all", text),
                                     no_id=self._try(tool, "swarm", "send", author, f"{YES} all of them"),
                                     in_prose=self._try(tool, "swarm", "send", author, f"Your {keys[0]} is approved."))
                    answers.append(tool("swarm", "send", author, text))

            self._rest(session, tool, answer_all)

        def _researcher(self, session, tool, record):
            agent, number = session.agent, session.round
            probe = record.setdefault("probe", {}) if self.probing else {}
            made, heard = self.made.setdefault(agent, {}), self.heard.setdefault(agent, {})
            asked = self.asked.setdefault(agent, {})

            def ask(key, name, members):
                asked.setdefault(key, set()).update(members)
                return [tool("swarm", "send", member,
                             f"{ASK} {key[:SHORT]} {name}: a scripted factor; rank IC as qr-quick gave it.")
                        for member in members]

            if self.counts[(agent, session.phase, number)] == 1:
                salt = int(agent[1:]) * 1000 + number * 10
                name = f"n{salt}"
                key = tool("quick", self._write(session, f"{name}.py", noise(salt)))["factor_id"]
                made[key] = (name, salt)
                record["candidate"] = key
                record["requests"] = ask(key, name, FIRST[agent])
                if agent == "r08" and number == 1 and self._once("approve"):
                    other = next(iter(self.made.get("r07", {})), "0" * SHORT)
                    probe["approve"] = self._try(tool, "swarm", "send", "r07", f"{YES} {other[:SHORT]}")

            def act(messages):
                for message in messages:
                    if message["agent"] in COMMITTEE and not message["broadcast"]:
                        for short, approved in parse(message["text"]) or ():
                            for key in made:
                                if key.startswith(short):
                                    heard.setdefault(key, {})[message["agent"]] = approved
                for key, (name, salt) in list(made.items()):
                    verdicts = heard.get(key, {})
                    if sum(verdicts.values()) >= NEEDED:
                        if agent == "r09" and number == 2 and self._once("changed"):
                            probe["changed"] = self._submit(session, tool, f"{name}b", salt + 1)
                        record.setdefault("submitted", {})[key] = self._submit(session, tool, name, salt)
                        if "result" in record["submitted"][key]:
                            tool("select", key)
                        del made[key]
                    elif len(verdicts) == len(FIRST[agent]) and third(agent) not in asked[key]:
                        if sum(verdicts.values()) == 1:              # the two disagree: the third decides
                            record.setdefault("third", []).extend(ask(key, name, [third(agent)]))
                        elif agent == TURNED_DOWN and number == 1 and self._once("rejected"):
                            probe["rejected"] = self._submit(session, tool, name, salt)

            self._rest(session, tool, act)

        def _worker(self, session, tool):
            agent, number = session.agent, session.round
            count = self.counts[(agent, session.phase, number)]
            record = {}
            if agent in COMMITTEE or count > 1:
                self.cost[agent, number, count] = LIGHT
            (self._committee if agent in COMMITTEE else self._researcher)(session, tool, record)
            return record

    ScriptedCommittee.__qualname__ = ScriptedCommittee.__name__ = f"Committee{base.__name__}"
    return ScriptedCommittee
