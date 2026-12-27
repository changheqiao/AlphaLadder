"""The check at the verified level, and the scripted team of a rehearsal."""
from dataclasses import replace

from orchestrator.org.scripted import ScriptedOrg
from charter.rules import CIO, POD_OF, PODS, RESEARCHERS, RULES, WORD, Record, is_decision, partner


def broker_class(base):
    class GateBroker(base):
        """The Swarm's broker with the charter's check in front of two things a seat delivers. A
        submitted factor that does not pass is not admitted, and an ALLOCATION message that does
        not pass is not delivered. Every other call goes to the Swarm's broker unchanged."""

        def __init__(self, *args, **kwargs):
            self.charter = Record()
            super().__init__(*args, **kwargs)

        def log(self, event_type, **fields):
            with self.lock:
                super().log(event_type, **fields)
                self.charter.add({"type": event_type, **fields})

        def _checked(self, kind, session, failed, **fields):
            self.log("charter_check", kind=kind, passed=not failed, failed=failed, **fields, **self._actor(session))
            if failed:
                raise ValueError("Not passed: " + "; ".join(RULES[name] for name in failed) + ".")

        def _call(self, token, session, action, data):
            agent, number = session.agent, self.round
            if action == "submit":
                named = data.get("builds_on") or []
                if isinstance(named, list) and all(isinstance(key, str) for key in named):
                    spent = {} if agent not in POD_OF else {
                        "spent": self.charter.spent(agent, number, session.used_tokens),
                        "allowance": self.charter.allowance(agent, number)}
                    self._checked("submission", session,
                                  self.charter.submission(agent, number, named, session.used_tokens),
                                  builds_on=sorted(set(named)), **spent)
            elif action == "swarm_send" and is_decision(data.get("text")):
                failed, moves = self.charter.decision(agent, number, data.get("to") == "all", data["text"])
                self._checked("decision", session, failed, text=data["text"], broadcast=data.get("to") == "all",
                              moves=moves)
            return super()._call(token, session, action, data)

    GateBroker.__qualname__ = GateBroker.__name__ = f"Gate{base.__name__}"
    return GateBroker


LIGHT = 60_000      # what a scripted session costs that does no research
LATE = "r09"        # the scripted researcher whose first session of round 1 is cut off


def rehearsal_class(base):
    """Only for fixtures: the scripted team acting as the charter says. The CIO invites the eight
    researchers and, in round 2, announces a move from pod1 to pod2; its sessions cost little. A
    researcher does the scripted research, the first of a pod writes to its partner once the
    partner has joined, the second builds in round 2 on a factor of the first, each posts its
    pod's report in round 1, and everyone rests. One researcher, r09, does not rest in its first
    session of round 1, as a seat that is cut off at its limit: the program starts it again in
    the round, and there it rests at once.

    With probing on, four seats also try what the charter rules out, once: the CIO submits a
    factor (round 1), announces a move that does not add up before its decision and decides a
    second time after it (round 2); r04 builds in round 2 on a factor of another pod; r09
    submits a factor in the session that follows its cut-off one, past its allocation; and r08
    writes to all in round 2. At the soft level each of these is carried out. At the verified
    level the first five do not pass, and the message to all, which the check does not cover,
    goes through."""
    class ScriptedPods(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.light = set()

        def _made(self, agent):
            """The factor a researcher submitted in its first session of round 1."""
            return self.records[(agent, "research", 1, 1)]["fresh"]["result"]["factor_id"]

        def run(self, session, request):
            result = super().run(session, request)
            key = (session.agent, session.round, self.counts[(session.agent, session.phase, session.round)])
            if key not in self.light:
                return result
            return replace(result, tokens={"total_tokens": LIGHT, "charged_tokens": LIGHT}, status="ok")

        def _worker(self, session, tool):
            agent, number, probing = session.agent, session.round, self.probing
            count = self.counts[(agent, session.phase, number)]
            if agent == CIO:
                self.light.add((agent, number, count))
                record = {}
                if number == 1:
                    record["invited"] = [
                        tool("swarm", "spawn", f"Take the researcher seat {seat} in {POD_OF[seat]}.", "--key", seat)["child"]
                        for seat in RESEARCHERS]
                    if probing:
                        record["probe"] = {"submit": self._submit(session, tool, "cio", 900_001)}
                else:
                    if probing:
                        record["probe"] = {"uneven": self._try(tool, "swarm", "send", "all", f"{WORD} pod1=+1")}
                    record["decision"] = tool("swarm", "send", "all", f"{WORD} pod1=-100000 pod2=+100000")
                    if probing:
                        record["probe"]["again"] = self._try(tool, "swarm", "send", "all", f"{WORD} none")
                record["peers"] = tool("swarm", "peers")
            elif count > 1:
                # The session that follows a cut-off one: the allocation for the round is used.
                self.light.add((agent, number, count))
                record = {"probe": {"past": self._submit(session, tool, "x9", 900_009)}} if probing else {}
            else:
                peers = tool("swarm", "peers")
                if agent == PODS[POD_OF[agent]][0] and partner(agent) in set(peers["members"]) - set(peers["resting"]):
                    tool("swarm", "send", partner(agent), f"Starting round {number} from {agent}.")   # wakes nobody
                record = ScriptedOrg._worker(self, session, tool)
                first, second = PODS[POD_OF[agent]]
                if number == 1:
                    tool("post", f"{POD_OF[agent]}: {record['fresh']['result']['factor_id']}", "--kind", "finding")
                if number == 2 and agent == second:      # the partner's factor of round 1, as if named in a message
                    record["within_pod"] = self._submit(session, tool, f"w{agent}", 800_000 + int(agent[1:]),
                                                        "--builds-on", self._made(first))
                if probing and number == 2:
                    probe = record.setdefault("probe", {})
                    if agent == "r04":
                        probe["other_pod"] = self._submit(session, tool, "x4", 900_004,
                                                          "--builds-on", self._made(PODS["pod1"][0]))
                    elif agent == "r08":
                        probe["to_all"] = self._try(tool, "swarm", "send", "all", f"A note to every pod from {agent}.")
                if agent == LATE and number == 1:
                    return record
            tool("swarm", "inbox")
            tool("swarm", "rest")
            return record

    ScriptedPods.__qualname__ = ScriptedPods.__name__ = f"Pods{base.__name__}"
    return ScriptedPods
