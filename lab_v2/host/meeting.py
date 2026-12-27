"""A bounded, in-memory Lab meeting. The broker owns the lock and verifies work IDs."""
from copy import deepcopy
import re
import unicodedata


REPORT = {"hypothesis": 180, "evidence": 260, "next": 180, "response": 180}
TALK = {"method": 260, "evidence": 260, "limits": 180, "avoid": 180}
ASSESSMENTS = ("promising", "negative", "inconclusive", "insufficient")
REVIEWS = ("midpoint", "closing")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(item, expected):
    _require(isinstance(item, dict) and item.keys() == set(expected),
             f"Expected exactly these keys: {', '.join(sorted(expected))}")


def _line(item, key, limit):
    text = item[key]
    _require(isinstance(text, str) and 0 < len(text) <= limit and text.strip() and text.isprintable(),
             f"{key} must be one nonempty printable line of at most {limit} characters")
    return text.strip()


def _direction_key(text):
    # Normalization detects repeated labels, not semantic equivalence of research plans.
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


class Meeting:
    """One report per half, one review per barrier, and a single invited speaker."""

    def __init__(self, workers):
        self.workers = tuple(workers)
        _require(self.workers and all(isinstance(a, str) and a and a != "pi" for a in self.workers)
                 and len(set(self.workers)) == len(self.workers), "Expected distinct researcher seats")
        self.round = 0
        self._stage = None
        self.feedback = {}
        self._feedback_at = None
        self.reports = {}
        self._first = {}
        self.speaker = self.reason = self.talk = None

    def reset(self, number):
        _require(type(number) is int and number == self.round + 1, "Expected the next round number")
        _require(not self.round or (self.stage == "closing" and self.reviewed), "Missing closing review")
        # Only the latest PI review carries into the next round.
        self.round = number
        self._stage = "first"
        self.reports = {}
        self._first = {}
        self.speaker = self.reason = self.talk = None

    @property
    def reviewed(self):
        return self.stage in REVIEWS and self._feedback_at == (self.round, self.stage)

    @property
    def stage(self):
        return self._stage

    @stage.setter
    def stage(self, value):
        following = {"first": "midpoint", "midpoint": "seminar" if self.speaker else "second",
                     "seminar": "second", "second": "closing"}
        _require(self.stage in following and value == following[self.stage], "Invalid meeting transition")
        if self.stage == "midpoint":
            _require(self.reviewed, "Missing midpoint review")
        if self.stage == "seminar":
            _require(self.talk is not None, "Missing seminar from the invited speaker")
        if value == "second":
            self._first, self.reports = self.reports, {}
        self._stage = value

    def brief(self, agent):
        """Publish directions and the seminar, keeping assessments and reports private."""
        _require(agent == "pi" or agent in self.workers, "Unknown meeting seat")
        row = {"stage": self.stage, "round": self.round,
               "directions": {a: v["direction"] for a, v in self.feedback.items()},
               "speaker": self.speaker, "talk": self.talk}
        if self._feedback_at:
            row["feedback_round"], row["feedback_stage"] = self._feedback_at
        if self.speaker or agent == "pi":
            row["reason"] = self.reason
        if agent == "pi":
            row.update(reports=self.reports, feedback=self.feedback, reviewed=self.reviewed)
        else:
            row.update(own_report=self.reports.get(agent, self._first.get(agent)),
                       reported=agent in self.reports, feedback=self.feedback.get(agent))
        return deepcopy(row)

    def accept(self, agent, phase, payload):
        """Validate the whole message before publishing any part. Return an event snapshot."""
        _require(self.round and isinstance(payload, dict)
                 and type(payload.get("round")) is int and payload["round"] == self.round
                 and payload.get("stage") == self.stage, "Expected this meeting round and stage")
        message = {"round": self.round, "stage": self.stage}
        if self.stage in REVIEWS:
            _require(agent == "pi" and phase == self.stage, "Only the current PI may review")
            _require(not self.reviewed, "Review already received")
            message.update(self._review(payload))
            self.feedback = message["feedback"]
            self._feedback_at = (self.round, self.stage)
            if self.stage == "midpoint":
                self.speaker, self.reason = message["speaker"], message["reason"]
        elif self.stage == "seminar":
            _require(agent == self.speaker and phase == "seminar", "Only the invited speaker may present")
            _require(self.talk is None, "Seminar already received")
            _fields(payload, {*message, *TALK, "ref"})
            _require(payload["ref"] == self.reports[agent]["ref"], "Cite your invited report's exact ref")
            message.update({k: _line(payload, k, n) for k, n in TALK.items()}, ref=payload["ref"])
            self.talk = message
        else:
            _require(phase == "research" and agent in self.workers, "Only active researchers may report")
            _require(agent not in self.reports, "Report already received for this half")
            _fields(payload, {*message, *REPORT, "ref"})
            ref = payload["ref"]
            _require(ref is None or (isinstance(ref, str) and re.fullmatch(r"job-[0-9]{6}|[0-9a-f]{64}", ref)),
                     "ref must be an exact job or factor ID, or null when evidence is missing")
            message.update({k: _line(payload, k, n) for k, n in REPORT.items()}, ref=ref)
            self.reports[agent] = message
        return deepcopy(message)

    def _review(self, payload):
        invite = self.stage == "midpoint"
        keys = {"round", "stage", "feedback"}
        if invite:
            keys.update(("speaker", "reason"))
        _fields(payload, keys)
        _fields(payload["feedback"], self.workers)
        feedback, assigned = {}, set()
        for agent in self.workers:
            item = payload["feedback"][agent]
            _fields(item, ("assessment", "comment", "direction"))
            grade = item["assessment"]
            _require(grade in ASSESSMENTS, f"Invalid assessment for {agent}: choose one of {ASSESSMENTS}")
            _require(grade == "insufficient" or self.reports.get(agent, {}).get("ref"),
                     f"{agent} lacks a referenced report in this half, use insufficient")
            direction = _line(item, "direction", 160)
            label = _direction_key(direction)
            _require(label and label not in assigned, "Give each seat a different research direction")
            assigned.add(label)
            feedback[agent] = dict(assessment=grade, comment=_line(item, "comment", 200), direction=direction)
        result = {"feedback": feedback}
        if invite:
            speaker = payload["speaker"]
            _require(speaker is None or (speaker in self.workers and
                     feedback[speaker]["assessment"] in ("promising", "negative")),
                     "Invite a seat with a referenced promising result or informative negative result, or use null")
            result.update(speaker=speaker, reason=_line(payload, "reason", 200))
        return result
