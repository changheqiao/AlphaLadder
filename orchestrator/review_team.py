"""L4 review_team: L3 plus one reviewer seat. Enforced by code:

- after each round closes, the reviewer must give a typed verdict and reason for every factor in
  the round's review queue (the round's accepted factors, best single-factor CV first, at most
  REVIEW_CAP), and may veto up to VETO_CAP of those it judged not ok;
- the reviewer cannot submit factors or run quick checks, and sees only closed rounds;
- vetoed factors are left out of the team's best set, the marginal base and the final selection;
  the final set without the vetoes is selected by the same rule and kept beside it (and scored on
  the OOS as the pool set), so the reviewer's effect is measured at no extra cost;
- reviews reach the researchers with the ledger from the next round, the author shown as
  "reviewer";
- a reviewer that leaves its queue unreviewed fails the cell, like a lead without cards.
"""

VERDICTS = ("ok", "overfit_risk", "hypothesis_mismatch", "duplicate")
REVIEW_CAP, VETO_CAP, REASON_CHARS = 20, 5, 1000
REVIEWER = "reviewer"
REVIEWER_SESSIONS_PER_PHASE = 6


def constants():
    return {"verdicts": list(VERDICTS), "review_cap": REVIEW_CAP, "veto_cap": VETO_CAP,
            "reason_chars": REASON_CHARS, "sessions_per_phase": REVIEWER_SESSIONS_PER_PHASE,
            "seat_spend": "fresh sessions while the phase share is left and the last session did work",
            "queue": "the round's accepted factors, best single-factor CV first"}


class ReviewBook:
    def __init__(self):
        self.queues = {}       # round -> factor IDs the reviewer must review
        self.reviews = {}      # round -> {factor_id: {"verdict", "reason", "vetoed"}}
        self.vetoed = set()

    def queue(self, number, records):
        accepted = [r for r in records if r["status"] == "accepted"]
        seen, order = set(), []
        for record in sorted(accepted, key=lambda r: (-(r.get("pnl_bps") or 0.0), r["id"])):
            if record["id"] not in seen:
                seen.add(record["id"])
                order.append(record["id"])
        self.queues[number] = order[:REVIEW_CAP]
        return self.queues[number]

    def pending(self, number):
        return number in self.queues and bool(self.queues[number]) and number not in self.reviews

    def review(self, number, data):
        if number not in self.queues:
            raise ValueError("There is no closed round to review")
        reviews, veto = data.get("reviews"), data.get("veto", [])
        queue = self.queues[number]
        if not isinstance(reviews, dict) or set(reviews) != set(queue):
            missing = sorted(set(queue) - set(reviews or {}))
            extra = sorted(set(reviews or {}) - set(queue))
            raise ValueError("Review every factor in your queue and nothing else. Missing: "
                             f"{', '.join(missing) or 'none'}; not in the queue: {', '.join(extra) or 'none'}")
        for key, note in reviews.items():
            if not isinstance(note, dict) or note.get("verdict") not in VERDICTS:
                raise ValueError(f"{key}: verdict must be one of {', '.join(VERDICTS)}")
            reason = note.get("reason")
            if not isinstance(reason, str) or not 0 < len(reason.strip()) <= REASON_CHARS:
                raise ValueError(f"{key}: give a reason of 1 to {REASON_CHARS} characters")
        if not isinstance(veto, list) or len(veto) > VETO_CAP or len(set(veto)) != len(veto):
            raise ValueError(f"veto is a list of at most {VETO_CAP} distinct factor IDs")
        for key in veto:
            if key not in reviews or reviews[key]["verdict"] == "ok":
                raise ValueError(f"{key}: you can veto only a factor you reviewed as not ok")
        # A later review of the same round, in the same phase, replaces the earlier one.
        self.reviews[number] = {key: {"verdict": note["verdict"], "reason": note["reason"].strip(),
                                      "vetoed": key in veto} for key, note in sorted(reviews.items())}
        self.vetoed = {key for notes in self.reviews.values() for key, note in notes.items() if note["vetoed"]}
        return self.reviews[number]

    def stats(self):
        notes = [note for round_notes in self.reviews.values() for note in round_notes.values()]
        return {"reviewed": len(notes), "vetoed": sorted(self.vetoed),
                "by_verdict": {verdict: sum(note["verdict"] == verdict for note in notes) for verdict in VERDICTS},
                "rounds_reviewed": sorted(self.reviews)}
