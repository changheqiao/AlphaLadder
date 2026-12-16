"""L5 lead_team: one lead proposes hypothesis cards and reflects; engineers implement and validate.

Every rule of the division of labour is code here or in the broker, not prompt text:

- only the lead proposes cards (`qr-propose`) and reflects (`qr-reflect`); the lead cannot submit
  factors or run quick checks;
- a card must fill every schema field; `learns_from` must name earlier cards and may be empty
  only while there are none; `source` is a file in the lead's reading list or "derived";
- from round 2 the lead must reflect on every failed card of the previous round before it may
  propose the next round's cards;
- cards are assigned to engineers by a seeded rule, and an engineer may submit only against a
  card assigned to it in the current round (the card's hypothesis and family go in the ledger);
- each card's result is computed by the harness from the ledger (supported if any of its
  submissions is supported), next to the engineer's own closing note;
- the lead picks the final set; the program's team-union set is logged next to it.
"""
import random

from orchestrator.ledger import FAMILIES

CARDS_MIN, CARDS_MAX = 3, 6
CARD_FIELDS = {"hypothesis": 600, "mechanism": 1000, "expectation_gap": 800, "observable": 600,
               "prediction": 400, "source": 200}
REFLECTION_VERDICTS = ("keep", "revise", "drop")
OUTCOMES = ("works", "fails", "infeasible")
LESSON_CHARS, SUMMARY_CHARS, REASON_CHARS = 1000, 3000, 1000
LEAD_SESSIONS_PER_PHASE = 6


def constants():
    return {"cards_min": CARDS_MIN, "cards_max": CARDS_MAX, "card_fields": CARD_FIELDS,
            "reflection_verdicts": list(REFLECTION_VERDICTS), "outcomes": list(OUTCOMES),
            "lesson_chars": LESSON_CHARS, "summary_chars": SUMMARY_CHARS, "reason_chars": REASON_CHARS,
            "lead_sessions_per_phase": LEAD_SESSIONS_PER_PHASE, "assignment": "seeded rotation",
            "seat_spend": "fresh sessions while the phase share is left and the last session did work"}


def _text(value, limit, name):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        raise ValueError(f"Card field {name!r} must be text of 1 to {limit} characters")
    return value.strip()


class CardBook:
    """Cards, closing notes, card results and reflections of one trial."""

    def __init__(self, engineers, seed, reading=()):
        self.engineers, self.seed, self.reading = tuple(engineers), seed, frozenset(reading)
        self.cards = {}            # id -> card (with round and engineer)
        self.results = {}          # id -> harness result, set when the card's round closes
        self.reflections = {}      # round reflected on -> reflection
        self.proposed = None       # cards proposed for the next round, until it opens
        self.current = {}          # engineer -> card IDs of the open round
        self.closing = {}          # id -> the engineer's note, for the open round

    # The lead's side -------------------------------------------------------------------------

    def failed_cards(self, number):
        return sorted(key for key, card in self.cards.items()
                      if card["round"] == number and self.results.get(key, {}).get("status") != "supported")

    def reflect(self, next_round, data):
        previous = next_round - 1
        if previous < 1:
            raise ValueError("There is nothing to reflect on before the first round")
        summary, notes = data.get("summary"), data.get("cards")
        _text(summary, SUMMARY_CHARS, "summary")
        if not isinstance(notes, dict):
            raise ValueError('Give "cards": {card_id: {"verdict": keep|revise|drop, "lesson": text}}')
        for key, note in notes.items():
            if key not in self.results:
                raise ValueError(f"{key} is not a card from a closed round")
            if not isinstance(note, dict) or note.get("verdict") not in REFLECTION_VERDICTS:
                raise ValueError(f"{key}: verdict must be one of {', '.join(REFLECTION_VERDICTS)}")
            _text(note.get("lesson"), LESSON_CHARS, "lesson")
        missing = [key for key in self.failed_cards(previous) if key not in notes]
        if missing:
            raise ValueError("Reflect on every failed card of the last round first: " + ", ".join(missing))
        self.reflections[previous] = {"round": previous, "summary": summary.strip(),
                                      "cards": {key: {"verdict": note["verdict"], "lesson": note["lesson"].strip()}
                                                for key, note in sorted(notes.items())}}
        return self.reflections[previous]

    def propose(self, next_round, data):
        if next_round > 1 and (next_round - 1) not in self.reflections:
            raise ValueError("Reflect on the last round with qr-reflect before proposing new cards: "
                             + ", ".join(self.failed_cards(next_round - 1) or ["(no failed cards)"]))
        cards = data.get("cards")
        if not isinstance(cards, list) or not CARDS_MIN <= len(cards) <= CARDS_MAX:
            raise ValueError(f"Propose {CARDS_MIN} to {CARDS_MAX} cards in one call")
        checked = []
        for card in cards:
            if not isinstance(card, dict):
                raise ValueError("Each card is a JSON object")
            entry = {name: _text(card.get(name), limit, name) for name, limit in CARD_FIELDS.items()}
            if card.get("family") not in FAMILIES:
                raise ValueError(f"Card family must be one of {', '.join(FAMILIES)}")
            probability = card.get("success_probability")
            if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
                raise ValueError("success_probability must be a number from 0 to 1")
            learns = card.get("learns_from", [])
            if not isinstance(learns, list) or not all(isinstance(key, str) for key in learns):
                raise ValueError("learns_from is a list of card IDs")
            unknown = sorted(set(learns) - set(self.results))
            if unknown:
                raise ValueError("learns_from names cards that are not on record: " + ", ".join(unknown))
            if self.results and not learns:
                raise ValueError("Every card must name in learns_from the earlier cards it builds on or avoids")
            if entry["source"] != "derived" and entry["source"] not in self.reading:
                raise ValueError('source must be a file from your reading list (as listed) or "derived"')
            checked.append({**entry, "family": card["family"], "success_probability": float(probability),
                            "learns_from": sorted(set(learns))})
        self.proposed = checked
        return {"accepted": len(checked), "note": "Cards are assigned to engineers when the round opens; "
                                                  "a later qr-propose in this phase replaces them."}

    # Round transitions -----------------------------------------------------------------------

    def open_round(self, number):
        if self.proposed is None:
            raise RuntimeError("No cards for this round")
        order = list(self.engineers)
        offset = random.Random(f"{self.seed}:{number}").randrange(len(order))
        self.current, self.closing = {agent: [] for agent in order}, {}
        for index, card in enumerate(self.proposed):
            key = f"c{number:02d}-{index + 1:02d}"
            agent = order[(offset + index) % len(order)]
            self.cards[key] = {"id": key, "round": number, "engineer": agent, **card}
            self.current[agent].append(key)
        self.proposed = None
        return {agent: list(keys) for agent, keys in self.current.items()}

    def close_round(self, number, records):
        """Each card's result from the ledger records of its round; the engineer's note beside it."""
        results = []
        for key in sorted(k for k, card in self.cards.items() if card["round"] == number):
            mine = [record for record in records if record.get("card") == key]
            supported = [record for record in mine if record["verdict"] == "supported"]
            best = max((record for record in mine if record["status"] == "accepted"),
                       key=lambda record: (record.get("marginal_bps") if record.get("marginal_bps") is not None
                                           else record.get("pnl_bps") or 0.0, record["id"]), default=None)
            note = self.closing.get(key)
            result = {"card": key, "round": number, "status": "supported" if supported else "failed",
                      "submissions": len(mine), "accepted": sum(r["status"] == "accepted" for r in mine),
                      "refused_near_copy": sum(r["status"] == "refused_near_copy" for r in mine),
                      "best": None if best is None else {k: best.get(k) for k in (
                          "id", "pnl_bps", "se_bps", "marginal_bps", "marginal_se_bps")},
                      "engineer_outcome": note["outcome"] if note else "unclosed",
                      "engineer_reason": note["reason"] if note else None,
                      "success_probability": self.cards[key]["success_probability"]}
            self.results[key] = result
            results.append(result)
        self.current, self.closing = {}, {}
        return results

    # The engineers' side ---------------------------------------------------------------------

    def assigned(self, agent):
        return [self.public_card(key) for key in self.current.get(agent, [])]

    def check_card(self, agent, key):
        if key not in self.current.get(agent, []):
            raise ValueError("Submit with --card ID, one of the cards assigned to you this round: "
                             + ", ".join(self.current.get(agent, [])))
        return self.cards[key]

    def close(self, agent, data):
        key = data.get("card")
        self.check_card(agent, key)
        if data.get("outcome") not in OUTCOMES:
            raise ValueError(f"--outcome must be one of {', '.join(OUTCOMES)}")
        self.closing[key] = {"outcome": data["outcome"], "reason": _text(data.get("reason"), REASON_CHARS, "reason")}
        return {"accepted": True, "note": "The card's result is computed from the ledger when the round closes; "
                                          "your note is kept beside it."}

    # Views -----------------------------------------------------------------------------------

    def public_card(self, key):
        card = {k: v for k, v in self.cards[key].items() if k != "engineer"}
        if key in self.results:
            card["result"] = self.results[key]
        return card

    def lead_view(self, next_round):
        return {"cards": [self.public_card(key) for key in sorted(self.cards)],
                "reflections": [self.reflections[number] for number in sorted(self.reflections)],
                "must_reflect_on": self.failed_cards(next_round - 1) if next_round > 1 else [],
                "reflection_done": next_round == 1 or (next_round - 1) in self.reflections,
                "cards_per_round": [CARDS_MIN, CARDS_MAX], "engineers": len(self.engineers)}

    def stats(self):
        closed = list(self.results.values())
        brier = (sum((r["success_probability"] - (r["status"] == "supported")) ** 2 for r in closed) / len(closed)
                 if closed else None)
        return {"cards": len(self.cards), "supported": sum(r["status"] == "supported" for r in closed),
                "failed": sum(r["status"] == "failed" for r in closed),
                "unclosed": sum(r["engineer_outcome"] == "unclosed" for r in closed),
                "reflections": len(self.reflections),
                "lead_probability_brier": brier,
                "learns_from_links": sum(len(card["learns_from"]) for card in self.cards.values())}
