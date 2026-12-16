"""L5 v2 lead_team_v2: a reading lead writes research programmes; engineers work down their tests.

v1 (orchestrator/lead_team.py) stays as it ran. What v2 changes, all of it code here, in the
broker or in the scheduler:

- a round has exactly CARDS_PER_ENGINEER cards per engineer, assigned by the seeded rotation;
- a card carries exactly TESTS_PER_CARD tests in the lead's priority order, each with two
  forecasts: `p_holds` (the test holds alone) and `p_adds` (it adds to the team's best set);
- an engineer submits against one test of one of its cards: at most SUBMISSIONS_PER_TEST a test,
  test K only once tests 1 to K-1 of the card are closed, and at most EXTENSIONS_PER_CARD
  free-form extensions a card, only once all its tests are closed;
- every test gets one category computed from the ledger (CATEGORIES), never from anyone's note;
- the lead reflects on every failed card with a `cause`, refused when it contradicts the
  categories (CAUSES);
- the lead's phase is capped and ends on valid output; what it leaves goes to the engineers of
  the round it opens (scheduler);
- the team-union set is the final set; the lead's pick is kept beside it (broker, scheduler).
"""
import random

from orchestrator.lead_team import LESSON_CHARS, OUTCOMES, REASON_CHARS, REFLECTION_VERDICTS, SUMMARY_CHARS, _text
from orchestrator.ledger import FAMILIES, SUPPORT_MARGINAL_T, SUPPORT_SINGLE_T

CARDS_PER_ENGINEER, TESTS_PER_CARD = 2, 5
SUBMISSIONS_PER_TEST, EXTENSIONS_PER_CARD = 3, 2
EXTENSION = "extension"
CARD_FIELDS = {"hypothesis": 600, "mechanism": 1000, "expectation_gap": 800, "prediction": 400,
               "source": 200, "claim": 400, "scope": 600}
TEST_FIELDS = {"description": 400, "observable": 600}
FORECASTS = ("p_holds", "p_adds")
# One per test, from the ledger records of its submissions, in this order of precedence.
CATEGORIES = ("adds", "holds_redundant", "does_not_hold", "near_copy", "unrun")
CAUSES = ("hypothesis", "redundant", "implementation", "untested")
LEAD_SESSIONS_PER_PHASE = 6
# The lead's secondary pick after the last round: a fixed share, reserved from the engineers' base.
SELECT_TOKENS = 500_000


def constants():
    return {"cards_per_engineer": CARDS_PER_ENGINEER, "tests_per_card": TESTS_PER_CARD,
            "submissions_per_test": SUBMISSIONS_PER_TEST, "extensions_per_card": EXTENSIONS_PER_CARD,
            "card_fields": CARD_FIELDS, "test_fields": TEST_FIELDS, "forecasts": list(FORECASTS),
            "categories": list(CATEGORIES), "causes": list(CAUSES), "holds_single_t": SUPPORT_SINGLE_T,
            "reflection_verdicts": list(REFLECTION_VERDICTS), "outcomes": list(OUTCOMES),
            "lesson_chars": LESSON_CHARS, "summary_chars": SUMMARY_CHARS, "reason_chars": REASON_CHARS,
            "lead_sessions_per_phase": LEAD_SESSIONS_PER_PHASE, "assignment": "seeded rotation",
            "lead_phase": "capped at a seat's share of one round; ends on valid output; the rest goes equally "
                          "to the engineers of the round it opens",
            "select_tokens": SELECT_TOKENS, "final_set": "team union; the lead's pick is secondary",
            "same_round_duplicate": "a mark pointing at another submission of the same test is ignored; "
                                    "the record's own scores decide",
            "close_is_activity": True}


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number from 0 to 1")
    return float(value)


def _t(value, se):
    return value / se if value is not None and se else None


def score_verdict(record):
    """The ledger's verdict rule (orchestrator/ledger.py) applied to a record's own scores."""
    if record.get("marginal_bps") is not None:
        t = _t(record["marginal_bps"], record.get("marginal_se_bps"))
        return "supported" if t is not None and t >= SUPPORT_MARGINAL_T else "failed"
    t = _t(record.get("pnl_bps"), record.get("se_bps"))
    return "supported" if t is not None and t >= SUPPORT_SINGLE_T else "failed"


def effective_verdict(record, siblings):
    """The ledger marks a same-round near-copy as failed, keeping the record that sorts first. Two
    variants of one test are expected to be near-copies of each other, so a mark that points at
    another submission of the same test is ignored and the record's own scores decide. A near-copy
    of anything else stays failed."""
    duplicate_of = record.get("same_round_duplicate_of")
    if duplicate_of is not None and duplicate_of in siblings:
        return score_verdict(record)
    return record["verdict"]


def judge_test(records):
    """One test's result from the ledger records of its submissions. `holds` is None when nothing was
    scored; `adds` is None when nothing was submitted."""
    siblings = {record.get("id") for record in records}
    accepted = [record for record in records if record["status"] == "accepted"]
    alone = [t for t in (_t(r.get("pnl_bps"), r.get("se_bps")) for r in accepted) if t is not None]
    marginal = [t for t in (_t(r.get("marginal_bps"), r.get("marginal_se_bps")) for r in accepted) if t is not None]
    adds = any(effective_verdict(record, siblings) == "supported" for record in records)
    holds = any(t >= SUPPORT_SINGLE_T for t in alone)
    gated = any(record["status"] == "refused_near_copy" for record in records)
    category = ("adds" if adds else "holds_redundant" if holds else "does_not_hold" if accepted
                else "near_copy" if gated else "unrun")
    return {"category": category, "holds": holds if accepted else None,
            "adds": None if category == "unrun" else adds,
            "submissions": len(records), "accepted": len(accepted),
            "refused_near_copy": sum(record["status"] == "refused_near_copy" for record in records),
            "best_alone_t": max(alone, default=None), "best_marginal_t": max(marginal, default=None)}


def brier(pairs):
    """Brier score of (forecast, outcome) pairs, beside a constant forecast at the realized rate."""
    if not pairs:
        return {"n": 0, "brier": None, "rate": None, "brier_constant_rate": None, "brier_constant_half": None}
    rate = sum(outcome for _, outcome in pairs) / len(pairs)
    return {"n": len(pairs), "brier": sum((p - outcome) ** 2 for p, outcome in pairs) / len(pairs),
            "rate": rate, "brier_constant_rate": rate * (1 - rate), "brier_constant_half": 0.25}


class ProgrammeBook:
    """Cards with their tests, the engineers' notes, the harness's results and the lead's reflections."""

    def __init__(self, engineers, seed, reading=()):
        self.engineers, self.seed, self.reading = tuple(engineers), seed, frozenset(reading)
        self.cards = {}            # id -> card (with round and engineer)
        self.results = {}          # id -> harness result, set when the card's round closes
        self.reflections = {}      # round reflected on -> reflection
        self.proposed = None       # cards proposed for the next round, until it opens
        self.current = {}          # engineer -> card IDs of the open round
        self.closing = {}          # (card, test) -> the engineer's note, for the open round
        self.counts = {}           # (card, test or "extension") -> submissions in the open round

    @property
    def cards_per_round(self):
        return CARDS_PER_ENGINEER * len(self.engineers)

    # The lead's side -------------------------------------------------------------------------

    def failed_cards(self, number):
        return sorted(key for key, card in self.cards.items()
                      if card["round"] == number and self.results.get(key, {}).get("status") != "supported")

    def _check_cause(self, key, cause):
        result = self.results[key]
        tests = result["tests"]
        untested = all(test["category"] == "unrun" for test in tests) and not result["extensions"]["submissions"]
        if cause not in CAUSES:
            raise ValueError(f"{key}: cause must be one of {', '.join(CAUSES)}")
        if untested != (cause == "untested"):
            raise ValueError(f"{key}: cause is 'untested' exactly when no test of the card was run "
                             f"(here: {'none run' if untested else 'tests were run'})")
        if cause == "hypothesis" and any(test["holds"] for test in tests):
            held = ", ".join(str(test["test"]) for test in tests if test["holds"])
            raise ValueError(f"{key}: cause cannot be 'hypothesis': test {held} held alone "
                             f"(single-factor t >= {SUPPORT_SINGLE_T:g}); it failed to add to the team's set")

    def reflect(self, next_round, data):
        previous = next_round - 1
        if previous < 1:
            raise ValueError("There is nothing to reflect on before the first round")
        summary, notes = data.get("summary"), data.get("cards")
        _text(summary, SUMMARY_CHARS, "summary")
        if not isinstance(notes, dict):
            raise ValueError('Give "cards": {card_id: {"verdict": keep|revise|drop, "cause": '
                             f'{"|".join(CAUSES)}, "lesson": text}}}}')
        failed = self.failed_cards(previous)
        checked = {}
        for key, note in sorted(notes.items()):
            if key not in self.results:
                raise ValueError(f"{key} is not a card from a closed round")
            if not isinstance(note, dict) or note.get("verdict") not in REFLECTION_VERDICTS:
                raise ValueError(f"{key}: verdict must be one of {', '.join(REFLECTION_VERDICTS)}")
            entry = {"verdict": note["verdict"], "lesson": _text(note.get("lesson"), LESSON_CHARS, "lesson")}
            if key in failed:
                self._check_cause(key, note.get("cause"))
                entry["cause"] = note["cause"]
            checked[key] = entry
        missing = [key for key in failed if key not in notes]
        if missing:
            raise ValueError("Reflect on every failed card of the last round first: " + ", ".join(missing))
        self.reflections[previous] = {"round": previous, "summary": summary.strip(), "cards": checked}
        return self.reflections[previous]

    def propose(self, next_round, data):
        if next_round > 1 and (next_round - 1) not in self.reflections:
            raise ValueError("Reflect on the last round with qr-reflect before proposing new cards: "
                             + ", ".join(self.failed_cards(next_round - 1) or ["(no failed cards)"]))
        cards = data.get("cards")
        if not isinstance(cards, list) or len(cards) != self.cards_per_round:
            raise ValueError(f"Propose exactly {self.cards_per_round} cards in one call "
                             f"({CARDS_PER_ENGINEER} for each engineer)")
        checked = []
        for card in cards:
            if not isinstance(card, dict):
                raise ValueError("Each card is a JSON object")
            entry = {name: _text(card.get(name), limit, name) for name, limit in CARD_FIELDS.items()}
            if card.get("family") not in FAMILIES:
                raise ValueError(f"Card family must be one of {', '.join(FAMILIES)}")
            tests = card.get("tests")
            if not isinstance(tests, list) or len(tests) != TESTS_PER_CARD:
                raise ValueError(f"Each card has exactly {TESTS_PER_CARD} tests, most important first")
            checked_tests = []
            for position, test in enumerate(tests, 1):
                if not isinstance(test, dict):
                    raise ValueError("Each test is a JSON object")
                checked_tests.append({
                    "test": position,
                    **{name: _text(test.get(name), limit, f"tests[{position}].{name}")
                       for name, limit in TEST_FIELDS.items()},
                    **{name: _probability(test.get(name), f"tests[{position}].{name}") for name in FORECASTS}})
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
            checked.append({**entry, "family": card["family"], "tests": checked_tests,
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
        self.current, self.closing, self.counts = {agent: [] for agent in order}, {}, {}
        for index, card in enumerate(self.proposed):
            key = f"c{number:02d}-{index + 1:02d}"
            agent = order[(offset + index) % len(order)]
            self.cards[key] = {"id": key, "round": number, "engineer": agent, **card}
            self.current[agent].append(key)
        self.proposed = None
        return {agent: list(keys) for agent, keys in self.current.items()}

    def close_round(self, number, records):
        """Each test's category from the ledger records of its round; the engineer's note beside it."""
        results = []
        for key in sorted(k for k, card in self.cards.items() if card["round"] == number):
            mine = [record for record in records if record.get("card") == key]
            tests = []
            for test in self.cards[key]["tests"]:
                note = self.closing.get((key, test["test"]))
                tests.append({"test": test["test"],
                              **judge_test([r for r in mine if r.get("test") == test["test"]]),
                              "engineer_outcome": note["outcome"] if note else "unclosed",
                              "engineer_reason": note["reason"] if note else None,
                              **{name: test[name] for name in FORECASTS}})
            extra = [record for record in mine if record.get("test") == EXTENSION]
            siblings = {record.get("id") for record in extra}
            extensions = {"submissions": len(extra), "accepted": sum(r["status"] == "accepted" for r in extra),
                          "adds": sum(effective_verdict(r, siblings) == "supported" for r in extra)}
            supported = any(test["category"] == "adds" for test in tests) or extensions["adds"] > 0
            result = {"card": key, "round": number, "status": "supported" if supported else "failed",
                      "tests": tests, "extensions": extensions, "submissions": len(mine)}
            self.results[key] = result
            results.append(result)
        self.current, self.closing, self.counts = {}, {}, {}
        return results

    # The engineers' side ---------------------------------------------------------------------

    def _mine(self, agent, key):
        if key not in self.current.get(agent, []):
            raise ValueError("Use --card ID, one of the cards assigned to you this round: "
                             + ", ".join(self.current.get(agent, [])))
        return self.cards[key]

    @staticmethod
    def _test_number(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, str) and value.isdigit():
            value = int(value)
        return value if isinstance(value, int) and 1 <= value <= TESTS_PER_CARD else None

    def _open_test(self, key):
        """The first test of the card that is not closed, or None when all are."""
        return next((k for k in range(1, TESTS_PER_CARD + 1) if (key, k) not in self.closing), None)

    def check_submission(self, agent, key, test):
        """The card and the test a submission counts against; refuses what the rules do not allow."""
        card = self._mine(agent, key)
        current = self._open_test(key)
        if test == EXTENSION:
            if current is not None:
                raise ValueError(f"An extension of {key} is allowed only once all its tests are closed "
                                 f"(test {current} is open)")
            if self.counts.get((key, EXTENSION), 0) >= EXTENSIONS_PER_CARD:
                raise ValueError(f"{key} has had its {EXTENSIONS_PER_CARD} extensions")
            return card, EXTENSION
        number = self._test_number(test)
        if number is None:
            raise ValueError(f"Submit with --test K (1 to {TESTS_PER_CARD}) or --test {EXTENSION}")
        if current is None or number != current:
            where = "all its tests are closed" if current is None else f"its open test is {current}"
            raise ValueError(f"{key}: tests are worked in the lead's order and {where}; "
                             f"close a test with qr-close before the next one")
        if self.counts.get((key, number), 0) >= SUBMISSIONS_PER_TEST:
            raise ValueError(f"{key} test {number} has had its {SUBMISSIONS_PER_TEST} submissions; "
                             "close it with qr-close and go on")
        return card, number

    def count_submission(self, key, test):
        self.counts[(key, test)] = self.counts.get((key, test), 0) + 1

    def close(self, agent, data):
        key = data.get("card")
        self._mine(agent, key)
        number = self._test_number(data.get("test"))
        current = self._open_test(key)
        if number is None or number != current:
            raise ValueError(f"Close with --test K: the open test of {key} is "
                             f"{current if current is not None else 'none (all closed)'}")
        if data.get("outcome") not in OUTCOMES:
            raise ValueError(f"--outcome must be one of {', '.join(OUTCOMES)}")
        self.closing[(key, number)] = {"outcome": data["outcome"],
                                       "reason": _text(data.get("reason"), REASON_CHARS, "reason")}
        return {"accepted": True, "next_test": self._open_test(key),
                "note": "The test's result is computed from the ledger when the round closes; "
                        "your note is kept beside it."}

    # Views -----------------------------------------------------------------------------------

    def public_card(self, key):
        card = {k: v for k, v in self.cards[key].items() if k != "engineer"}
        if key in self.results:
            card["result"] = self.results[key]
        return card

    def assigned(self, agent):
        """An engineer's cards of the open round, with where it stands on each."""
        cards = []
        for key in self.current.get(agent, []):
            card = self.public_card(key)
            card["progress"] = {
                "open_test": self._open_test(key),
                "submissions": {str(k): self.counts.get((key, k), 0) for k in range(1, TESTS_PER_CARD + 1)},
                "submissions_per_test": SUBMISSIONS_PER_TEST,
                "extensions_left": EXTENSIONS_PER_CARD - self.counts.get((key, EXTENSION), 0)}
            cards.append(card)
        return cards

    def by_family(self):
        """Tests of closed rounds by family and category: where the team's work has gone."""
        table = {}
        for key, result in self.results.items():
            row = table.setdefault(self.cards[key]["family"], {category: 0 for category in CATEGORIES})
            for test in result["tests"]:
                row[test["category"]] += 1
        return {family: table[family] for family in sorted(table)}

    def lead_view(self, next_round):
        return {"cards": [self.public_card(key) for key in sorted(self.cards)],
                "reflections": [self.reflections[number] for number in sorted(self.reflections)],
                "must_reflect_on": self.failed_cards(next_round - 1) if next_round > 1 else [],
                "reflection_done": next_round == 1 or (next_round - 1) in self.reflections,
                "cards_per_round": self.cards_per_round, "tests_per_card": TESTS_PER_CARD,
                "engineers": len(self.engineers), "tests_by_family": self.by_family()}

    def stats(self):
        closed = list(self.results.values())
        tests = [test for result in closed for test in result["tests"]]
        sources = [card["source"] for card in self.cards.values()]
        families = [card["family"] for card in self.cards.values()]
        causes = {}
        for reflection in self.reflections.values():
            for note in reflection["cards"].values():
                if "cause" in note:
                    causes[note["cause"]] = causes.get(note["cause"], 0) + 1
        return {
            "cards": len(self.cards), "supported": sum(r["status"] == "supported" for r in closed),
            "failed": sum(r["status"] == "failed" for r in closed),
            "tests": len(tests),
            "tests_by_category": {category: sum(t["category"] == category for t in tests) for category in CATEGORIES},
            "tests_by_round": {str(number): {category: sum(
                t["category"] == category for r in closed if r["round"] == number for t in r["tests"])
                for category in CATEGORIES} for number in sorted({r["round"] for r in closed})},
            "unclosed_tests": sum(t["engineer_outcome"] == "unclosed" for t in tests),
            "extensions": {"submissions": sum(r["extensions"]["submissions"] for r in closed),
                           "adds": sum(r["extensions"]["adds"] for r in closed)},
            "forecast_holds": brier([(t["p_holds"], float(t["holds"])) for t in tests if t["holds"] is not None]),
            "forecast_adds": brier([(t["p_adds"], float(t["adds"])) for t in tests if t["adds"] is not None]),
            # In round 1 there is no team set yet, so "adds" is the standalone rule: report it apart.
            "forecast_adds_round_1": brier([(t["p_adds"], float(t["adds"])) for r in closed if r["round"] == 1
                                            for t in r["tests"] if t["adds"] is not None]),
            "forecast_adds_later_rounds": brier([(t["p_adds"], float(t["adds"])) for r in closed if r["round"] > 1
                                                 for t in r["tests"] if t["adds"] is not None]),
            "reflections": len(self.reflections), "reflection_causes": causes,
            "sources": {"derived": sum(s == "derived" for s in sources),
                        "notes": sum("/notes/" in s for s in sources),
                        "full_texts": sum("/papers/" in s for s in sources),
                        "distinct": len(set(sources))},
            "largest_family_share": (max(families.count(f) for f in set(families)) / len(families)
                                     if families else None),
            "learns_from_links": sum(len(card["learns_from"]) for card in self.cards.values())}
