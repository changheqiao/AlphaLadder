"""The unseal rules: one set of functions judges the real scores and the simulated windows that give each rule's odds."""
import json

import numpy as np
import pytest

from analysis import unseal as u
from analysis import verdicts as v
from score import score_slate
from tests.test_slate import archive, arguments, built, grid, small_grid, written  # noqa: F401  (fixtures)

DAYS = [f"2026-{month:02}-{day:02}" for month in (8, 9, 10, 11) for day in range(1, 27)][:64]


def cell(family, design, n, seed, model="m"):
    return {"id": f"{family}-{design}-{model}-{n}-{seed}", "family": family, "design": design, "model": model, "n": n, "seed": seed}


def book(cells, levels, *, days=64, noise=2.0, common=0.0, seed=1, references=None, rank=0.02):
    """Daily PnL of a cell: its level plus independent noise, with noise common to all cells on a day. Rank IC follows PnL."""
    rng = np.random.default_rng(seed)
    shock = common * rng.normal(size=days)
    pnl = np.array([level + shock + noise * rng.normal(size=days) for level in levels])
    rank_ic = rank * pnl
    extra = references or {"ten_factors": (1.0, 1.0)}
    given = {name: {"pnl": level + scale * rng.normal(size=days), "rank_ic": 0.01 + 0.01 * rng.normal(size=days)}
             for name, (level, scale) in extra.items()}
    return u.Book(cells, DAYS[:days] if days <= 64 else range(days), pnl, rank_ic, given)


TEAM = [cell("E3", design, 4, seed) for design in ("L0", "L1", "L2") for seed in (1, 2, 3)]


def test_conditions_join_the_sweeps_of_one_design_and_weigh_the_same():
    cells = [cell("E1", "L0", 1, 1), cell("E1r", "L0", 1, 1), cell("E3", "L2", 4, 1), cell("anchor", "L2", 4, 1), cell("E1", "L0", 4, 1)]
    made = book(cells, [1.0] * 5)
    assert made.conditions == [("E1", "m", "L0", 1), ("E3", "m", "L2", 4), ("E1", "m", "L0", 4)]
    assert made.average.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0])
    assert made.average[0].tolist() == [0.5, 0.5, 0, 0, 0] and made.average[1].tolist() == [0, 0, 0.5, 0.5, 0]
    with pytest.raises(ValueError, match="one row per cell"):
        u.Book(cells, DAYS, np.zeros((5, 63)), np.zeros((5, 64)), {})


def test_a_signal_needs_one_standard_error_and_two_of_three_parts():
    flat = np.zeros((1, 60))
    made = lambda pnl: u.Book([cell("E3", "L0", 4, 1)], range(60), pnl, flat, {})
    development = made(np.ones((1, 60)))
    judged = lambda pnl: u.judge(made(pnl), development)["signal"]["outcome"]
    early = np.zeros((1, 60))
    early[0, :20] = 3.0                                              # t is high, but two thirds of the window are zero
    assert judged(early) == "undecided"
    early[0, 20:40] = 0.5
    assert judged(early) == "support"
    assert judged(np.full((1, 60), -1.0)) == "contradict" and judged(np.zeros((1, 60))) == "contradict"
    assert judged(np.array([[5.0, -4.0] * 30])) == "undecided"       # positive mean, less than one standard error


def test_paired_rules_need_a_majority_in_the_same_direction_and_the_rank_ic():
    cells = [cell("E1", "L0", n, seed) for seed in (1, 2, 3, 4, 5, 6) for n in (1, 4)] + [
        cell("E1r", "L0", n, seed) for seed in range(1, 13) for n in (1, 4)]
    levels = lambda gap: [2.0 + (gap if item["n"] == 4 else 0.0) for item in cells]
    development = book(cells, levels(1.0))
    up, down = (u.judge(book(cells, levels(gap), noise=0.5), development)["four_beat_one"] for gap in (1.0, -1.0))
    assert (up["outcome"], down["outcome"], up["pairs"]) == ("support", "contradict", 18)
    flat = u.judge(book(cells, levels(0.0), noise=0.0), development)["four_beat_one"]
    assert (flat["outcome"], flat["pairs"], flat["pairs_up"]) == ("undecided", 18, 0)
    # The rank IC is a sign check: a real PnL gain with a lower rank IC is not support.
    made = book(cells, levels(1.0), noise=0.5)
    made.rank_ic = -made.rank_ic
    assert u.judge(made, development)["four_beat_one"]["outcome"] == "undecided"
    # Differences by hand, the same small wobble every day: the mean is far above zero, so only the count of pairs decides.
    made = book(cells, levels(0.0), noise=0.0)
    bench = {(item["family"], item["seed"]): i for i, item in enumerate(cells) if item["n"] == 1}
    team = {(item["family"], item["seed"]): i for i, item in enumerate(cells) if item["n"] == 4}
    wobble = np.tile([0.1, -0.1], 32)

    def judged(gaps, day=wobble, rank=0.01):
        for key, gap in zip(sorted(bench), gaps):
            made.pnl[team[key]] = made.pnl[bench[key]] + gap + day
            made.rank_ic[bench[key]], made.rank_ic[team[key]] = 0.0, rank
        return u.judge(made, development)["four_beat_one"]

    ten, eleven = judged([3.0] * 10 + [-0.5] * 8), judged([3.0] * 11 + [-0.5] * 7)
    assert ten["t"] > 5 and (ten["pairs_up"], ten["outcome"]) == (10, "undecided")
    assert (eleven["pairs_up"], eleven["outcome"]) == (11, "support")
    ten, eleven = judged([-3.0] * 10 + [0.5] * 8, rank=-0.01), judged([-3.0] * 11 + [0.5] * 7, rank=-0.01)
    assert ten["t"] < -5 and (ten["outcome"], eleven["outcome"]) == ("undecided", "contradict")
    # Every pair a little up, on days that swing by a hundred times as much: less than one standard error.
    rough = judged([0.05] * 18, day=50 * wobble)
    assert 0 < rough["t"] < 1 and (rough["pairs_up"], rough["outcome"]) == (18, "undecided")


def test_design_rules_pair_the_named_cells_only():
    cells = [cell("S5", "L3", 4, seed) for seed in (1, 2, 3)] + [cell("S6a", design, 4, seed) for design in ("L0", "L2") for seed in (1, 2, 3)]
    cells += [cell("S5c", "L5v2", 4, seed) for seed in (1, 2, 3)]
    cells += [cell("S6a", "L2", 2, seed) for seed in (1, 2, 3)]      # a smaller team is not a partner
    levels = [{"S5": 4.0, "S5c": 1.0}.get(item["family"], 3.0 if item["design"] == "L2" else 2.0) for item in cells]
    made, development = book(cells, levels, noise=0.1), book(cells, levels)
    judged = u.judge(made, development)
    assert {rule: judged[rule]["outcome"] for rule in u.DESIGN_PAIRS} == {
        "ledger_l2": "support", "ledger_l0": "support", "roles": "contradict"}
    assert all(judged[rule]["pairs"] == 3 for rule in u.DESIGN_PAIRS)
    two = [item for item in cells if item["seed"] != 3]
    small = u.judge(book(two, [4.0] * len(two)), book(two, [4.0] * len(two)))
    assert small["ledger_l2"]["outcome"] == "undecided" and "fewer than three" in small["ledger_l2"]["reason"]
    # Every pair must agree: one seed the other way keeps it undecided.
    made.pnl[1] -= 3.5
    assert u.judge(made, development)["ledger_l2"]["outcome"] == "undecided"


def test_beating_the_baseline_compares_scaled_books():
    cells = [cell("E3", "L0", 4, seed) for seed in range(1, 13)]
    strong = {"ten_factors": (0.5, 1.0)}
    development = book(cells, [2.0] * 12, noise=2.0, references=strong)
    judged = u.judge(book(cells, [2.0] * 12, references=strong), development)["beats_ten_factors"]
    assert judged["outcome"] == "support" and judged["conditions_above"] == 1.0
    # A quieter baseline is not beaten because the agents are louder: both are scaled by their own development SD.
    weak = book(cells, [2.0] * 12, references={"ten_factors": (2.0, 0.2)})
    assert u.judge(weak, book(cells, [2.0] * 12, references={"ten_factors": (2.0, 0.2)}))["beats_ten_factors"]["outcome"] != "support"
    louder = book(cells, [2.0] * 12, noise=2.0, references=strong)
    before = u.judge(louder, development)["beats_ten_factors"]["t"]
    louder.pnl, development.pnl = louder.pnl * 10, development.pnl * 10
    assert u.judge(louder, development)["beats_ten_factors"]["t"] == pytest.approx(before)
    assert "beats_brute_32" not in u.judge(louder, development)      # no such reference in this book
    # So is the baseline, and the volatilities are the development days': a window twice as large counts twice.
    for made in (louder, development):
        pnl, rank_ic = made.references["ten_factors"]
        made.references["ten_factors"] = (10 * pnl, rank_ic)
    assert u.judge(louder, development)["beats_ten_factors"]["t"] == pytest.approx(before)
    window = book(cells, [2.0] * 12, noise=0.0, references=strong)
    window.pnl = window.pnl + np.tile([0.5, -0.5], 32)
    plain = u.judge(window, development)["beats_ten_factors"]
    window.pnl = 2 * window.pnl
    assert u.judge(window, development)["beats_ten_factors"]["t"] > plain["t"] + 0.5


def test_beating_the_baseline_takes_most_of_the_conditions():
    # One condition far above the baseline and four a little below it: the mean is above, the majority is not.
    cells = [cell("E3", f"D{i}", 4, seed) for i in range(5) for seed in (1, 2)]
    given = {"ten_factors": (1.0, 1.0)}
    levels = [30.0 if item["design"] == "D0" else 0.5 for item in cells]
    made = book(cells, levels, noise=1.0, references=given)
    judged = u.judge(made, book(cells, levels, noise=1.0, references=given))["beats_ten_factors"]
    assert judged["t"] > 1 and judged["conditions_above"] == pytest.approx(0.2) and judged["outcome"] == "undecided"
    levels = [30.0 if item["design"] != "D4" else 0.5 for item in cells]
    made = book(cells, levels, noise=1.0, references=given)
    assert u.judge(made, book(cells, levels, noise=1.0, references=given))["beats_ten_factors"]["outcome"] == "support"


def test_ranking_compares_the_order_of_the_designs():
    cells = [cell("E3", f"D{i}", 4, 1) for i in range(9)]
    levels = np.arange(9.0)
    development = book(cells, levels, noise=0.1)
    assert u.judge(book(cells, levels, noise=0.1), development)["ranking"]["outcome"] == "support"
    assert u.judge(book(cells, levels[::-1], noise=0.1), development)["ranking"]["outcome"] == "contradict"
    assert u.judge(book(cells, levels, noise=0.1), development)["ranking"]["conditions"] == 9
    # Between 0 and 0.3 the order says nothing either way: take the first shuffle that lands there.
    shuffles = (np.random.default_rng(seed).permutation(levels) for seed in range(1000))
    middling = next(order for order in shuffles if 0.05 < np.corrcoef(levels, order)[0, 1] < 0.25)
    assert u.judge(book(cells, middling, noise=0.1), development)["ranking"]["outcome"] == "undecided"


def test_luck_inside_a_condition_is_not_signal():
    cells = [cell("E3", "L0", 4, seed) for seed in (1, 2, 3)] + [cell("E3", "L1", 4, seed) for seed in (1, 2, 3)]
    made = book(cells, [1.0, 2.0, 6.0, 4.0, 4.0, 4.0], noise=0.0)
    pnl, rank_ic = u.true_means(made)
    assert pnl.tolist() == pytest.approx([3.0] * 3 + [4.0] * 3) and rank_ic.tolist() == pytest.approx([0.06] * 3 + [0.08] * 3)


def test_odds_say_what_the_rules_do_on_windows_with_and_without_signal():
    cells = [cell("E3", f"D{i}", 4, seed) for i in range(12) for seed in (1, 2)]
    development = book(cells, [2.0 + 0.2 * (i // 2) for i in range(len(cells))], days=300, noise=4.0)
    table = u.odds(development, samples=400)
    nothing, full = table["nothing"]["signal"], u.odds(development, samples=200, worlds={"all": (1.0, 1.0)})["all"]["signal"]
    assert 5 < nothing[0] < 30 and nothing[1] > 30                   # a false support now and then, often a contradiction
    assert full[0] > 95 and 5 < table["nothing"]["ranking"][0] < 30
    same = u.odds(development, samples=100, worlds={"x": (0.5, 0.5)})
    assert same == u.odds(development, samples=100, worlds={"x": (0.5, 0.5)})         # one seed, one answer
    louder = u.odds(development, samples=400, volatility=3.0, worlds={"keep 25%": (0.25, 0.25)})["keep 25%"]["signal"]
    assert louder[0] < table["keep 25%"]["signal"][0]
    # A baseline that keeps everything is harder to beat than one that shrinks with the agents.
    strong = book(cells, [2.0 + 0.2 * (i // 2) for i in range(len(cells))], days=300, noise=4.0, references={"ten_factors": (1.0, 2.0)})
    beaten = u.odds(strong, samples=300, worlds={"same": (0.5, 0.5), "kept": (0.5, 1.0)})
    assert beaten["kept"]["beats_ten_factors"][0] + 10 < beaten["same"]["beats_ten_factors"][0]
    # A window has the days asked for, from blocks of consecutive development sessions.
    drawn = u.windows(np.random.default_rng(0), 300, 64)
    assert len(drawn) == 64 and drawn.max() < 300 and sum(b - a == 1 for a, b in zip(drawn, drawn[1:])) >= 48


def test_belief_odds_include_each_cells_own_error_and_the_shared_shift():
    """Days without noise: only the cells' errors and the sweep's shift can make the rule err."""
    cells = [cell("E3", design, 4, seed) for design in ("L0", "L1") for seed in (1, 2, 3, 4, 5, 6)]
    quiet = book(cells, [3.0] * len(cells), days=300, noise=0.0)
    quiet.pnl = np.zeros_like(quiet.pnl)
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "E3", "design": "L1"}, "control": {"family": "E3", "design": "L0"},
                "pair_on": ["seed"], "batch": 0, "seen": True}
    # At a true +0.6, without errors, the upper bound would sit at 1.12 and the label could never be "no worthwhile benefit".
    near = u.belief_odds(quiet, [contrast], samples=400, benefits=(0.6,))["x"][0.6]
    assert 1 <= near["no_worthwhile_benefit"] <= 35
    # The two sweeps' shared shift makes the rule call nothing something now and then (about 1% of windows since verdicts
    # version 4, hence the samples); without it the bound is far wider than the errors.
    apart = u.belief_odds(quiet, [contrast], samples=2000)["x"][0.0]
    joined = u.belief_odds(quiet, [{**contrast, "batch": 1}], samples=2000)["x"][0.0]
    assert apart.get("helps", 0) + apart.get("hurts", 0) == 0 < joined.get("helps", 0) + joined.get("hurts", 0) < 15
    assert u.belief_odds(quiet, [contrast], samples=50) == u.belief_odds(quiet, [contrast], samples=50)


def test_belief_odds_use_the_rule_that_is_applied():
    cells = [cell("E3", design, n, seed) for design in ("L0", "L1") for n in (1, 2, 4) for seed in (1, 2, 3)]
    development = book(cells, [3.0] * len(cells), days=300, noise=3.0)
    contrasts = [{"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "E3", "n": 4}, "control": {"family": "E3", "n": 1},
                  "pair_on": ["model", "seed", "design"], "batch": 0.5, "seen": True},
                 {"id": "missing", "belief_zh": "", "belief_en": "", "mechanism": {"family": "S6a"}, "control": {"family": "S6a"},
                  "pair_on": ["seed"], "batch": 0, "seen": True}]
    odds = u.belief_odds(development, contrasts, samples=300)
    assert list(odds) == ["x"] and odds["x"]["pairs"] == 6
    assert odds["x"][0.0].get("helps", 0) < 15 and odds["x"][1.5].get("helps", 0) > odds["x"][0.0].get("helps", 0)
    tighter = u.belief_odds(development, contrasts, samples=300, delta=5.0)["x"]
    assert tighter[0.0]["no_worthwhile_benefit"] > odds["x"][0.0].get("no_worthwhile_benefit", 0)


def test_belief_odds_count_the_leans_and_what_both_layers_say():
    cells = [cell("E3", design, n, seed) for design in ("L0", "L1") for n in (1, 2, 4) for seed in (1, 2, 3)]
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "E3", "design": "L1"}, "control": {"family": "E3", "design": "L0"},
                "pair_on": ["seed", "n"], "batch": 1, "seen": True}
    noisy = u.belief_odds(book(cells, [3.0] * len(cells), days=300, noise=3.0), [contrast], samples=400)["x"]
    for benefit in u.BENEFITS:
        odds = noisy[benefit]
        assert 98 <= sum(odds.get(label, 0) for label in v.LABELS) <= 102 and 95 <= sum(odds["together"].values()) <= 105
        assert odds.get("leans_up", 0) + odds.get("leans_down", 0) <= odds.get("unclear", 0) + 1
        assert odds["together"].get("leans_useful: both", 0) <= odds.get("leans_up", 0) + 1
    assert noisy[0.0]["leans_up"] + 10 < noisy[0.5]["leans_up"] and noisy[1.0].get("leans_down", 0) <= 1
    # Days without noise and the development threshold: both layers see the same numbers, so they always say the same.
    quiet = book(cells, [0.0] * len(cells), days=300, noise=0.0)
    same = u.belief_odds(quiet, [contrast], samples=400, delta=v.DELTA, benefits=(0.0, 0.6))["x"]
    for odds in (same[0.0], same[0.6]):
        said = {"leans_useful: both": ("leans_up",), "leans_against: both": ("leans_down",), "useful: both": ("helps",),
                "not_worth_it: both": ("no_worthwhile_benefit", "hurts")}
        assert set(odds["together"]) <= {*said, "unclear"} and odds["together"]["leans_useful: both"] >= 10
        assert all(abs(odds["together"].get(name, 0) - sum(odds.get(part, 0) for part in parts)) <= 1 for name, parts in said.items())
    # The development layer keeps its own threshold of 0.5: what is bounded there is bounded at 1.0 too, never the reverse.
    apart = u.belief_odds(quiet, [contrast], samples=400, benefits=(0.0,))["x"][0.0]["together"]
    assert apart["not_worth_it: held_out_only"] > 10 and "not_worth_it: development_only" not in apart
    # The window's days are noise of the window alone: however loud, a benefit of 2.0 is clear on development days.
    loud = u.belief_odds(book(cells, [3.0] * len(cells), days=300, noise=60.0), [{**contrast, "batch": 0}], samples=200, benefits=(2.0,))["x"][2.0]
    assert loud["unclear"] > 60 and sum(loud["together"].get(name, 0) for name in ("useful: both", "useful: development_only", "conflict")) >= 99


def test_the_belief_odds_table_shows_labels_then_leans_then_both_layers():
    odds = {"no_worthwhile_benefit": 21, "helps": 2, "unclear": 77, "leans_up": 11, "leans_down": 5,
            "together": {"leans_useful: both": 3, "leans_against: both": 1, "unclear": 96}}
    lines = u.belief_odds_markdown({"64 days": {"x": {"pairs": 9, **{benefit: odds for benefit in u.BENEFITS}}}}).splitlines()
    assert [line for line in lines if line.startswith("**")] == [
        f"**64 days** (percent of windows; {view})" for view in (
            "no worthwhile benefit / helps", "leans down / leans up", "on both layers: leans against / leans useful")]
    assert [line for line in lines if line.startswith("| `x`")] == [
        "| `x` | 9 | " + " | ".join([pair] * len(u.BENEFITS)) + " |" for pair in ("21 / 2", "5 / 11", "1 / 3")]


def test_conclusions_read_both_layers():
    expect = {("hurts", "no_worthwhile_benefit"): "not_worth_it: both", ("no_worthwhile_benefit", "no_worthwhile_benefit"): "not_worth_it: both",
              ("hurts", "unclear"): "not_worth_it: development_only", ("unclear", "hurts"): "not_worth_it: held_out_only",
              ("helps", "helps"): "useful: both", ("helps", "unclear"): "useful: development_only", ("unclear", "helps"): "useful: held_out_only",
              ("helps", "hurts"): "conflict", ("no_worthwhile_benefit", "helps"): "conflict", ("unclear", "unclear"): "unclear"}
    assert {pair: u.conclusion(*pair) for pair in expect} == expect
    assert all(isinstance(u.conclusion(a, b), str) for a in v.LABELS for b in v.LABELS)
    # Leans count only where neither layer has a label, and only when they do not point apart.
    leaning = {("up", "up"): "leans_useful: both", ("up", None): "leans_useful: development_only", (None, "up"): "leans_useful: held_out_only",
               ("down", "down"): "leans_against: both", ("down", None): "leans_against: development_only",
               (None, "down"): "leans_against: held_out_only", ("up", "down"): "unclear", ("down", "up"): "unclear", (None, None): "unclear"}
    assert {leans: u.conclusion("unclear", "unclear", leans) for leans in leaning} == leaning
    assert u.conclusion("helps", "unclear", (None, "down")) == "useful: development_only"
    assert u.conclusion("unclear", "hurts", ("up", None)) == "not_worth_it: held_out_only"


def test_numbers_that_decide_nothing():
    cells = TEAM
    development, window = book(cells, [4.0] * 9, noise=1.0), book(cells, [2.5] * 9, noise=1.0)
    level = u.describe(window, development)
    assert level["kept"] == pytest.approx(0.625, abs=0.06) and level["kept_label"] == "very good" and level["pays_one_bp_a_side"]
    assert not u.describe(book(cells, [1.2] * 9, noise=1.0), development)["pays_one_bp_a_side"]
    assert len(level["by_condition"]) == 3
    assert u.describe(book(cells, [-1.0] * 9, noise=1.0), development)["kept_label"] == "nothing kept"


def test_survival_counts_a_factor_in_its_development_direction():
    accepted = {"a": [0.02, 0.01], "b": [0.03, -0.01], "c": [-0.02, -0.02], "d": [None, 0.01], "e": [0.01, None]}
    scores = {"factors": {key: {"development": {"rank_ic": before}, "test": {"rank_ic": after}} for key, (before, after) in accepted.items()}}
    manifests = {"m": {"runs": {"r": {"accepted": list(accepted)}}}}
    out = u.survival(scores, manifests, [{**cell("S5", "L3", 4, 1), "manifest": "m", "run": "r"}])
    assert out[0]["factors_per_cell"] == 3 and out[0]["kept_direction"] == pytest.approx(2 / 3)
    assert out[0]["mean_directed_rank_ic"] == pytest.approx((0.01 - 0.01 + 0.02) / 3)


# --- everything read from the scores, on a synthetic slate ----------------------------------------------------------

def synthetic(sealed, *, seed=3, dev_days=40):
    """(slate, manifests, scores) with E3's three designs and E1's two sizes. Every cell's development level is 3.0 and its
    sealed level is `sealed(cell)`; daily noise is small, so the labels follow from the levels. E1 cells have no
    nomination set of their own, and two E3 cells miss one too."""
    rng, cells, runs, scored = np.random.default_rng(seed), [], {}, []
    specs = [("E3", design, n) for design in ("L0", "L1", "L2") for n in (1, 2, 4)] + [("E1", "L0", n) for n in (1, 4)]
    dates = [f"d{i:03d}" for i in range(dev_days)]
    daily = lambda level, days, spread=0.3: [{"date": day, "pnl_bps": float(level + spread * rng.normal()), "rank_ic": float(0.02 + 0.005 * rng.normal())} for day in days]
    packed = lambda rows: {"daily": rows, "pnl_bps": float(np.mean([row["pnl_bps"] for row in rows])), "rank_ic": 0.02, "ic": 0.02}
    for family, design, n in specs:
        for number in (1, 2, 3):
            item = cell(family, design, n, number)
            name = f"r{len(cells)}"
            development = daily(3.0, dates)
            runs[name] = {"accepted": ["f1"], "cv": {"daily": development, "pnl_bps": 3.0}}
            cells.append({**item, "experiment": "x", "trial": name, "manifest": "m", "run": name, "cv": 3.0, "other_cv": 3.0, "extra_sets": {}})
            ran = daily(sealed(item), DAYS)
            entry = {**item, "scores": {"final_set": packed(ran), "pool": packed(ran)}}
            if family != "E1" and not (design == "L0" and n == 1 and number < 3):
                entry["scores"]["nomination_greedy"] = packed(daily(sealed(item), DAYS))
            scored.append(entry)
    level = lambda value: packed(daily(value, DAYS))
    scores = {"rehearsal": False, "split": {"test": DAYS}, "cells": scored, "factors": {"f1": {"development": {"rank_ic": 0.01}, "test": {"rank_ic": 0.005}}},
              "baselines": {"ten_factors": level(0.5), "zero": {**level(0.0), "ic": None, "rank_ic": None}},
              "references": {name: level(value) for name, value in (("oracle", 40.0), ("union-all", 2.0), ("union-32", 2.0), ("brute-all", 1.0), ("brute-32", 0.6))}}
    slate = {"cells": cells, "development_cv": {name: daily(1.0, dates, 1.0) for name in ("ten_factors", "union-32", "brute-32")}}
    return slate, {"m": {"runs": runs}}, scores


def test_the_registered_conclusions_come_from_both_layers_and_the_same_records():
    flat = u.evaluate(*synthetic(lambda item: 2.0))
    assert flat["rules"]["signal"]["outcome"] == "support" and not flat["rehearsal"]
    beliefs = {item["id"]: item for item in flat["beliefs"]}
    assert beliefs["shared-library"]["label"] == "no_worthwhile_benefit" and beliefs["shared-library"]["pairs"] == 9
    assert beliefs["shared-library"]["days"] == 64                              # the day-to-day error is in the bound
    conclusions = {item["id"]: item for item in flat["conclusions"]}
    assert "control-positive" not in conclusions and conclusions["shared-library"]["seen"] is True
    assert conclusions["shared-library"]["development"] == "no_worthwhile_benefit"              # every cell's development level is 3.0
    assert conclusions["shared-library"]["together"] == "not_worth_it: both"
    assert conclusions["trial-ledger"]["window"] == "unclear" and conclusions["trial-ledger"]["together"] == "unclear"

    # The same sets chosen by the other rule lose money: the rules are judged on those sets too, beside the main ones.
    slate, manifests, scores = synthetic(lambda item: 2.0)
    for item in scores["cells"]:
        if "nomination_greedy" in item["scores"]:
            for day in item["scores"]["nomination_greedy"]["daily"]:
                day["pnl_bps"] -= 9.0
    both = u.evaluate(slate, manifests, scores)
    assert both["rules"]["signal"]["outcome"] == "support" and both["rules_under_nomination_greedy"]["signal"]["outcome"] == "contradict"

    # A design bounded on the development days and clearly better on the sealed days is a conflict, not a finding.
    better = u.evaluate(*synthetic(lambda item: 4.0 if item["design"] == "L1" else 2.0))
    assert {item["id"]: item["together"] for item in better["conclusions"]}["shared-library"] == "conflict"


def leaning_slate(sealed_gaps, level=2.0):
    """L1 minus L0 by seed is +2.5, +1.0 and -1.4 on development days (mean 0.7, error 0.57, six of nine pairs up) and
    `sealed_gaps` on the window: more than one error from zero and too wide for any label."""
    gap = lambda item, gaps: gaps[item["seed"] - 1] if (item["family"], item["design"]) == ("E3", "L1") else 0.0
    slate, manifests, scores = synthetic(lambda item: level + gap(item, sealed_gaps))
    for item in slate["cells"]:
        item["cv"] = item["other_cv"] = 3.0 + gap(item, (2.5, 1.0, -1.4))
    return slate, manifests, scores


def test_leans_on_both_layers_reach_the_conclusions_and_the_page():
    look = lambda result: next(item for item in result["conclusions"] if item["id"] == "shared-library")
    same = u.evaluate(*leaning_slate((2.5, 1.0, -1.4)))
    assert {key: look(same)[key] for key in ("development", "development_lean", "window", "window_lean", "together")} == {
        "development": "unclear", "development_lean": "up", "window": "unclear", "window_lean": "up", "together": "leans_useful: both"}
    row = next(line for line in u.verdicts_markdown(same).splitlines() if line.endswith("| leans_useful: both |"))
    assert "| leans up (seen) | leans up |" in row
    # The other way on the window, with pairs so far apart that nothing is bounded: the two layers say nothing together.
    apart = look(u.evaluate(*leaning_slate((-13.0, -7.0, 9.5), level=20.0)))
    assert (apart["development_lean"], apart["window_lean"], apart["together"]) == ("up", "down", "unclear")
    # The same size of gain turned round is not a lean down: it bounds the benefit, and that is the label.
    bounded = look(u.evaluate(*leaning_slate((-2.5, -1.0, 1.4))))
    assert (bounded["window"], bounded["window_lean"], bounded["together"]) == ("no_worthwhile_benefit", None, "not_worth_it: held_out_only")
    # A window in which nobody earns anything has no leans, so only the development days speak.
    nothing = u.evaluate(*leaning_slate((2.5, 1.0, -1.4), level=-3.0))
    assert nothing["rules"]["signal"]["outcome"] != "support"
    assert (look(nothing)["window_lean"], look(nothing)["together"]) == (None, "leans_useful: development_only")


def test_no_belief_is_called_useless_on_a_window_without_signal():
    nothing = u.evaluate(*synthetic(lambda item: -0.2, seed=4))
    assert nothing["rules"]["signal"]["outcome"] != "support"
    labels = {item["id"]: item["label"] for item in nothing["beliefs"] if item.get("pairs", 0) >= 9}
    assert labels and "no_worthwhile_benefit" not in labels.values()


def test_records_use_the_second_selection_rule_where_there_is_one():
    _, _, scores = synthetic(lambda item: 2.0)
    records, daily = u.belief_records(scores)
    by_id = {record["id"]: record for record in records}
    assert set(daily[records[0]["id"]]) == set(DAYS)
    assert by_id["E1-L0-m-4-1"]["other"] == by_id["E1-L0-m-4-1"]["window"]                     # the as-run set already is that rule
    assert by_id["E3-L0-m-1-1"]["other"] is None and by_id["E3-L0-m-1-3"]["other"] is not None
    assert by_id["E3-L1-m-4-1"]["other"] != by_id["E3-L1-m-4-1"]["window"]
    # A set the design does not have falls back to the one it ran with, and the scores must cover the slate's cells in order.
    book_ = u.scored_book(scores, "nomination_greedy")
    ran = u.scored_book(scores)
    row = [record["id"] for record in records].index("E1-L0-m-4-1")
    assert (book_.pnl[row] == ran.pnl[row]).all() and not (book_.pnl == ran.pnl).all()
    slate, manifests, shuffled = synthetic(lambda item: 2.0)
    shuffled["cells"].reverse()
    with pytest.raises(ValueError, match="in order"):
        u.evaluate(slate, manifests, shuffled)


def test_the_development_book_needs_the_same_days_for_every_cell():
    slate, manifests, _ = synthetic(lambda item: 2.0)
    next(iter(manifests["m"]["runs"].values()))["cv"]["daily"].pop()
    with pytest.raises(ValueError, match="other days"):
        u.development_book(slate, manifests)


def test_the_ceiling_table_and_the_round_curve():
    _, manifests, scores = synthetic(lambda item: 2.0)
    slate = synthetic(lambda item: 2.0)[0]
    development, window = u.development_book(slate, manifests), u.scored_book(scores)
    table = u.ceiling(scores, window, development)
    assert [row["set"] for row in table][0] == "oracle" and table[0]["share_of_oracle"] == 1.0
    assert table[1]["set"].startswith("best condition on development") and len(table) == 8
    assert table[-1]["set"] == "zero" and table[-1]["ic"] is None
    # The condition named is the one that led on development days, whatever the window says.
    rows = [list(key) for key in development.conditions]
    development.pnl = development.pnl + 5.0 * np.array([[item["design"] == "L2" and item["n"] == 1] for item in development.cells])
    window.pnl = window.pnl + 5.0 * np.array([[item["design"] == "L1" and item["n"] == 4] for item in window.cells])
    assert ["E3", "m", "L2", 1] in rows and u.ceiling(scores, window, development)[1]["set"].endswith("E3 m L2 1")
    for item in scores["cells"]:
        if item["design"] != "L0":
            item["scores"]["after_round_1"] = {"pnl_bps": 1.0}
            item["scores"]["after_round_2"] = {"pnl_bps": 3.0}
    curve = u.after_each_round(scores)
    assert all(row["after_round_1"] == 1.0 and row["after_round_2"] == 3.0 for row in curve) and len(curve) == 6
    assert u.verdicts_markdown(u.evaluate(slate, manifests, scores)).startswith("| rule |")


# --- from the slate and the scores of a real (fixture) pass ---------------------------------------------------------

def test_the_scoring_pass_feeds_the_rules_end_to_end(archive, small_grid, tmp_path, capsys):      # noqa: F811
    root, _, data, _, _, _ = archive
    path, sha = written(root, built(archive), "unseal.json")
    output = tmp_path / "scores.json"
    assert score_slate.main(arguments(archive, path, sha, output, "--rehearse-from", data.days[-12])) == 0
    out = tmp_path / "verdicts.json"
    u.main(["--slate", str(path), "--sha256", sha, "--scores", str(output), "--output", str(out), "--root", str(root)])
    result = json.loads(out.read_text())
    assert result["rehearsal"] and result["days"] == 12 and result["rules"]["ledger_l2"]["outcome"] == "undecided"
    assert result["rules"]["beats_brute_32"]["outcome"] in ("support", "contradict", "undecided")
    assert result["ceiling"][0]["set"] == "oracle" and result["ceiling"][0]["share_of_oracle"] == 1
    assert len(result["conclusions"]) == 14 and out.with_suffix(".md").read_text().startswith("| rule |")
    assert {row["cells"] for row in result["after_each_round"]} == {1} and len(result["survival"]) == 2
    capsys.readouterr()

    # The development half of the same records reads the slate alone, and the scores must be this slate's.
    labels = {item["id"]: item["label"] for item in u.development_beliefs(json.loads(path.read_text()))}
    assert set(labels.values()) == {"unclear"}                       # the fixture holds one cell a design
    broken = {**json.loads(output.read_text()), "slate_sha256": "0" * 64}
    output.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="another slate"):
        u.main(["--slate", str(path), "--sha256", sha, "--scores", str(output), "--output", str(out), "--root", str(root)])

    # The odds read development data only.
    u.main(["--slate", str(path), "--sha256", sha, "--odds", "--samples", "30", "--output", str(tmp_path / "odds.json"), "--root", str(root)])
    assert set(json.loads((tmp_path / "odds.json").read_text())["tables"]) == {"64 days", "64 days, 1.4 times as volatile", "190 days, read once"}
