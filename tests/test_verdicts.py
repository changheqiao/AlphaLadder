"""The verdict rule on the common beliefs about agent teams: the same code for development, rehearsal and
sealed scores, with a bound instead of a p-value, so "bounded, and no benefit worth having" is kept apart
from "too wide to say"."""
import json
from pathlib import Path

import numpy as np
import pytest

from analysis import verdicts as v

FAMILY_OF = {
    "e1-gpt62-sol-20261125": "E1", "e1-plus-gpt62-sol-20261125": "E1", "e1-sonnet55-20261125-r2": "E1", "e1r-opus55-20261127": "E1r",
    "n04-isolated-s1605851573": "E3", "e3-partitioned-l0-l2-20261126-footprint": "E3", "e3a-l2-gpt62-sol-step6-20261202": "anchor",
    "e3b-l0-7m2-20261203": "E3b", "e2-open-gpt62-sol-20261203": "E2", "e2r-directions-gpt62-sol-20261203": "E2r", "e4-l3-gpt62-sol-20261128-c3": "S5", "e4-l4-gpt62-sol-20261128": "S5",
    "e4-l5-gpt62-sol-20261128": "S5", "e4-l5v2-gpt62-sol-20261130": "S5c", "e4-l3r-gpt62-sol-20261130": "S5c", "e4-l2-gpt62-sol-20261202": "S6a",
    "e4-l0-gpt62-sol-20261202": "S6a", "e7-l3-opus55-20261203": "S7", "e7-l3-mixed-20261203": "S7",
    "e3c-l2-gpt62-sol-20261208a": "anchor2a", "e3c-l2-gpt62-sol-20261208b": "anchor2b",
    # Not formal cells: pilots, smokes, the stopped L5 variant and the first-generation E3 runs.
    "gpt62-sol-b1800000-n16": None, "smoke-l5v2-gpt62-sol-20261130": None, "e4-l5-lead-budget-gpt62-sol-20261130": None,
    "e3-gpt62-sol-team28800000-20261126": None,
}


def cell(number, family, score, *, seed=1, model="m", n=4, design="L0", other=None):
    return {"id": f"{family}-{design}-{model}-{n}-{seed}-{number}", "family": family, "design": design, "model": model, "n": n,
            "seed": seed, "cv": score, "other": score if other is None else other}


def test_experiment_names_map_to_families():
    for name, expected in FAMILY_OF.items():
        assert v.family(name) == expected, name


def test_every_contrast_names_known_families_and_keys():
    contrasts = json.loads(v.BELIEFS.read_text())["contrasts"]
    assert len({c["id"] for c in contrasts}) == len(contrasts) and len(contrasts) >= 12
    known = {name for name in FAMILY_OF.values() if name}
    for contrast in contrasts:
        assert contrast["batch"] in (0, 0.5, 1), contrast["id"]
        assert set(contrast["pair_on"]) <= {"model", "seed", "design", "n", "family"}, contrast["id"]
        for condition in (contrast["mechanism"], contrast["control"]):
            assert set(condition) <= {"family", "design", "n", "model"}, contrast["id"]
            families = condition["family"] if isinstance(condition["family"], list) else [condition["family"]]
            assert set(families) <= known, contrast["id"]
        # Contrasts whose cells had not run when the rule was written are the only unseen ones.
        arms = json.dumps([contrast["mechanism"], contrast["control"]])
        assert contrast["seen"] == (not any(f'"{name}"' in arms for name in ("S6a", "E2", "E3b", "S7", "anchor2a"))), contrast["id"]


def test_labels_on_fixed_numbers():
    # 9 pairs, no shared shift: error 0.87 / 3 = 0.29, t90(8) = 1.397.
    nothing = v.verdict([0.0] * 9, batch=0)
    assert nothing["label"] == "no_worthwhile_benefit" and nothing["at_most"] == pytest.approx(0.4051, abs=1e-3)
    assert v.verdict([1.0] * 9, batch=0)["label"] == "helps"
    assert v.verdict([-1.0] * 9, batch=0)["label"] == "hurts"
    # 3 pairs from two sweeps: the shared shift widens the bound past 0.5, so nothing can be said.
    three = v.verdict([0.0] * 3, batch=1)
    assert three["label"] == "unclear" and three["at_most"] > 0.8
    # The bound, not the point estimate, decides: a small positive mean with a tight bound is still no worthwhile benefit.
    assert v.verdict([0.05] * 9, batch=0)["label"] == "no_worthwhile_benefit"
    # A benefit that is real but smaller than two runs of one design differ is still no worthwhile benefit ...
    small = v.verdict([0.2] * 400, batch=0)
    assert small["at_least"] > 0 and small["at_most"] < v.DELTA and small["label"] == "no_worthwhile_benefit"
    # ... and a real benefit that may reach the threshold is one: at least 0.09, at most 0.91.
    assert v.verdict([0.5] * 9, batch=0)["label"] == "helps"
    assert v.verdict([0.45] * 9, batch=0)["label"] == "helps"          # at least 0.04, at most 0.86
    assert v.verdict([0.0] * 9, batch=1)["label"] == "unclear"          # the same nine pairs across two sweeps: at most 0.92
    assert v.verdict([1.0], batch=0)["label"] == "unclear"


def test_a_shift_shared_by_a_sweep_does_not_shrink_with_more_pairs():
    few, many = (v.verdict([0.0] * count, batch=1)["error"] for count in (9, 900))
    assert many >= v.SD_SHARED and few > many
    assert v.verdict([0.0] * 900, batch=0)["error"] == pytest.approx(v.SD_PAIR / 30)
    assert v.verdict([0.0] * 9, batch=0.5)["error"] < v.verdict([0.0] * 9, batch=1)["error"]


def test_a_bound_is_never_tighter_than_the_pairs_scatter():
    wide = [2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 0.0]                  # nine pairs with an SD of 2.0, mean 0
    assert v.verdict(wide, batch=0)["error"] == pytest.approx(2.0 / 3) and v.verdict(wide, batch=0)["label"] == "unclear"
    assert v.verdict([0.0] * 9, batch=0)["error"] == pytest.approx(v.SD_PAIR / 3)       # agreeing pairs: the rerun's SD is the floor
    # The shared shift comes on top of either.
    assert v.verdict(wide, batch=1)["error"] == pytest.approx(np.hypot(2.0 / 3, v.SD_SHARED))
    # On held-out days the scatter already holds each pair's day noise: the larger counts, not the sum.
    assert v.verdict(wide, batch=0, error_days=0.6)["error"] == pytest.approx(2.0 / 3)
    assert v.verdict(wide, batch=0, error_days=1.0)["error"] == pytest.approx(np.hypot(v.SD_PAIR / 3, 1.0))


def test_the_quantile_knows_how_little_the_shift_rests_on():
    quantile = lambda count, batch: v.verdict([0.0] * count, batch=batch)["quantile"]
    assert (quantile(9, 0), quantile(3, 0), quantile(2, 0)) == (1.397, 1.886, 3.078)
    assert (quantile(9, 0.5), quantile(9, 1), quantile(2, 1)) == (1.886, 1.886, 3.078)      # one rerun of three seeds: two degrees


def test_the_two_selection_rules_must_agree():
    labels = {"helps": {"label": "helps"}, "hurts": {"label": "hurts"}, "none": {"label": "no_worthwhile_benefit"}, "unclear": {"label": "unclear"}}
    table = {("helps", "helps"): "helps", ("helps", "none"): "unclear", ("helps", "hurts"): "unclear", ("none", "hurts"): "no_worthwhile_benefit",
             ("hurts", "none"): "no_worthwhile_benefit", ("none", "unclear"): "unclear", ("hurts", "unclear"): "unclear"}
    for (a, b), expected in table.items():
        assert v.combine(labels[a], labels[b]) == expected, (a, b)
    assert v.combine(labels["helps"], None) == "helps"


def test_a_lean_needs_one_error_two_thirds_of_the_pairs_and_the_other_rules_side():
    look = lambda main, other=None, **options: v.weigh(main, other, **{"batch": 1, **options})[2:]
    # Three pairs across two sweeps: one error is sqrt(0.87^2 / 3 + 0.39^2) = 0.636.
    assert look([0.64] * 3) == ("unclear", "up") and look([0.63] * 3) == ("unclear", None)
    # The sweep's shift is in that error, so the drift between two sweeps cannot make a lean alone: nine pairs, 0.49 and not 0.29.
    assert look([0.49] * 9) == ("unclear", "up") and look([0.48] * 9) == ("unclear", None)
    # So is the day-to-day error on held-out days: 0.85 here.
    assert look([0.9] * 9, batch=0, error_days=0.8, delta=1.0) == ("unclear", "up")
    assert look([0.75] * 9, batch=0, error_days=0.8, delta=1.0) == ("unclear", None)
    # More than one error, but five of nine pairs up; six of nine are enough.
    assert look([1.5] * 5 + [-0.8] * 4, batch=0) == ("unclear", None)
    assert look([1.5] * 6 + [-1.4] * 3, batch=0) == ("unclear", "up")
    # The other selection rule must be on the same side; it need not reach an error of its own.
    assert look([0.64] * 3, [0.01] * 3) == ("unclear", "up") and look([0.64] * 3, [-0.01] * 3) == ("unclear", None)
    # Down: the as-run sets alone would be bounded (at most 0.45), the other rule's are not.
    assert look([-0.75] * 3, [-0.2] * 3) == ("unclear", "down") and look([-0.75] * 3, [0.2] * 3) == ("unclear", None)
    # A label leaves nothing to lean, and one pair is no direction.
    assert look([1.0] * 9, batch=0) == ("helps", None) and look([-0.75] * 3) == ("no_worthwhile_benefit", None)
    assert look([5.0]) == ("unclear", None)


def test_a_window_without_signal_has_no_leans():
    records, daily, contrast = held_out(0.5)
    contrast["batch"] = 1                                       # error 0.49: +0.5 is more than one, and the bound reaches from below 0 to above 1.0
    leaning = v.judge(records, contrast, daily=daily)
    assert (leaning["label"], leaning["lean"]) == ("unclear", "up") and "reason" not in leaning
    gated = v.judge(records, contrast, daily=daily, signal=False)
    assert (gated["label"], gated["lean"]) == ("unclear", None) and "no signal survived" in gated["reason"]
    # A lean is shown as its own tier, not as a kind of `unclear`; the record keeps both fields.
    assert v.markdown([leaning]).splitlines()[-1].endswith("| leans up |") and "unclear" not in v.markdown([leaning])
    assert "| unclear |" in v.markdown([gated])


def test_the_settings_say_which_rule_was_used(tmp_path):
    assert v.settings() == {"version": 4, "lean_errors": 1.0, "lean_share": 2 / 3, "sd_pair": 0.87, "sd_shared": 0.39, "sd_cell": 0.34,
                            "delta": 0.5, "delta_held_out": 1.0, "level": 0.9, "block": 5}
    (tmp_path / "records.json").write_text("[]")
    v.main(["--records", str(tmp_path / "records.json"), "--output", str(tmp_path / "out.json")])
    assert json.loads((tmp_path / "out.json").read_text())["settings"] == v.settings()


def test_cells_are_paired_on_the_named_keys_only():
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "A", "n": 4}, "control": {"family": "A", "n": 1}, "pair_on": ["model", "seed"],
                "batch": 0, "seen": False}
    records = [cell(1, "A", 3.0, seed=1), cell(2, "A", 1.0, seed=1, n=1), cell(3, "A", 9.0, seed=2), cell(4, "A", 5.0, seed=3, n=1)]
    found = v.pairs(records, contrast)
    assert [(a["seed"], b["seed"], a["cv"], b["cv"]) for a, b in found] == [(1, 1, 3.0, 1.0)]      # seeds 2 and 3 have no partner
    result = v.judge(records, contrast)
    assert result["pairs"] == 1 and result["label"] == "unclear" and "cells missing" in result["reason"] and result["lean"] is None
    duplicate = [*records, cell(5, "A", 2.0, seed=1, n=1)]
    with pytest.raises(ValueError, match="several controls"):
        v.pairs(duplicate, contrast)


def test_two_cells_with_the_mechanism_never_share_one_control():
    """The `random_direction` cells of E2's own sweep beside the archived E1 cells would count the same control twice."""
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": ["E1", "E2r"], "n": 4},
                "control": {"family": "E2", "n": 4}, "pair_on": ["model", "seed"], "batch": 0, "seen": False}
    cells = [cell(1, "E1", 3.0), cell(2, "E2r", 3.5), cell(3, "E2", 2.0)]
    with pytest.raises(ValueError, match="several cells with the mechanism"):
        v.pairs(cells, contrast)
    assert len(v.pairs(cells[1:], contrast)) == 1 and v.pairs(cells[:1], contrast) == []


def test_the_benefit_is_mechanism_minus_control_and_the_other_rule_is_scored_too():
    contrast = {"id": "x", "belief_zh": "甲", "belief_en": "b", "mechanism": {"family": "M"}, "control": {"family": "C"}, "pair_on": ["seed"], "batch": 0, "seen": False}
    records = [c for s in range(9) for c in (cell(s, "M", 3.0, seed=s, other=2.0), cell(s, "C", 1.0, seed=s, other=2.0))]
    result = v.judge(records, contrast)
    assert result["benefit"] == pytest.approx(2.0) and result["control_level"] == pytest.approx(1.0)
    assert result["under_other_selection"]["benefit"] == 0.0 and result["label"] == "unclear"      # helps against no benefit
    assert v.judge([dict(r, other=None) for r in records], contrast)["label"] == "helps"          # no other rule recorded


def test_daily_noise_widens_the_bound_and_blocks_keep_runs_of_days_together():
    rng = np.random.default_rng(1)
    independent = [v.day_error(rng.normal(0, 10, 190)) for _ in range(200)]
    assert np.mean(independent) == pytest.approx(10 / np.sqrt(190), rel=0.15)
    runs = [v.day_error(np.repeat(rng.normal(0, 10, 38), 5)) for _ in range(200)]      # five equal days in a row
    assert np.mean(runs) == pytest.approx(10 / np.sqrt(38), rel=0.15) and np.mean(runs) > 2 * np.mean(independent)
    # Days that cancel within a block: the independent-day error is the floor.
    assert v.day_error(np.tile([10.0, -10.0], 95)) == pytest.approx(10 / np.sqrt(190), rel=0.02)
    with pytest.raises(ValueError, match="Too few sessions"):
        v.day_error(np.zeros(9))
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "M"}, "control": {"family": "C"}, "pair_on": ["seed"], "batch": 0, "seen": False}
    records = [c for s in range(9) for c in (cell(s, "M", 1.0, seed=s), cell(s, "C", 1.0, seed=s))]
    daily = {r["id"]: {f"2026-08-{d + 1:02d}" if d < 28 else f"2026-09-{d - 27:02d}": float(x) for d, x in enumerate(rng.normal(0, 30, 50))} for r in records}
    without = v.judge(records, contrast)
    with_days = v.judge(records, contrast, daily=daily)
    assert with_days["days"] == 50 and with_days["at_most"] > without["at_most"] + 1 and with_days["label"] == "unclear"
    assert without["label"] == "no_worthwhile_benefit"


def held_out(level, days=64, seeds=9, seed=1):
    """Records and daily scores of `seeds` pairs whose mechanism is `level` above its control, with small daily noise."""
    rng = np.random.default_rng(seed)
    contrast = {"id": "x", "belief_zh": "", "belief_en": "", "mechanism": {"family": "M"}, "control": {"family": "C"}, "pair_on": ["seed"], "batch": 0, "seen": False}
    records = [c for s in range(seeds) for c in (cell(s, "M", level + 2.0, seed=s), cell(s, "C", 2.0, seed=s))]
    dates = [f"2026-{8 + d // 26:02d}-{d % 26 + 1:02d}" for d in range(days)]
    daily = {r["id"]: {date: r["cv"] + float(x) for date, x in zip(dates, rng.normal(0, 0.2, days))} for r in records}
    return records, daily, contrast


def test_held_out_days_have_their_own_threshold():
    # Nine pairs, +0.5 a day, almost no daily noise: at least 0.5 - 1.4 * 0.29 = 0.09 and at most 0.91, above 0.5 and below 1.0.
    records, daily, contrast = held_out(0.5)
    assert v.judge(records, contrast)["label"] == "helps"                                      # on development days
    assert v.judge(records, contrast, daily=daily)["label"] == "no_worthwhile_benefit"          # on held-out days
    assert (v.DELTA, v.DELTA_HELD_OUT) == (0.5, 1.0)
    # A benefit that can reach the held-out threshold still reads helps.
    records, daily, contrast = held_out(1.2)
    assert v.judge(records, contrast, daily=daily)["label"] == "helps"


def test_no_benefit_needs_a_window_in_which_something_was_earned():
    records, daily, contrast = held_out(0.0)
    assert v.judge(records, contrast, daily=daily)["label"] == "no_worthwhile_benefit"
    gated = v.judge(records, contrast, daily=daily, signal=False)
    assert gated["label"] == "unclear" and "no signal survived" in gated["reason"] and gated["at_most"] < 1.0
    # Harm and help are evidence of their own.
    for level, label in ((-2.0, "hurts"), (2.0, "helps")):
        records, daily, contrast = held_out(level)
        assert v.judge(records, contrast, daily=daily, signal=False)["label"] == label
    assert v.judge_all(records, [contrast], daily=daily, signal=False)[0]["label"] == "helps"


def test_the_checks_pass_on_the_archived_numbers():
    """The rule reads a known benefit as a benefit and a same-design rerun as nothing special, on the archived
    development scores: E1 (four agents, four budgets) and E3's L2 rerun."""
    # E1 and its replicates: N=4 and N=1 development CV, from the archived registry.
    import csv
    root = Path(v.__file__).resolve().parents[1] / "docs/experiments"
    rows = [r for r in csv.DictReader((root / "registry.csv").open())
            if r["status"] == "ok" and r["division"] == "random_direction" and r["visibility"] == "isolated" and r["n"] in "14"]
    records = [{"id": r["experiment"] + r["trial"], "family": v.family(r["experiment"]), "design": "L0", "model": r["model"], "n": int(r["n"]),
                "seed": int(r["seed"]), "cv": float(r["dev_cv_pnl_bps"]), "other": float(r["dev_cv_pnl_bps"])} for r in rows if v.family(r["experiment"]) in ("E1", "E1r")]
    contrasts = {c["id"]: c for c in json.loads(v.BELIEFS.read_text())["contrasts"]}
    helps = v.judge(records, contrasts["control-positive"])
    assert helps["pairs"] == 18 and helps["label"] == "helps" and helps["check_passes"]
    # E3's L2 at N=4 and its rerun, from the registry.
    old, new = {1605851573: 3.2552, 1345513058: 3.0234, 1571619193: 3.1251}, {1605851573: 3.7789, 1345513058: 3.8741, 1571619193: 3.0345}
    records = [{"id": f"{f}{s}", "family": f, "design": "L2", "model": "gpt-6.2-sol", "n": 4, "seed": s, "cv": x, "other": x}
               for f, values in (("E3", old), ("anchor", new)) for s, x in values.items()]
    rerun = v.judge(records, contrasts["control-rerun"])
    assert rerun["pairs"] == 3 and rerun["label"] in ("unclear", "no_worthwhile_benefit") and rerun["check_passes"]
    assert rerun["benefit"] == pytest.approx(0.43, abs=0.02)
    assert rerun["lean"] is None                                # 0.98 errors: a bar low enough to catch this would call a plain rerun a lean


def test_a_check_that_reads_the_wrong_label_says_so():
    records = [c for s in range(3) for c in (cell(s, "M", 1.0, seed=s), cell(s, "C", 1.0, seed=s))]
    contrast = {"id": "x", "kind": "check", "belief_zh": "", "belief_en": "", "mechanism": {"family": "M"}, "control": {"family": "C"}, "pair_on": ["seed"],
                "batch": 1, "seen": True}
    assert v.judge(records, {**contrast, "expect": ["helps"]})["check_passes"] is False
    assert v.judge(records, {**contrast, "expect": ["unclear"]})["check_passes"] is True


def test_the_mixed_team_is_paired_with_each_one_model_team_by_seed():
    """Step 7: the same design and seeds on GPT alone (step 5's cells), on Opus alone and on a team of both."""
    mixed = "mixed:gpt-6.2-sol+claude-opus-5-5"
    scores = {("S5", "gpt-6.2-sol"): (4.0, 4.2, 4.1), ("S7", "claude-opus-5-5"): (4.5, 4.4, 4.9), ("S7", mixed): (5.6, 5.9, 5.8)}
    records = [cell(i, family, x, seed=seed, model=model, design="L3", other=x)
               for (family, model), row in scores.items() for i, (seed, x) in enumerate(zip((1, 2, 3), row))]
    records.append(cell(9, "S5", 9.0, seed=1, model="gpt-6.2-sol", design="L4", other=9.0))     # another design of step 5
    results = {r["id"]: r for r in v.judge_all(records)}
    gpt, opus = results["mixed-vs-gpt"], results["mixed-vs-opus"]
    assert (gpt["pairs"], opus["pairs"]) == (3, 3) and not gpt["seen_on_development"] and not opus["seen_on_development"]
    assert gpt["per_pair"] == [1.6, 1.7, 1.7] and opus["per_pair"] == [1.1, 1.5, 0.9]
    assert gpt["label"] == opus["label"] == "helps"
    assert opus["error"] < gpt["error"]              # the Opus arm takes turns with the mixed one; GPT's cells are an earlier sweep
    # The Opus-only cells are nobody's control or mechanism in the earlier beliefs.
    assert results["critic"]["pairs"] == 1 and results["trial-ledger"].get("pairs", 0) == 0


def test_development_records_hold_both_selection_rules(monkeypatch):
    def finished(experiment, cv, nominated=None, design=None):
        selection = {"nomination_greedy": {"cv_pnl_bps": nominated}} if nominated is not None else {}
        return {"id": f"{experiment}/t", "experiment": experiment, "model": "m", "n": 4, "seed": 1, "design": design,
                "summary": {"cv": {"pnl_bps": cv}, "selection": selection}}

    found = [finished("e1-gpt62-sol-20261125", 2.0), finished("e2r-directions-gpt62-sol-20261203", 2.5),
             finished("e4-l3-gpt62-sol-20261128", 4.0, nominated=3.5, design="L3"),
             finished("e4-l4-gpt62-sol-20261128", 4.5, design="L4"), finished("smoke-l5v2-gpt62-sol-20261130", 9.0),
             {**finished("e4-l2-gpt62-sol-20261202", 1.0), "summary": {"cv": None}}]
    monkeypatch.setattr("analysis.cells.cells", lambda runs: found)
    records, skipped = v.development_records("runs")
    assert [(r["family"], r["design"], r["cv"], r["other"]) for r in records] == [
        ("E1", "L0", 2.0, 2.0), ("E2r", "L0", 2.5, 2.5),                     # their as-run set already is nominations then greedy
        ("S5", "L3", 4.0, 3.5), ("S5", "L4", 4.5, None)]
    assert len(skipped) == 2


def test_what_an_arm_could_conclude_before_it_is_run(capsys):
    """Taking turns in one sweep takes the sweep's shift out, and more pairs or less scatter make an answer likelier."""
    turns, archived = (v.chances(9, batch=batch, sd=0.5, samples=1500) for batch in (0, 1))
    assert all(98 <= sum(odds[label] for label in v.LABELS) <= 102 for table in (turns, archived) for odds in table.values())
    assert turns[0.0]["no_worthwhile_benefit"] > 2 * archived[0.0]["no_worthwhile_benefit"]
    assert turns[1.0]["helps"] >= 97 and turns[1.0]["no_worthwhile_benefit"] == 0
    scattered = v.chances(9, batch=0, sd=0.84, samples=1500)
    assert 45 <= scattered[0.0]["no_worthwhile_benefit"] <= turns[0.0]["no_worthwhile_benefit"] - 15
    # A label under two selection rules needs both, so it comes less often: 6a's three pairs against another sweep.
    one, two = (v.chances(3, batch=1, rules=rules, samples=1500) for rules in (1, 2))
    assert 5 <= one[0.0]["no_worthwhile_benefit"] <= 15 and one[0.0]["helps"] <= 6 and one[0.0]["hurts"] <= 6
    for benefit, label in ((0.0, "no_worthwhile_benefit"), (1.0, "helps")):
        assert two[benefit][label] < one[benefit][label] - 4, (benefit, label)
    # Leans are the part of `unclear` that points one way: rarely the wrong one, and no more often than `unclear` itself.
    for odds in (*two.values(), *one.values()):
        assert odds["leans_up"] + odds["leans_down"] <= odds["unclear"] + 1
        assert abs(odds["unclear"] - odds["leans_up"] - odds["leans_down"] - odds["unclear_without_lean"]) <= 1
    assert 30 <= two[1.0]["leans_up"] <= 55 and two[1.0]["leans_down"] <= 1 and 5 <= two[0.0]["leans_up"] <= 20 and 2 <= two[0.0]["leans_down"] <= 15
    # Every benefit meets the same draws, so a row does not depend on which others are asked for; the printed plan has +0.5 too.
    assert v.chances(6, batch=1, rules=2)[1.0] == v.chances(6, batch=1, rules=2, benefits=(1.0,))[1.0]
    assert list(v.chances(3, batch=1)) == [0.0, 0.5, 1.0]
    # The false rate the module quotes: an arm of three or six pairs against an earlier sweep, with no benefit to find.
    for count, sd, rules in ((count, sd, rules) for count in (3, 6) for sd in (0.5, 0.7, 0.87) for rules in (1, 2)):
        odds = v.chances(count, batch=1, sd=sd, rules=rules, benefits=(0.0,))[0.0]
        assert 10 <= odds["leans_up"] + odds["leans_down"] <= 18 and odds["leans_down"] < odds["leans_up"]
    for batch, sd, rules in ((1, 0.5, 1), (0, 0.84, 1), (0, 0.5, 2)):
        v.main(["--plan", "9", "--batch", str(batch), "--pair-sd", str(sd), "--rules", str(rules)])
        shown = capsys.readouterr().out
        for benefit, odds in v.chances(9, batch=batch, sd=sd, rules=rules).items():
            # Leans are tiers of their own, between `helps` and `unclear` (which then means: no direction either).
            assert (f"true benefit {benefit:+.1f}: helps {odds['helps']}%, leans up {odds['leans_up']}%, "
                    f"unclear {odds['unclear_without_lean']}%, leans down {odds['leans_down']}%, "
                    f"no_worthwhile_benefit {odds['no_worthwhile_benefit']}%, hurts {odds['hurts']}%") in shown


def test_the_markdown_and_command_line(tmp_path, capsys):
    records = [c for s in range(9) for c in (cell(s, "E3", 4.0, seed=s, design="L1", n=1), cell(s, "E3", 4.0, seed=s, design="L0", n=1))]
    source = tmp_path / "records.json"
    source.write_text(json.dumps(records))
    v.main(["--records", str(source), "--output", str(tmp_path / "out.json")])
    output = json.loads((tmp_path / "out.json").read_text())
    library = next(r for r in output["results"] if r["id"] == "shared-library")
    assert library["label"] == "no_worthwhile_benefit" and library["seen_on_development"] and output["settings"]["delta"] == v.DELTA
    assert "seeing the team's factor library helps" in (tmp_path / "out.md").read_text()
    with pytest.raises(SystemExit):
        v.main(["--output", "x.json"])
