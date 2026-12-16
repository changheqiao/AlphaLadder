"""The unseal rules of the registration, as code. The same functions judge the real scores and the simulations that
say how often each rule fires, so the odds quoted for a rule are the odds of the rule that is applied.

    python -m analysis.unseal --odds --slate S --sha256 H --output odds.json              # development data only
    python -m analysis.unseal --scores scores.json --slate S --sha256 H --output verdicts.json

Each rule has three outcomes, `support`, `contradict` and `undecided`, and a low bar: one standard error and a majority
in the same direction. Daily PnL before costs is the score and rank IC a sign check (PROBLEM.md).

| rule | support | contradict |
|---|---|---|
| `signal` the agents' factors carry real signal | t >= 1 and at least two of three equal consecutive parts of the window positive | mean <= 0 |
| `beats_ten_factors`, `beats_brute_32` agents beat factors nobody searched for | t of the scaled daily difference >= 1, at least 60% of the conditions above, mean rank IC above | t <= -1, at most 40%, rank IC below |
| `four_beat_one` E1, four agents with four budgets against one | t >= 1, at least 11 of 18 pairs up, rank IC difference > 0 | t <= -1, at least 11 of 18 down, rank IC difference < 0 |
| `ranking` the development ranking of designs is useful | Spearman over the conditions >= 0.3 | <= 0 |
| `ledger_l2`, `ledger_l0`, `roles` one design against another, paired by seed | t >= 1, every pair up, rank IC difference > 0 | t <= -1, every pair down, rank IC difference < 0 |

A condition is one family, model, design and team size (E1's two sweeps count as one family, E3's anchors as E3), and
conditions weigh the same however many cells they hold. Where a rule compares sets of very different volatility, each
set's daily PnL is divided by its SD on development days, which is fixed before the unseal.

The same output carries the belief verdicts (analysis/verdicts.py) on the window, with the way an `unclear` one leans, what
they say together with the development verdicts, and the numbers that decide nothing: retention, the cost bar, the
ceiling table, which accepted factors kept their direction, and the scores of the sets after each round.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.verdicts import (
    BELIEFS, DELTA_HELD_OUT, FIRST_PROTOCOL, SD_CELL, SD_SHARED, day_error, judge_all, markdown as beliefs_markdown, pairs,
    said, settings as belief_settings, weigh,
)

T_BAR = 1.0
BEAT_SHARE = 0.6
E1_SHARE = 11 / 18
RANK_BAR = 0.3
COST_BAR = 2.0                 # bps a day: 1 bp of cost a side, traded twice
SAME_CONDITION = {"E1r": "E1", "anchor": "E3"}
DESIGN_PAIRS = {"ledger_l2": (("S5", "L3"), ("S6a", "L2")), "ledger_l0": (("S5", "L3"), ("S6a", "L0")),
                "roles": (("S5c", "L5v2"), ("S5", "L3"))}
REFERENCE_RULES = {"beats_ten_factors": "ten_factors", "beats_brute_32": "brute-32"}
ERROR_RANK_IC = 0.0105         # what two runs of one design differ by, per cell (E3's L2 rerun); PnL: SD_CELL


def outcome(support, contradict):
    return "support" if support else "contradict" if contradict else "undecided"


def t_value(x):
    spread = x.std(ddof=1)
    return float(x.mean() / (spread / math.sqrt(len(x)))) if spread else 0.0


def ranks(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


class Book:
    """Daily scores of every cell over one window: `pnl` and `rank_ic` are (cell x day) arrays, and `references` maps
    a name to its two daily rows (the ten-factor baseline, C2's and C3's best 32)."""

    def __init__(self, cells, days, pnl, rank_ic, references):
        self.cells, self.days = cells, list(days)
        self.pnl, self.rank_ic = np.asarray(pnl, dtype=float), np.asarray(rank_ic, dtype=float)
        self.references = {name: (np.asarray(series["pnl"], dtype=float), np.asarray(series["rank_ic"], dtype=float))
                           for name, series in references.items()}
        if self.pnl.shape != (len(cells), len(self.days)) or self.rank_ic.shape != self.pnl.shape:
            raise ValueError("A book needs one row per cell and one column per day")
        groups = {}
        for i, cell in enumerate(cells):
            key = (SAME_CONDITION.get(cell["family"], cell["family"]), cell["model"], cell["design"], cell["n"])
            groups.setdefault(key, []).append(i)
        self.conditions = list(groups)
        self.average = np.zeros((len(groups), len(cells)))
        for row, members in enumerate(groups.values()):
            self.average[row, members] = 1 / len(members)

    def window(self, pnl, rank_ic, references):
        """The same cells over other days (a simulated window)."""
        book = object.__new__(Book)
        book.cells, book.conditions, book.average = self.cells, self.conditions, self.average
        book.days, book.pnl, book.rank_ic, book.references = range(pnl.shape[1]), pnl, rank_ic, references
        return book

    def pairs(self, first, second, keys):
        """[(i, j)]: cells that satisfy `first` and `second` and agree on `keys`, each control used once."""
        held = {}
        for j, cell in enumerate(self.cells):
            if second(cell):
                held.setdefault(tuple(cell[key] for key in keys), []).append(j)
        found = []
        for i, cell in enumerate(self.cells):
            if first(cell):
                partners = held.get(tuple(cell[key] for key in keys), [])
                if len(partners) > 1:
                    raise ValueError(f"Several controls for {cell['id']}")
                found += [(i, j) for j in partners]
        return found

    def e1_pairs(self):
        team = lambda n: lambda cell: cell["family"] in ("E1", "E1r") and cell["n"] == n
        return self.pairs(team(4), team(1), ("family", "model", "seed"))

    def design_pairs(self, name):
        (family, design), (other, control) = DESIGN_PAIRS[name]
        of = lambda group, level: lambda cell: (cell["family"], cell["design"]) == (group, level) and cell["n"] == 4
        return self.pairs(of(family, design), of(other, control), ("model", "seed"))


# --- the rules ---------------------------------------------------------------------------------------------------

def paired(book, matched, share):
    if len(matched) < 3:
        return {"outcome": "undecided", "pairs": len(matched), "reason": "fewer than three pairs"}
    first, second = map(list, zip(*matched))
    pnl, rank_ic = book.pnl[first] - book.pnl[second], book.rank_ic[first] - book.rank_ic[second]
    each, need = pnl.mean(axis=1), share * len(matched) - 1e-9
    up, down, t, rank = int((each > 0).sum()), int((each < 0).sum()), t_value(pnl.mean(axis=0)), float(rank_ic.mean())
    return {"outcome": outcome(t >= T_BAR and up >= need and rank > 0, t <= -T_BAR and down >= need and rank < 0),
            "pairs": len(matched), "pairs_up": up, "difference_bps": float(pnl.mean()), "t": t, "rank_ic_difference": rank}


def beats(book, reference, development):
    pnl, rank_ic = book.references[reference]
    spread = development.pnl.std(axis=1, ddof=1)
    other = development.references[reference][0].std(ddof=1)
    scaled, level = book.pnl / spread[:, None], pnl / other
    above = float((book.average @ scaled.mean(axis=1) > level.mean()).mean())
    rank = float((book.average @ book.rank_ic).mean() - rank_ic.mean())
    t = t_value((book.average @ scaled).mean(axis=0) - level)
    return {"outcome": outcome(t >= T_BAR and above >= BEAT_SHARE - 1e-9 and rank > 0,
                               t <= -T_BAR and above <= 1 - BEAT_SHARE + 1e-9 and rank < 0),
            "t": t, "conditions_above": above, "rank_ic_difference": rank,
            "agents_bps": float((book.average @ book.pnl).mean()), "reference_bps": float(pnl.mean())}


def judge(book, development):
    """Every rule on one window. `development` is the same cells' development book (volatilities and ranking)."""
    daily = (book.average @ book.pnl).mean(axis=0)
    parts = [float(part.mean()) for part in np.array_split(daily, 3)]
    result = {"signal": {"outcome": outcome(t_value(daily) >= T_BAR and sum(part > 0 for part in parts) >= 2,
                                            daily.mean() <= 0),
                         "mean_bps": float(daily.mean()), "t": t_value(daily), "parts_bps": parts}}
    for rule, reference in REFERENCE_RULES.items():
        if reference in book.references:
            result[rule] = beats(book, reference, development)
    result["four_beat_one"] = paired(book, book.e1_pairs(), E1_SHARE)
    before, after = development.average @ development.pnl.mean(axis=1), book.average @ book.pnl.mean(axis=1)
    rho = float(np.corrcoef(ranks(before), ranks(after))[0, 1]) if len(before) > 2 else 0.0
    result["ranking"] = {"outcome": outcome(rho >= RANK_BAR, rho <= 0), "spearman": rho, "conditions": len(before)}
    for rule in DESIGN_PAIRS:
        result[rule] = paired(book, book.design_pairs(rule), 1.0)
    return result


def conclusion(development, held_out, leans=(None, None)):
    """What the development verdict on a belief and the one on sealed (or forward) days say together. A label always
    speaks first. Only where neither layer has one do the `leans` count: the same way on both layers, or on the one layer
    that is named. Two layers that lean apart say nothing."""
    bounded = ("no_worthwhile_benefit", "hurts")
    if "helps" in (development, held_out) and (development in bounded or held_out in bounded):
        return "conflict"
    layer = {(True, True): "both", (True, False): "development_only", (False, True): "held_out_only"}
    for label, wanted in (("not_worth_it", bounded), ("useful", ("helps",))):
        found = layer.get((development in wanted, held_out in wanted))
        if found:
            return f"{label}: {found}"
    ways = {way for way in leans if way}
    if len(ways) == 1:
        return f"leans_{'useful' if ways == {'up'} else 'against'}: {layer[leans[0] is not None, leans[1] is not None]}"
    return "unclear"


# --- numbers that decide nothing ---------------------------------------------------------------------------------

def describe(book, development):
    """What was kept of the development PnL, and whether it would pay the costs."""
    level, before = float((book.average @ book.pnl).mean()), float((development.average @ development.pnl).mean())
    kept = level / before
    label = ("very good" if kept >= 0.5 else "acceptable" if kept >= 0.25 else "mostly in sample" if kept > 0 else "nothing kept")
    daily = (book.average @ book.pnl).mean(axis=0)
    return {"development_bps": before, "window_bps": level, "kept": kept, "kept_label": label,
            "kept_se": float(daily.std(ddof=1) / math.sqrt(len(daily)) / before), "pays_one_bp_a_side": level >= COST_BAR,
            "by_condition": [{"condition": list(key), "development_bps": float(a), "window_bps": float(b)} for key, a, b in zip(
                book.conditions, development.average @ development.pnl.mean(axis=1), book.average @ book.pnl.mean(axis=1))]}


def ceiling(scores, book, development):
    """DESIGN.md section 7's first table: the references, the condition that led on development days, and zero."""
    best = int((development.average @ development.pnl.mean(axis=1)).argmax())
    levels = {name: scores["references"][name] for name in ("oracle", "union-all", "union-32", "brute-all", "brute-32")}
    levels.update({name: scores["baselines"][name] for name in ("ten_factors", "zero")})
    rows = [{"set": name, "pnl_bps": item["pnl_bps"], "ic": item["ic"], "rank_ic": item["rank_ic"]} for name, item in levels.items()]
    members = np.flatnonzero(book.average[best])
    mean = lambda key: float(np.mean([scores["cells"][i]["scores"]["final_set"][key] or 0.0 for i in members]))
    rows.insert(1, {"set": "best condition on development: " + " ".join(map(str, book.conditions[best])),
                    "pnl_bps": mean("pnl_bps"), "ic": mean("ic"), "rank_ic": mean("rank_ic")})
    oracle = rows[0]["pnl_bps"]
    return [{**row, "share_of_oracle": row["pnl_bps"] / oracle} for row in rows]


def survival(scores, manifests, cells):
    """Per design: of the accepted factors that had a direction on development days (the sign of their rank IC), how
    many kept it on the window, and the mean window rank IC in that direction, averaged over cells."""
    groups = {}
    for cell in cells:
        kept = []
        for key in manifests[cell["manifest"]]["runs"][cell["run"]]["accepted"]:
            before, after = (scores["factors"][key][period]["rank_ic"] for period in ("development", "test"))
            if before and after is not None:
                kept.append(np.sign(before) * after)
        if kept:
            groups.setdefault((cell["family"], cell["model"], cell["design"], cell["n"]), []).append(
                (len(kept), np.mean(np.array(kept) > 0), np.mean(kept)))
    return [{"condition": list(key), "cells": len(items), "factors_per_cell": float(np.mean([item[0] for item in items])),
             "kept_direction": float(np.mean([item[1] for item in items])),
             "mean_directed_rank_ic": float(np.mean([item[2] for item in items]))} for key, items in groups.items()]


def after_each_round(scores):
    """Mean window PnL of the team's best set after each round, for the designs that recorded it: a token-dose curve."""
    groups = {}
    for cell in scores["cells"]:
        levels = {label: item["pnl_bps"] for label, item in cell["scores"].items() if label.startswith("after_round_")}
        if levels:
            key = (cell["family"], cell["model"], cell["design"], cell["n"])
            groups.setdefault(key, []).append({**levels, "final_set": cell["scores"]["final_set"]["pnl_bps"]})
    return [{"condition": list(key), "cells": len(items),
             **{label: float(np.mean([item[label] for item in items])) for label in sorted(set.intersection(*map(set, items)))}}
            for key, items in groups.items()]


# --- how often each rule fires -------------------------------------------------------------------------------------

WORLDS = {"nothing": (0.0, 0.0), "keep 25%": (0.25, 0.25), "keep 50%": (0.5, 0.5), "keep 75%": (0.75, 0.75),
          "keep 50%, references keep all": (0.5, 1.0)}


def windows(rng, total, days, block=5):
    """The day indices of one simulated window: blocks of consecutive development sessions."""
    starts = rng.integers(0, total - block + 1, size=days // block + 1)
    return (starts[:, None] + np.arange(block)).ravel()[:days]


def true_means(development):
    """(PnL, rank IC) of every cell in a world where its signal is the mean of its condition: luck inside one is not."""
    condition_of = (development.average > 0).argmax(axis=0)
    return tuple((development.average @ series.mean(axis=1))[condition_of] for series in (development.pnl, development.rank_ic))


def odds(development, *, days=64, volatility=1.0, samples=3000, seed=20261202, worlds=None):
    """{world: {rule: [support %, contradict %]}} over simulated windows drawn from development days.

    Blocks of five consecutive sessions keep runs of days and the same-day correlation between cells. A cell's mean is
    `keep` times the mean of its CONDITION, so luck inside a condition is not signal, plus the error a same-design rerun
    showed for one cell. `volatility` widens the days (1.4: a rougher window than development)."""
    rng = np.random.default_rng(seed)
    pnl_means, rank_means = true_means(development)
    noise_pnl = development.pnl - development.pnl.mean(axis=1, keepdims=True)
    noise_rank = development.rank_ic - development.rank_ic.mean(axis=1, keepdims=True)
    result = {}
    for world, (keep, reference_keep) in (worlds or WORLDS).items():
        counts = {}
        for _ in range(samples):
            drawn = windows(rng, len(development.days), days)
            error = rng.normal(0, 1, len(development.cells))
            book = development.window(
                volatility * noise_pnl[:, drawn] + (keep * pnl_means + SD_CELL * error)[:, None],
                noise_rank[:, drawn] + (keep * rank_means + ERROR_RANK_IC * error)[:, None],
                {name: (volatility * (pnl[drawn] - pnl.mean()) + reference_keep * pnl.mean(),
                        rank_ic[drawn] - rank_ic.mean() + reference_keep * rank_ic.mean())
                 for name, (pnl, rank_ic) in development.references.items()})
            for rule, item in judge(book, development).items():
                tally = counts.setdefault(rule, [0, 0])
                tally[0] += item["outcome"] == "support"
                tally[1] += item["outcome"] == "contradict"
        result[world] = {rule: [round(100 * value / samples, 1) for value in tally] for rule, tally in counts.items()}
    return result


BENEFITS = (0.0, 0.5, 1.0, 1.5)


def belief_odds(development, contrasts=None, *, days=64, delta=DELTA_HELD_OUT, samples=1000, seed=20261202, benefits=BENEFITS):
    """{belief: {"pairs": count, benefit: {label: percent}}}: how often the belief rule gives each label on a window
    like a sealed one, when the mechanism's true benefit is `benefit` bps a day and the window holds signal. `leans_up`
    and `leans_down` are the parts of `unclear` that lean. `together` counts `conclusion` over both layers, the
    development days with the same cells and so the same errors and shift: agreement between the layers is therefore no
    independent repeat, and its odds under a benefit of zero are the most that one could expect.

    The daily noise and its same-day correlation are the development days'. Every cell has its own error, drawn again for
    the other selection rule (the two choose different sets: their per-pair difference on development days has SD 0.6,
    and two independent errors of 0.34 a cell give 0.68), except where a cell has only one rule. A contrast between two
    sweeps adds their shared shift."""
    contrasts = contrasts if contrasts is not None else json.loads(BELIEFS.read_text())["contrasts"]
    index = {cell["id"]: i for i, cell in enumerate(development.cells)}
    noise = development.pnl - development.pnl.mean(axis=1, keepdims=True)
    rng, result = np.random.default_rng(seed), {}
    for contrast in contrasts:
        matched = pairs(development.cells, contrast)
        if len(matched) < 2:
            continue
        first, second = (np.array([index[cell["id"]] for cell in side]) for side in zip(*matched))
        one_rule = all(cell["family"] in FIRST_PROTOCOL for pair in matched for cell in pair)
        tally, together = ({benefit: {} for benefit in benefits} for _ in range(2))
        count = lambda table, name: table.update({name: table.get(name, 0) + 1})
        for _ in range(samples):
            drawn = windows(rng, len(development.days), days)
            difference = noise[first][:, drawn] - noise[second][:, drawn]
            shift = contrast["batch"] * rng.normal(0, SD_SHARED)
            own, other = (rng.normal(0, SD_CELL, len(matched)) - rng.normal(0, SD_CELL, len(matched)) for _ in range(2))
            error = day_error(difference.mean(axis=0))
            for benefit in benefits:
                sides = [(level + own, None if one_rule else level + other)
                         for level in (np.full(len(matched), shift + benefit), difference.mean(axis=1) + shift + benefit)]
                _, _, before, first_way = weigh(*sides[0], batch=contrast["batch"])
                _, _, label, way = weigh(*sides[1], batch=contrast["batch"], error_days=error, delta=delta)
                count(tally[benefit], label)
                if way:
                    count(tally[benefit], "leans_" + way)
                count(together[benefit], conclusion(before, label, (first_way, way)))
        percent = lambda table: {name: round(100 * number / samples) for name, number in table.items()}
        result[contrast["id"]] = {"pairs": len(matched), **{
            benefit: {**percent(tally[benefit]), "together": percent(together[benefit])} for benefit in benefits}}
    return result


def odds_markdown(tables):
    lines = []
    for title, table in tables.items():
        rules = list(next(iter(table.values())))
        lines += [f"**{title}** (percent of simulated windows; support / contradict)", "",
                  "| rule | " + " | ".join(table) + " |", "|---|" + "---:|" * len(table)]
        lines += [f"| `{rule}` | " + " | ".join(f"{world[rule][0]:.0f} / {world[rule][1]:.0f}" for world in table.values()) + " |"
                  for rule in rules]
        lines.append("")
    return "\n".join(lines)


def belief_odds_markdown(tables):
    """Three tables a window, one row a belief: the labels, the leans, and the leans both layers share. Cells are percent of
    the simulated windows."""
    views = {"no worthwhile benefit / helps": lambda odds: (odds.get("no_worthwhile_benefit", 0), odds.get("helps", 0)),
             "leans down / leans up": lambda odds: (odds.get("leans_down", 0), odds.get("leans_up", 0)),
             "on both layers: leans against / leans useful": lambda odds: tuple(
                 odds["together"].get(f"leans_{way}: both", 0) for way in ("against", "useful"))}
    lines = []
    for title, table in tables.items():
        for view, pick in views.items():
            lines += [f"**{title}** (percent of windows; {view})", "",
                      "| belief | pairs | " + " | ".join(f"true benefit {benefit:+.1f}" for benefit in BENEFITS) + " |",
                      "|---|---:|" + "---:|" * len(BENEFITS)]
            lines += [f"| `{belief}` | {item['pairs']} | " + " | ".join("{} / {}".format(*pick(item[benefit])) for benefit in BENEFITS) + " |"
                      for belief, item in table.items()]
            lines.append("")
    return "\n".join(lines)


# --- reading the slate and the scores ------------------------------------------------------------------------------

def rows(daily):
    """One set's daily scores as two rows. A day without a position has no rank IC: no skill, zero."""
    return {"pnl": [day["pnl_bps"] for day in daily], "rank_ic": [day["rank_ic"] or 0.0 for day in daily]}


def development_book(slate, manifests):
    """The slate's cells on the development CV days, from the archived manifests alone."""
    cells, pnl, rank_ic, days = [], [], [], None
    for cell in slate["cells"]:
        daily = manifests[cell["manifest"]]["runs"][cell["run"]]["cv"]["daily"]
        dates = [day["date"] for day in daily]
        days = days or dates
        if dates != days:
            raise ValueError(f"{cell['id']} was cross-validated on other days")
        series = rows(daily)
        cells.append(cell)
        pnl.append(series["pnl"])
        rank_ic.append(series["rank_ic"])
    return Book(cells, days, pnl, rank_ic, {name: rows(daily) for name, daily in slate["development_cv"].items()})


def scored_book(scores, label="final_set"):
    """The scoring pass's output as a book. Where a design has no set of that name, the set it ran with stands in."""
    cells, pnl, rank_ic = [], [], []
    for cell in scores["cells"]:
        series = rows((cell["scores"].get(label) or cell["scores"]["final_set"])["daily"])
        cells.append(cell)
        pnl.append(series["pnl"])
        rank_ic.append(series["rank_ic"])
    references = {"ten_factors": rows(scores["baselines"]["ten_factors"]["daily"])}
    references.update({name: rows(scores["references"][name]["daily"]) for name in ("brute-32", "union-32")})
    return Book(cells, scores["split"]["test"], pnl, rank_ic, references)


def belief_records(scores):
    """(records, {cell id: {date: pnl}}) for analysis.verdicts: the as-run set, and nominations then greedy."""
    records, daily = [], {}
    for cell in scores["cells"]:
        ran, nominated = cell["scores"]["final_set"], cell["scores"].get("nomination_greedy")
        other = ran if cell["family"] in FIRST_PROTOCOL else nominated
        records.append({**{key: cell[key] for key in ("id", "family", "model", "design", "n", "seed")},
                        "window": ran["pnl_bps"], "other": other and other["pnl_bps"]})
        daily[cell["id"]] = {day["date"]: day["pnl_bps"] for day in ran["daily"]}
    return records, daily


def development_beliefs(slate):
    """The belief verdicts on development days, from the slate's recorded scores (descriptive for `seen` beliefs)."""
    return judge_all([{**cell, "other": cell["other_cv"]} for cell in slate["cells"]])


def verdicts_markdown(result):
    lines = ["| rule | outcome | numbers |", "|---|---|---|"]
    for rule, item in result["rules"].items():
        numbers = ", ".join(f"{key} {value:+.3g}" if isinstance(value, float) else f"{key} {value}"
                            for key, value in item.items() if key not in ("outcome", "parts_bps"))
        lines.append(f"| `{rule}` | {item['outcome']} | {numbers} |")
    level = result["levels"]
    lines += ["", f"Kept {level['kept']:.0%} of the development PnL (one standard error is {level['kept_se']:.0%}): "
              f"{level['kept_label']}. {level['window_bps']:.2f} bps a day before costs against "
              f"{level['development_bps']:.2f}; it would {'' if level['pays_one_bp_a_side'] else 'not '}pay 1 bp a side.",
              "", "| set | bps a day | IC | rank IC | share of oracle |", "|---|---:|---:|---:|---:|"]
    number = lambda value, form: "" if value is None else format(value, form)
    lines += [f"| {row['set']} | {row['pnl_bps']:.2f} | {number(row['ic'], '.3f')} | {number(row['rank_ic'], '.3f')} | "
              f"{row['share_of_oracle']:.1%} |" for row in result["ceiling"]]
    lines += ["", "Common beliefs on this window:", "", beliefs_markdown(result["beliefs"]),
              "", "| belief | development | this window | together |", "|---|---|---|---|"]
    lines += [f"| {item['belief_en']} | {said(item['development'], item['development_lean'])}{' (seen)' if item['seen'] else ''} | "
              f"{said(item['window'], item['window_lean'])} | {item['together']} |" for item in result["conclusions"]]
    return "\n".join(lines) + "\n"


def evaluate(slate, manifests, scores):
    """Everything the registration reads from the sealed or forward scores."""
    development, book = development_book(slate, manifests), scored_book(scores)
    if [cell["id"] for cell in book.cells] != [cell["id"] for cell in development.cells]:
        raise ValueError("The scores do not cover the slate's cells in order")
    rules = judge(book, development)
    records, daily = belief_records(scores)
    window = judge_all(records, score="window", daily=daily, signal=rules["signal"]["outcome"] == "support")
    before = {item["id"]: item for item in development_beliefs(slate)}
    return {
        "rehearsal": scores["rehearsal"], "days": len(book.days), "rules": rules, "levels": describe(book, development),
        "rules_under_nomination_greedy": judge(scored_book(scores, "nomination_greedy"), development),
        "beliefs": window, "belief_settings": belief_settings(),
        "conclusions": [{"id": item["id"], "belief_en": item["belief_en"], "belief_zh": item["belief_zh"],
                         "seen": item["seen_on_development"],
                         "development": before[item["id"]]["label"], "development_lean": before[item["id"]]["lean"],
                         "window": item["label"], "window_lean": item["lean"],
                         "together": conclusion(before[item["id"]]["label"], item["label"], (before[item["id"]]["lean"], item["lean"]))}
                        for item in window if item["kind"] == "belief"],
        "ceiling": ceiling(scores, book, development), "survival": survival(scores, manifests, slate["cells"]),
        "after_each_round": after_each_round(scores),
    }


def main(argv=None):
    from score.slate import load_slate
    parser = argparse.ArgumentParser(prog="python -m analysis.unseal")
    parser.add_argument("--slate", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--scores", type=Path, help="Output of score.score_slate")
    parser.add_argument("--odds", action="store_true", help="How often each rule fires, from development data")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.odds == (args.scores is not None):
        parser.error("Give --odds or --scores")
    slate, manifests = load_slate(args.slate, args.sha256, args.root)
    if args.odds:
        development = development_book(slate, manifests)
        tables = {"64 days": odds(development, samples=args.samples),
                  "64 days, 1.4 times as volatile": odds(development, volatility=1.4, samples=args.samples),
                  "190 days, read once": odds(development, days=190, samples=args.samples)}
        beliefs = {f"{days} days, threshold {DELTA_HELD_OUT}": belief_odds(development, days=days, samples=max(args.samples // 3, 1))
                   for days in (64, 190)}
        result = {"cells": len(development.cells), "conditions": len(development.conditions), "tables": tables,
                  "belief_tables": {title: {belief: {str(key): value for key, value in item.items()} for belief, item in table.items()}
                                    for title, table in beliefs.items()}}
        text = odds_markdown(tables) + "\n" + belief_odds_markdown(beliefs)
    else:
        scores = json.loads(args.scores.read_text())
        if scores["slate_sha256"] != args.sha256:
            raise ValueError("The scores belong to another slate")
        result = evaluate(slate, manifests, scores)
        text = verdicts_markdown(result)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    args.output.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
