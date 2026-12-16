"""The slate: everything the one scoring pass will score, fixed before the sealed window is opened.

    python -m score.slate --data "$DEV" --runs "$RUNS" --cache "$RUNS/cache" --output slate.json \\
        --manifests docs/experiments/.../oos-manifest.json ... --leave-out "MANIFEST::RUN=reason" ...

It reads development data only and runs where the trial folders are. The output is one JSON file whose SHA-256 goes
into the registration. It holds:

- the archived manifests by path and hash, byte for byte as archived (they carry every factor's code);
- one entry per formal cell, with the experiment and trial folder it came from. Run names repeat across manifests
  and manifests carry no model or design, so this is the key that joins a score to its cell. Its development CV under
  both selection rules is beside it, so the belief verdicts (analysis/verdicts.py) need no trial folder;
- the sets the manifests do not have: the team's best set after rounds 1 to 3 (designs that recorded it) and the
  nomination-greedy set, from the trial's own records;
- C2 and C3 of DESIGN.md section 7: `union-32`, `union-all`, `brute-32`, `brute-all`, chosen on development CV;
- the development CV, day by day, of the sets the unseal rules compare agents with (analysis/unseal.py): the ten-factor
  baseline, `union-32` and `brute-32`. The cells' own are in their manifests;
- the hash of C3's grid and the rule for a factor that fails on a day.

`load_slate` needs only the repository. It refuses a slate that names an unknown set, that leaves out a run without
saying so, or that was built with other code for the grid, the baselines or the failure rule.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from analysis.cells import cells, events
from analysis.verdicts import FIRST_PROTOCOL, development_records, family
from baselines.brute_force import brute_factors, grid_id
import numpy as np

from qrbase import pipeline
from qrbase.artifacts import atomic_bytes, json_bytes
from qrbase.cv import cv, factor_correlation, folds_for
from qrbase.model import FixedModel
from qrbase.runner import factor_id
from qrbase.sandbox import worker_command
from score.manifest import BASELINE_ID, load_manifest
from score.panels import POLICY, Panels

ROOT = Path(__file__).resolve().parents[1]
BEST, MAX_CORR = 32, 0.9
REFERENCES = ("union-32", "union-all", "brute-32", "brute-all")
COMPARED = ("ten_factors", "union-32", "brute-32")          # sets whose development CV the unseal rules need day by day


# --- building ----------------------------------------------------------------------------------------------------

def formal_cells(runs):
    """Every finished formal cell under `runs` with its trial folder; pilots, smokes and unfinished ones are not."""
    found = []
    for cell in cells(runs):
        name = family(cell["experiment"])
        if name is None or not isinstance(cell["summary"].get("cv"), dict):
            continue
        summary = cell["summary"]
        found.append({
            "id": cell["id"], "experiment": cell["experiment"], "trial": cell["trial"].name, "family": name,
            "model": cell["model"], "design": cell["design"] or ("L0" if name in FIRST_PROTOCOL else None),
            "n": cell["n"], "seed": cell["seed"], "folder": cell["trial"], "summary": summary,
        })
    return found


def match(found, manifests):
    """{cell id: (manifest path, run name)}: the one run with the same team size, seed, tokens, factors and final set.

    Every cell must have exactly one run. Runs nobody claims are returned, to be left out by name."""
    runs = {}
    for path, manifest in manifests.items():
        for name, run in manifest["runs"].items():
            key = (run["n"], run["seed"], run.get("total_tokens"), run["distinct_factors"], tuple(run["final_set"]))
            runs.setdefault(key, []).append((path, name))
    where = {}
    for cell in found:
        summary = cell["summary"]
        key = (summary["n"], summary["seed"], summary.get("total_tokens"), summary["distinct_factors"],
               tuple(summary["final_set"]))
        options = runs.get(key, [])
        if len(options) != 1:
            raise ValueError(f"{cell['id']} matches {len(options)} archived runs, expected one: {options}")
        where[cell["id"]] = options[0]
    claimed = set(where.values())
    if len(claimed) != len(where):
        raise ValueError("Two cells match the same archived run")
    return where, sorted({option for options in runs.values() for option in options} - claimed)


def extra_sets(folder, summary):
    """Sets the trial recorded and the manifest does not carry."""
    sets = {}
    for event in events(folder, "team_base"):                    # written when a round opens; empty before round 1
        if event["factor_ids"]:
            sets[f"after_round_{event['round'] - 1}"] = event["factor_ids"]
    nomination = (summary.get("selection") or {}).get("nomination_greedy") or {}
    if nomination.get("factor_ids"):
        sets["nomination_greedy"] = nomination["factor_ids"]
    return sets


def single_scores(found):
    """{factor ID: development CV of the factor alone}, as the trials recorded it. The same code must agree."""
    scores = {}
    for cell in found:
        for key, entry in json.loads((cell["folder"] / "library.json").read_text()).items():
            if abs(scores.setdefault(key, entry["pnl_bps"]) - entry["pnl_bps"]) > 1e-6:
                raise ValueError(f"Trials recorded different CV scores for factor {key}")
    return scores


def best_distinct(scores, values, *, count=BEST, max_corr=MAX_CORR):
    """DESIGN.md C2: the `count` best by single-factor CV after dropping any factor correlated above `max_corr`
    (in size) with a better one, kept or dropped itself. Ties go to the smaller ID."""
    better, chosen = [], []
    for key in sorted(scores, key=lambda key: (-scores[key], key)):
        panel = values(key)
        if not any(abs(factor_correlation(panel, other)) > max_corr for other in better):
            chosen.append(key)
            if len(chosen) == count:
                break
        better.append(panel)
    return chosen


def compared_sets(references, sources):
    """{name: factor set} of `COMPARED`. `sources` is {factor ID: code}."""
    sets = {name: pipeline.factors(extra=[pipeline.Factor(key, sources[key]) for key in references[name]])
            for name in ("union-32", "brute-32")}
    return {"ten_factors": pipeline.factors(baseline="ten_factors"), **sets}


def development_cv(panels, model, windows, selection):
    """One set's development CV day by day, from the panels on disk."""
    data = panels.development
    values = np.stack([panels.development_values(spec.id) for spec in selection.specs], axis=-1)
    daily = cv(pipeline.Features(data, values, selection), data, model, windows)["daily"]
    return [{key: day[key] for key in ("date", "pnl_bps", "rank_ic")} for day in daily]


def build(data, model, panels, manifests, runs, *, left_out=(), workers=4):
    """`manifests`: {path as written in the slate: parsed manifest}. Development data only."""
    found = formal_cells(runs)
    where, unclaimed = match(found, manifests)
    reasons = {}
    for item in left_out:
        name, _, reason = item.partition("=")
        path, _, run = name.partition("::")
        if not reason or (path, run) not in unclaimed:
            raise ValueError(f"Left out, but not an unclaimed archived run with a reason: {item}")
        reasons[path, run] = reason
    if set(unclaimed) != set(reasons):
        raise ValueError(f"Archived runs without a formal cell need a reason: {sorted(set(unclaimed) - set(reasons))}")

    entries, union = [], single_scores(found)
    records = {record["id"]: record for record in development_records(runs)[0]}
    for cell in sorted(found, key=lambda cell: cell["id"]):
        path, run = where[cell["id"]]
        entries.append({**{key: cell[key] for key in ("id", "experiment", "trial", "family", "model", "design", "n", "seed")},
                        "cv": records[cell["id"]]["cv"], "other_cv": records[cell["id"]]["other"],
                        "manifest": path, "run": run, "extra_sets": extra_sets(cell["folder"], cell["summary"])})
        missing = set(manifests[path]["runs"][run]["accepted"]) - set(union)
        if missing:
            raise ValueError(f"{cell['id']}: accepted factors without a recorded score: {sorted(missing)[:3]}")
    scored = {key for cell in entries for key in manifests[cell["manifest"]]["runs"][cell["run"]]["accepted"]}
    union = {key: union[key] for key in scored}

    grid = {factor_id(source): (name, source) for name, source in brute_factors().items()}
    sources = {key: source for manifest in manifests.values() for key, source in manifest["factors"].items()}
    panels.add({**sources, **{key: source for key, (_, source) in grid.items()},
                **{spec.id: spec.source for spec in pipeline.factors(baseline="ten_factors").specs}})
    windows = folds_for(data)

    def alone(key):
        factor = pipeline.FactorSet((pipeline.Factor(key, panels.sources[key]),))
        X = pipeline.Features(data, panels.development_values(key)[..., None], factor)
        return cv(X, data, model, windows)["pnl_bps"]

    with ThreadPoolExecutor(workers) as pool:
        brute = dict(zip(grid, pool.map(alone, grid)))
    values = panels.development_values
    references = {"union-32": best_distinct(union, values), "union-all": sorted(union),
                  "brute-32": best_distinct(brute, values), "brute-all": sorted(grid)}
    compared = compared_sets(references, panels.sources)
    return {
        "version": 1, "data_id": data.market.id, "model_id": model.id, "baseline_id": BASELINE_ID, "grid_id": grid_id(),
        "policy": POLICY, "cells": entries,
        "left_out": [{"manifest": path, "run": run, "reason": reasons[path, run]} for path, run in sorted(reasons)],
        "references": references,
        "development_cv": {name: development_cv(panels, model, windows, compared[name]) for name in COMPARED},
        "grid_scores": {grid[key][0]: round(score, 6) for key, score in sorted(brute.items(), key=lambda item: grid[item[0]][0])},
        "development_problems": panels.records.get("development", {}),
    }


# --- checking ----------------------------------------------------------------------------------------------------

def check(slate, manifests):
    """Everything that can be checked from the repository alone. Raises on the first problem."""
    if slate["version"] != 1 or slate["baseline_id"] != BASELINE_ID:
        raise ValueError("Unsupported slate or different baseline code")
    if slate["grid_id"] != grid_id():
        raise ValueError("The slate was built with another C3 grid")
    if slate["policy"] != POLICY:
        raise ValueError("The slate was built with another rule for failing factors")
    if set(manifests) != {item["path"] for item in slate["manifests"]}:
        raise ValueError("The slate's manifests were not all loaded")
    for manifest in manifests.values():
        if (manifest["data_id"], manifest["model_id"]) != (slate["data_id"], slate["model_id"]):
            raise ValueError("A manifest used another development store or model")
    used, ids, union = set(), set(), set()
    for cell in slate["cells"]:
        key = (cell["manifest"], cell["run"])
        if key in used or cell["id"] in ids or cell["id"] != f"{cell['experiment']}/{cell['trial']}":
            raise ValueError(f"Cell named twice, or not by its experiment and trial: {cell['id']}")
        used.add(key)
        ids.add(cell["id"])
        run = manifests[cell["manifest"]]["runs"][cell["run"]]
        if (run["n"], run["seed"]) != (cell["n"], cell["seed"]):
            raise ValueError(f"{cell['id']} points at a run of another size or seed")
        if abs(cell["cv"] - run["cv"]["pnl_bps"]) > 1e-9:
            raise ValueError(f"{cell['id']}: the development CV differs from its manifest")
        union |= set(run["accepted"])
        for label, keys in cell["extra_sets"].items():
            if len(keys) > BEST or len(keys) != len(set(keys)) or not set(keys) <= set(run["accepted"]):
                raise ValueError(f"{cell['id']}: invalid set {label}")
    everything = {(path, name) for path, manifest in manifests.items() for name in manifest["runs"]}
    out = {(item["manifest"], item["run"]) for item in slate["left_out"] if item["reason"]}
    if used & out or used | out != everything:
        raise ValueError("Every archived run must be a cell or be left out with a reason")
    references = slate["references"]
    grid = {factor_id(source) for source in brute_factors().values()}
    for name, whole in (("union-32", union), ("brute-32", grid)):
        if len(references[name]) != len(set(references[name])) or len(references[name]) > BEST or not set(references[name]) <= whole:
            raise ValueError(f"Invalid reference set {name}")
    if set(references) != set(REFERENCES) or set(references["union-all"]) != union or set(references["brute-all"]) != grid:
        raise ValueError("union-all and brute-all must be exactly the union and the grid")
    days = [[day["date"] for day in daily] for daily in slate["development_cv"].values()]
    if set(slate["development_cv"]) != set(COMPARED) or any(not day or day != days[0] for day in days):
        raise ValueError("The sets the rules compare with need their development CV on the same days")


def load_slate(path, expected, root=ROOT):
    """(slate, {manifest path: manifest}), both checked against their hashes and against each other."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Slate SHA-256 differs from the committed hash")
    slate = json.loads(raw)
    manifests = {item["path"]: load_manifest(Path(root) / item["path"], item["sha256"]) for item in slate["manifests"]}
    check(slate, manifests)
    return slate, manifests


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m score.slate")
    parser.add_argument("--data", required=True, help="The development store")
    parser.add_argument("--runs", required=True, type=Path, help="The trial folders")
    parser.add_argument("--cache", required=True, type=Path, help="Factor cache; the trials' own cache is reused")
    parser.add_argument("--manifests", required=True, nargs="+", help="Archived manifests, relative to the repository")
    parser.add_argument("--leave-out", action="append", default=[], metavar="MANIFEST::RUN=REASON")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-command", type=json.loads, help="Sandboxed factor-worker argv as a JSON array")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Slate output already exists")
    listed, manifests = [], {}
    for path in args.manifests:
        sha = hashlib.sha256((args.root / path).read_bytes()).hexdigest()
        recorded = (args.root / f"{path}.sha256").read_text().split()[0]
        if sha != recorded:
            parser.error(f"{path} differs from its recorded hash")
        listed.append({"path": path, "sha256": sha})
        manifests[path] = load_manifest(args.root / path, sha)
    data = pipeline.load_data("dev", root=args.data, verify=True)
    model = FixedModel()
    panels = Panels(data, args.cache, workers=args.workers,
                    worker_command=args.worker_command or worker_command([args.data, args.runs]))
    slate = {**build(data, model, panels, manifests, args.runs, left_out=args.leave_out, workers=args.workers),
             "manifests": listed}
    check(slate, manifests)
    raw = json_bytes(slate) + b"\n"
    atomic_bytes(args.output, raw)
    sha = hashlib.sha256(raw).hexdigest()
    args.output.with_name(args.output.name + ".sha256").write_text(f"{sha}  {args.output.name}\n")
    print(f"{len(slate['cells'])} cells, {len(slate['references']['union-all'])} factors, "
          f"{len(slate['development_problems'])} factors with a problem on a development day")
    print(sha)


if __name__ == "__main__":
    main()
