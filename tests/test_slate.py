"""The one scoring pass over the slate: what the slate must contain, what happens when a factor or the machine fails,
and that the pass gives exactly the scores the shared pipeline gives, on a rehearsal and on a fake sealed store."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from analysis.cells import events as trial_events
from baselines.brute_force import brute_factors
from baselines.factors import MOMENTUM, REVERSAL
from qrbase import pipeline
from qrbase.artifacts import json_bytes
from qrbase.cv import Evaluator, cv, factor_correlation, folds_for
from qrbase.model import FixedModel
from qrbase.runner import Runner, factor_id
from score import panels as panels_module
from score import score_slate, slate as slate_module
from score.manifest import load_manifest, make_manifest
from score.panels import Panels, tolerant
from score.score_oos import release, score_sets
from score.slate import best_distinct, build, check, load_slate, match
from tests.native import create_native, development_dates, sealed_dates
from tests.test_collaboration import run_team


# --- a small archive of finished cells, as sweeps leave them -------------------------------------------------------

@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("archive")
    development, _, _ = create_native(root / "stores", dates=development_dates(50))
    data = pipeline.load_data("dev", root=development, verify=True)
    engine = Evaluator(data, FixedModel(), root / "cache")
    runs, manifests = root / "runs", {}
    for experiment, n, visibility in (("e4-l3-fixture", 2, "shared_library"), ("e4-l2-fixture", 3, "shared_board")):
        folder = runs / "token-experiments" / experiment / "trials"
        scheduler, _ = run_team(engine, folder, n=n, rounds=3, visibility=visibility, name="n0x-random_direction-s1")
        path = f"docs/{experiment}/oos-manifest.json"
        raw = json_bytes(make_manifest([scheduler.directory])) + b"\n"
        (root / path).parent.mkdir(parents=True)
        (root / path).write_bytes(raw)
        (root / f"{path}.sha256").write_text(hashlib.sha256(raw).hexdigest())
        manifests[path] = raw
    return root, development, data, engine, runs, manifests


@pytest.fixture(scope="module")
def grid():
    """Four grid factors are enough for the pass; the whole grid is checked in test_brute_force.py."""
    names = ("return_last_30m", "return_open_to_1459", "volatility_last_60m", "range_position_today")
    return {name: brute_factors()[name] for name in names}


@pytest.fixture
def small_grid(monkeypatch, grid):
    for module in (slate_module, score_slate):
        monkeypatch.setattr(module, "brute_factors", lambda: grid)


def parsed(root, manifests):
    return {path: load_manifest(root / path, hashlib.sha256(raw).hexdigest()) for path, raw in manifests.items()}


def built(archive, **options):
    root, _, data, engine, runs, manifests = archive
    panels = Panels(data, root / "cache", workers=4)
    slate = build(data, engine.model, panels, parsed(root, manifests), runs, workers=4, **options)
    return {**slate, "manifests": [{"path": path, "sha256": hashlib.sha256(raw).hexdigest()}
                                   for path, raw in manifests.items()]}


def written(root, slate, name="slate.json"):
    raw = json_bytes(slate) + b"\n"
    (root / name).write_bytes(raw)
    return root / name, hashlib.sha256(raw).hexdigest()


def arguments(archive, path, sha, output, *more):
    root, development = archive[0], archive[1]
    return ["--slate", str(path), "--sha256", sha, "--development", str(development), "--cache", str(root / "cache"),
            "--output", str(output), "--root", str(root), "--worker-command", json.dumps(plain_worker()), *more]


def plain_worker():
    return [sys.executable, "-m", "qrbase.factor_worker"]


# --- the slate ------------------------------------------------------------------------------------------------------

def test_slate_names_every_cell_and_every_extra_set(archive, small_grid):
    root, _, _, engine, runs, manifests = archive
    slate = built(archive)
    assert {(cell["id"], cell["family"], cell["design"], cell["n"]) for cell in slate["cells"]} == {
        ("e4-l3-fixture/n0x-random_direction-s1", "S5", "L1", 2), ("e4-l2-fixture/n0x-random_direction-s1", "S6a", "L2", 3)}
    for cell in slate["cells"]:
        folder = runs / "token-experiments" / cell["experiment"] / "trials" / cell["trial"]
        bases = {event["round"]: event["factor_ids"] for event in trial_events(folder, "team_base")}
        selection = json.loads((folder / "selection.json").read_text())
        assert cell["extra_sets"] == {"after_round_1": bases[2], "after_round_2": bases[3],
                                      "nomination_greedy": selection["nomination_greedy"]["factor_ids"]}
    union = {key for raw in manifests.values() for run in json.loads(raw)["runs"].values() for key in run["accepted"]}
    assert set(slate["references"]["union-all"]) == union and set(slate["references"]["union-32"]) <= union
    # The comparison sets' daily development CV is the pipeline's own, on the days of the cells' archived CV.
    baseline = pipeline.factors(baseline="ten_factors")
    X = pipeline.compute(baseline, engine.data, cache=root / "cache" / "factors")
    expected = cv(X, engine.data, engine.model, folds_for(engine.data))["daily"]
    assert [day["pnl_bps"] for day in slate["development_cv"]["ten_factors"]] == pytest.approx([day["pnl_bps"] for day in expected])
    archived = [day["date"] for day in next(iter(json.loads(next(iter(manifests.values())))["runs"].values()))["cv"]["daily"]]
    assert all([day["date"] for day in daily] == archived for daily in slate["development_cv"].values())
    path, sha = written(root, slate)
    loaded, _ = load_slate(path, sha, root)
    assert loaded["cells"] == slate["cells"]
    with pytest.raises(ValueError, match="committed hash"):
        load_slate(path, "0" * 64, root)


def test_cells_and_archived_runs_must_match_both_ways(archive, small_grid):
    root, _, _, _, runs, manifests = archive
    first, second = manifests
    loaded = parsed(root, manifests)
    found = slate_module.formal_cells(runs)
    assert match(found, loaded)[1] == []
    with pytest.raises(ValueError, match="matches 0 archived runs"):
        match(found, {first: loaded[first]})
    with pytest.raises(ValueError, match="matches 2 archived runs"):
        match(found, {**loaded, "copy.json": loaded[first]})
    # An archived run that is no formal cell has to be left out by name, with a reason.
    other = json.loads(json.dumps(loaded[first]))
    other["runs"] = {"pilot": {**next(iter(other["runs"].values())), "total_tokens": 1}}
    more = {**manifests, "docs/pilot.json": json_bytes(other) + b"\n"}
    (root / "docs/pilot.json").write_bytes(more["docs/pilot.json"])
    widened = (*archive[:5], more)
    with pytest.raises(ValueError, match="need a reason"):
        built(widened)
    slate = built(widened, left_out=["docs/pilot.json::pilot=a pilot run"])
    assert slate["left_out"] == [{"manifest": "docs/pilot.json", "run": "pilot", "reason": "a pilot run"}]
    with pytest.raises(ValueError, match="not an unclaimed archived run"):
        built(archive, left_out=["docs/pilot.json::pilot=a pilot run"])


def test_slate_check_refuses_what_the_repository_contradicts(archive, small_grid, monkeypatch):
    root, _, _, _, _, manifests = archive
    slate, loaded = built(archive), parsed(root, manifests)
    check(slate, loaded)

    def broken(change, message):
        copy = json.loads(json.dumps(slate))
        change(copy)
        with pytest.raises(ValueError, match=message):
            check(copy, loaded)

    broken(lambda s: s["cells"].pop(), "must be a cell or be left out")
    broken(lambda s: s["cells"].append(s["cells"][0]), "named twice")
    broken(lambda s: s["cells"][0].update(id="e4-l3-fixture/other"), "not by its experiment")
    broken(lambda s: s["cells"][0].update(seed=-1), "another size or seed")
    broken(lambda s: s["cells"][0]["extra_sets"].update(nomination_greedy=["f" * 64]), "invalid set")
    broken(lambda s: s["references"]["union-all"].pop(), "exactly the union")
    broken(lambda s: s["references"].update({"union-32": ["f" * 64]}), "Invalid reference set")
    broken(lambda s: s["policy"].update(cpu_seconds_per_day=1), "another rule for failing factors")
    broken(lambda s: s.update(grid_id="0"), "another C3 grid")
    broken(lambda s: s.update(model_id="0"), "another development store or model")
    broken(lambda s: s["cells"][0].update(cv=s["cells"][0]["cv"] + 0.01), "differs from its manifest")
    broken(lambda s: s["development_cv"].pop("brute-32"), "development CV on the same days")
    broken(lambda s: s["development_cv"]["brute-32"].pop(), "development CV on the same days")


def test_trials_must_agree_on_a_factors_own_score(tmp_path):
    for name, score in (("a", 1.0), ("b", 1.0), ("c", 1.1)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "library.json").write_text(json.dumps({"f": {"pnl_bps": score}}))
    assert slate_module.single_scores([{"folder": tmp_path / "a"}, {"folder": tmp_path / "b"}]) == {"f": 1.0}
    with pytest.raises(ValueError, match="different CV scores"):
        slate_module.single_scores([{"folder": tmp_path / "a"}, {"folder": tmp_path / "c"}])


def test_the_slate_command_builds_the_same_slate_and_writes_its_hash(archive, small_grid, tmp_path, capsys):
    root, development, _, _, runs, manifests = archive
    out = tmp_path / "slate.json"
    common = ["--data", str(development), "--runs", str(runs), "--cache", str(root / "cache"), "--root", str(root),
              "--worker-command", json.dumps(plain_worker())]
    slate_module.main([*common, "--manifests", *manifests, "--output", str(out)])
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert capsys.readouterr().out.split()[-1] == sha and Path(f"{out}.sha256").read_text().split()[0] == sha
    assert load_slate(out, sha, root)[0] == json.loads(json_bytes(built(archive)))
    with pytest.raises(SystemExit):                                                    # never over an existing slate
        slate_module.main([*common, "--manifests", *manifests, "--output", str(out)])
    first = next(iter(manifests))
    recorded = root / f"{first}.sha256"
    kept = recorded.read_text()
    recorded.write_text("0" * 64)
    try:
        with pytest.raises(SystemExit):                                                # an archived manifest that changed
            slate_module.main([*common, "--manifests", *manifests, "--output", str(tmp_path / "other.json")])
    finally:
        recorded.write_text(kept)
    with pytest.raises(ValueError, match="not an unclaimed archived run"):             # the reason reaches the builder
        slate_module.main([*common, "--manifests", *manifests, "--leave-out", f"{first}::nobody=a reason",
                           "--output", str(tmp_path / "other.json")])
    with pytest.raises(ValueError):                                                    # a formal cell that no given manifest holds
        slate_module.main([*common, "--manifests", first, "--output", str(tmp_path / "other.json")])
    assert not (tmp_path / "other.json").exists()


def test_best_distinct_drops_a_factor_close_to_any_better_one():
    rng = np.random.default_rng(0)
    base, middle, other = rng.normal(size=(3, 40, 50))
    near = lambda x, y, weight: weight * x + np.sqrt(1 - weight ** 2) * y
    # b is close to a, and c is close to b but not to a. b is dropped, and c is dropped because b is better than c.
    a, b = base, near(base, middle, 0.93)
    c = near(b, other, 0.93)
    values = {"a": a, "b": b, "c": c, "d": rng.normal(size=(40, 50)), "e": -a}
    assert abs(factor_correlation(a, b)) > 0.9 and abs(factor_correlation(b, c)) > 0.9 > abs(factor_correlation(a, c))
    scores = {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0, "e": 1.0}
    assert best_distinct(scores, values.__getitem__) == ["a", "d"]          # e is a with the sign turned
    assert best_distinct({"d": 2.0, "a": 2.0}, values.__getitem__, count=1) == ["a"]


# --- factors that fail ----------------------------------------------------------------------------------------------

BROKEN_DAY = MOMENTUM.replace("def factor(day):\n", "def factor(day):\n    if day.date == '{date}':\n        raise KeyError('boom')\n")
RANDOM = "import numpy as np\ndef factor(day):\n    draw = np.random.default_rng()\n    return {t: float(draw.random()) for t in day.universe()}\n"
SLOW = "def factor(day):\n    x = 0\n    for i in range(10**9):\n        x += i\n    return {}\n"


def test_a_failing_day_costs_that_day_only(engine, tmp_path):
    rows = engine.data.rows
    dates = [engine.market.dates[row] for row in rows]
    runner = Runner(engine.market, tmp_path)
    clean, record = tolerant(runner, MOMENTUM, rows)
    assert record == {} and np.array_equal(clean, runner.run(MOMENTUM, rows=rows, cached=False), equal_nan=True)
    values, record = tolerant(runner, BROKEN_DAY.format(date=dates[4]), rows)
    assert list(record["raised"]) == [dates[4]] and "boom" in record["raised"][dates[4]] and "differs" not in record
    assert np.isnan(values[4]).all()
    assert np.array_equal(np.delete(values, 4, axis=0), np.delete(clean, 4, axis=0), equal_nan=True)


def test_a_factor_over_its_cpu_limit_and_one_that_never_starts_are_recorded(engine, tmp_path):
    rows = engine.data.rows[:2]
    values, record = tolerant(Runner(engine.market, tmp_path, timeout=0.2), SLOW, rows)
    assert len(record["raised"]) == 2 and "CPU time" in next(iter(record["raised"].values())) and np.isnan(values).all()
    command = ["/bin/sh", "-c", "exit 1"]
    values, record = tolerant(Runner(engine.market, tmp_path, worker_command=command), MOMENTUM, rows)
    assert len(record["raised"]) == 2 and np.isnan(values).all()


def test_an_output_that_changes_is_dropped_on_test_days_and_kept_on_development_days(engine, tmp_path):
    key = factor_id(RANDOM)
    panels = Panels(engine.data, tmp_path, workers=2)
    panels.add({key: RANDOM})
    development = panels.development_values(key)
    assert np.isfinite(development).mean() > 0.9 and panels.records["development"][key]["differs"]
    panels.attach(engine.data, 8)
    assert np.isnan(panels.test_values(key)).all() and panels.records["test"][key]["differs"]
    assert np.isfinite(panels.values(key)[:8]).any() and np.isnan(panels.values(key)[8:]).all()


def test_a_factor_that_reads_past_the_cutoff_is_dropped_on_test_days(engine, tmp_path, monkeypatch):
    from qrbase.data import MINUTES
    leak = 'def factor(day):\n    return day.today()["close"].groupby(level="ticker").last().to_dict()\n'
    original = engine.market._window
    monkeypatch.setattr(engine.market, "_window", lambda query, row, days: (
        original(query, row, days)[0], len(MINUTES) if query == "today" else original(query, row, days)[1]))
    _, record = tolerant(Runner(engine.market, tmp_path), leak, engine.data.rows)
    assert len(record["differs"]) == 5


def test_panels_resume_from_disk(engine, tmp_path, monkeypatch):
    key = factor_id(MOMENTUM)
    first = Panels(engine.data, tmp_path, workers=2)
    first.add({key: MOMENTUM})
    first.attach(engine.data, 8)
    first.prepare([key], "development")
    first.prepare([key], "test")
    whole = first.values(key)
    monkeypatch.setattr(panels_module, "tolerant", lambda *args: pytest.fail("computed again"))
    monkeypatch.setattr(Runner, "worker", lambda *args: pytest.fail("computed again"))
    again = Panels(engine.data, tmp_path, workers=2)
    again.add({key: MOMENTUM})
    again.attach(engine.data, 8)
    assert np.array_equal(again.values(key), whole, equal_nan=True)
    with pytest.raises(ValueError, match="does not match its ID"):
        again.add({"0" * 64: REVERSAL})


def test_training_sessions_must_be_the_development_sessions(engine, tmp_path):
    panels = Panels(engine.data, tmp_path)
    later = pipeline.from_market(engine.market, start=engine.data.days[1])
    with pytest.raises(ValueError, match="must be the development sessions"):
        panels.attach(later, 5)


def test_many_failures_at_once_point_at_the_machine():
    keys, days = [f"f{i}" for i in range(200)], [f"d{i}" for i in range(64)]
    broken = score_slate.broken_machine
    assert broken({}, keys, days) is None
    assert broken({"f0": {"raised": {"d1": "x"}}, "f1": {"differs": ["d2"]}}, keys, days) is None
    assert "no score" in broken({key: {"raised": {"d7": "x"}} for key in keys[:20]}, keys, days)          # one bad day
    assert "no score" in broken({key: {"raised": dict.fromkeys(days, "x")} for key in keys[:3]}, keys, days)
    assert "no score" in broken({key: {"differs": ["d2"]} for key in keys[:5]}, keys, days)


# --- the pass -------------------------------------------------------------------------------------------------------

def test_rehearsal_gives_the_manifest_scorers_numbers(archive, small_grid, tmp_path, monkeypatch):
    root, _, data, engine, _, manifests = archive
    slate = built(archive)
    path, sha = written(root, slate, "rehearsal.json")
    start = data.days[-12]
    output = tmp_path / "scores.json"
    assert score_slate.main(arguments(archive, path, sha, output, "--prepare-only")) == 0 and not output.exists()
    assert score_slate.main(arguments(archive, path, sha, output, "--rehearse-from", start)) == 0
    result = json.loads(output.read_text())
    assert result["rehearsal"] and result["split"]["test"] == list(data.days[-12:]) and result["problems"] == {}
    assert result["environment"]["largest_cv_difference"] == 0
    partition = pipeline.split(data.days, train_end=data.days[-13], test_start=start)
    by_run = {cell["manifest"]: cell["id"] for cell in slate["cells"]}
    cells = {cell["id"]: cell for cell in result["cells"]}
    for manifest_path, manifest in parsed(root, manifests).items():
        old = score_sets(manifest, data, engine.model, partition, tmp_path / "old")
        for name, run in old["runs"].items():
            mine = cells[by_run[manifest_path]]["scores"]
            assert mine["final_set"]["daily"] == run["score"]["daily"] and mine["pool"]["daily"] == run["pool_score"]["daily"]
        for name, score in old["baselines"].items():
            assert result["baselines"][name]["daily"] == score["daily"]
        for key, score in old["factors"].items():
            assert result["factors"][key]["test"]["pnl_bps"] == pytest.approx(score["pnl_bps"], abs=1e-9)
    assert all({"after_round_1", "after_round_2", "nomination_greedy"} <= set(cell["scores"]) for cell in result["cells"])
    assert score_slate.main(arguments(archive, path, sha, output, "--rehearse-from", start)) == 2     # already published
    # When too much fails, nothing is scored unless the person running it says so, and then the file says so.
    monkeypatch.setattr(score_slate, "MAX_FAILED", -1)
    stopped = tmp_path / "stopped.json"
    assert score_slate.main(arguments(archive, path, sha, stopped, "--rehearse-from", start)) == 2 and not stopped.exists()
    assert score_slate.main(arguments(archive, path, sha, stopped, "--rehearse-from", start, "--accept-failures")) == 0
    assert "That is the machine" in json.loads(stopped.read_text())["accepted_failures"]


def test_one_model_on_every_factor_is_the_fixed_model(archive, grid, tmp_path, monkeypatch):
    _, _, data, engine, _, _ = archive
    panels = Panels(data, archive[0] / "cache", workers=2)
    keys = {factor_id(code): code for code in grid.values()}
    panels.add(keys)
    panels.attach(data, len(data.days) - 12)
    partition = pipeline.split(data.days, train_end=data.days[-13], test_start=data.days[-12])
    scorer = score_slate.Scorer(panels, data, engine.model, partition)
    monkeypatch.setattr(score_slate, "BLOCK", 3)
    whole, normal = scorer.every(keys), scorer.ids(keys)
    assert whole["daily"] == normal["daily"]
    assert whole["model_gain"] == pytest.approx({key: gain for key, gain in normal["model_gain"].items() if gain})


def test_oracle_is_the_best_possible_portfolio(archive, tmp_path):
    _, _, data, engine, _, _ = archive
    panels = Panels(data, archive[0] / "cache")
    panels.attach(data, len(data.days) - 12)
    partition = pipeline.split(data.days, train_end=data.days[-13], test_start=data.days[-12])
    oracle = score_slate.Scorer(panels, data, engine.model, partition).oracle()
    assert oracle["ic"] == pytest.approx(1) and all(day["pnl_bps"] > 0 for day in oracle["daily"])


def test_the_machine_must_reproduce_the_archived_development_scores(archive, small_grid, tmp_path, capsys, monkeypatch):
    root, _, _, _, runs, manifests = archive
    slate = built(archive)
    first = next(iter(manifests))
    changed = json.loads(manifests[first])
    # The slate and the manifest agree with each other on a wrong score, so only recomputing it can notice.
    altered = next(iter(changed["runs"]))
    changed["runs"][altered]["cv"]["pnl_bps"] += 0.01
    raw = json_bytes(changed) + b"\n"
    (root / "docs/changed.json").write_bytes(raw)
    for cell in slate["cells"]:
        if cell["manifest"] == first:
            cell["manifest"] = "docs/changed.json"
            cell["cv"] += 0.01 if cell["run"] == altered else 0
    slate["manifests"] = [{"path": "docs/changed.json", "sha256": hashlib.sha256(raw).hexdigest()}
                          if item["path"] == first else item for item in slate["manifests"]]
    path, sha = written(root, slate, "changed-slate.json")
    original, opened = pipeline.load_data, []
    monkeypatch.setattr(pipeline, "load_data", lambda store, *a, **k: opened.append(store) or original(store, *a, **k))
    output = tmp_path / "scores.json"
    assert score_slate.main(arguments(archive, path, sha, output, "--oos", str(tmp_path / "nowhere"))) == 2
    assert "does not reproduce" in capsys.readouterr().err and opened == ["dev"] and not output.exists()

    # The sets the rules compare agents with are checked the same way.
    slate = built(archive)
    slate["development_cv"]["ten_factors"][0]["pnl_bps"] += 1.0
    path, sha = written(root, slate, "changed-baseline.json")
    assert score_slate.main(arguments(archive, path, sha, output, "--prepare-only")) == 2
    assert "ten_factors differs" in capsys.readouterr().err


def test_sealed_pass_on_a_fake_store_end_to_end(archive, small_grid, tmp_path, monkeypatch):
    root, development, _, engine, _, manifests = archive
    # The sealed store has its own columns: one stock left the index and two joined. One of them sorts before every
    # development stock, so the development columns are not the first ones of the joined store.
    sids = ["A9001", *(f"T{i:04}" for i in range(24) if i != 9), "T9002"]
    sealed, _, _ = create_native(tmp_path / "oos-store", dates=sealed_dates(), sids=sids, kind="oos", seed=8, early=None)
    path, sha = written(root, built(archive), "sealed.json")
    checked = []
    monkeypatch.setattr(Runner, "verify_isolation", lambda self, paths: checked.extend(paths))
    output = tmp_path / "scores.json"
    assert score_slate.main(arguments(archive, path, sha, output, "--oos", str(sealed))) == 0
    result = json.loads(output.read_text())
    assert not result["rehearsal"] and result["split"]["test"] == sealed_dates()
    assert {Path(item).parent.name for item in checked} == {"dev", "oos"}

    # The same scores from the simple route: one cube over both stores.
    oos = pipeline.load_data("oos", root=sealed, development=pipeline.load_data("dev", root=development))
    data = pipeline.from_market(oos.market)
    partition = pipeline.split(data.days, train_end="2026-07-31", test_start="2026-08-03")
    cells = {cell["id"]: cell["scores"] for cell in result["cells"]}
    for manifest_path, manifest in list(parsed(root, manifests).items())[:1]:
        simple = score_sets(manifest, data, engine.model, partition, tmp_path / "simple")
        run = next(iter(simple["runs"].values()))
        mine = cells[f"{Path(manifest_path).parent.name}/n0x-random_direction-s1"]
        assert mine["final_set"]["daily"] == run["score"]["daily"] and mine["pool"]["daily"] == run["pool_score"]["daily"]
        assert result["baselines"]["ten_factors"]["daily"] == simple["baselines"]["ten_factors"]["daily"]

    # Once: not under another name, and not one manifest at a time.
    assert score_slate.main(arguments(archive, path, sha, tmp_path / "again.json", "--oos", str(sealed))) == 2
    other, other_sha = written(root, {**json.loads(path.read_text()), "note": "the same slate, renamed"}, "renamed.json")
    assert score_slate.main(arguments(archive, other, other_sha, tmp_path / "again.json", "--oos", str(sealed))) == 2
    # The receipts say so themselves: neither moving the published file away nor the slate's own receipt is what stops it.
    output.rename(tmp_path / "moved.json")
    (path.parent / f".sealed-{sha}.json").unlink()
    (other.parent / f".sealed-{other_sha}.json").unlink(missing_ok=True)
    assert score_slate.main(arguments(archive, path, sha, tmp_path / "again.json", "--oos", str(sealed))) == 2
    for name, raw in manifests.items():
        digest = hashlib.sha256(raw).hexdigest()
        with pytest.raises(ValueError, match="already published"):
            with release(tmp_path / "single.json", digest, root / Path(name).parent / f".sealed-{digest}.json"):
                pytest.fail("A manifest of the slate was scored again")


def test_a_crash_before_the_scores_can_be_repeated(archive, small_grid, tmp_path, monkeypatch):
    root, development, _, _, _, manifests = archive
    slate = {**built(archive), "note": "crash"}
    path, sha = written(root, slate, "crash.json")
    listed = {item["path"]: item["sha256"] for item in slate["manifests"]}
    for manifest_path, digest in listed.items():                     # other tests in this module sealed these
        (root / Path(manifest_path).parent / f".sealed-{digest}.json").unlink(missing_ok=True)
    output = tmp_path / "scores.json"
    with pytest.raises(RuntimeError):
        with score_slate.release_all(output, sha, path, listed, True, root):
            raise RuntimeError("power cut")
    with score_slate.release_all(output, sha, path, listed, True, root):
        output.write_text("{}")
    with pytest.raises(ValueError, match="already published"):
        with score_slate.release_all(tmp_path / "two.json", sha, path, listed, True, root):
            pytest.fail("A second pass was allowed")
