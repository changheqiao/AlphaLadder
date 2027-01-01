"""The published result tables of the organization runs, and the program that draws the figures from them."""
import csv
import gzip
import importlib.util
import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "org-results"
LOGS = RESULTS.parent / "org-run-logs"
FOLDERS = {row["folder"] for row in csv.DictReader((LOGS / "MANIFEST.csv").open())}


def table(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_table_names_its_runs_by_the_folders_of_the_logs():
    assert {row["run"] for row in table("runs.csv")} == FOLDERS and len(FOLDERS) == 28
    scored = {row["run"] for row in table("runs.csv") if row["cv_bps"]}
    assert {row["run"] for row in table("scores.csv")} == scored | {"baseline"} and len(scored) == 23
    assert {row["run"] for row in table("curves.csv")} == scored
    assert {row["run"] for row in table("repeated-work.csv")} == scored - {"flat"}
    assert {row[column] for row in table("pairs.csv") for column in ("first", "second")} == scored
    for name in ("held-out-no-gate.csv", "refusals.csv", "session-ends.csv"):
        assert {row["run"] for row in table(name)} <= FOLDERS


def test_the_six_later_runs_have_the_columns_of_the_run_table():
    later, runs = table("runs-20261231.csv"), table("runs.csv")
    assert list(later[0]) == list(runs[0]) and len(later) == 6
    assert [row["run"] for row in later if not row["cv_bps"]] == ["committee-v2-first-run-delivery"]
    assert {row["baseline_bps"] for row in later if row["cv_bps"]} <= {row["baseline_bps"] for row in runs if row["cv_bps"]}
    for row in later:
        assert int(row["folded"]) <= int(row["allocated"]) and row["rounds"] in ("", "2")


def test_what_the_logs_hold_agrees_with_the_tables():
    actions, refused = {}, {}
    for row in table("refusals.csv"):
        if row["kind"] == "organization" and row["rule"] == "all":
            actions[row["run"]] = int(row["actions"])
        elif row["kind"] == "organization":
            refused[row["run"]] = refused.get(row["run"], 0) + int(row["count"])
    for row in table("runs.csv"):
        events = [json.loads(line) for line in gzip.open(LOGS / row["run"] / "events.jsonl.gz", "rt")]
        ended = [event["tokens"] for event in events if event["type"] == "session_ended"]
        assert int(row["submitted"]) == sum(event["type"] == "submit" for event in events)
        assert int(row["scored"]) == sum(event["type"] == "job_finished" and event["action"] == "submit" for event in events)
        assert actions[row["run"]] == sum(event["type"] == "org_action" for event in events)
        assert refused.get(row["run"], 0) == sum(event["type"] == "org_action" and event["outcome"] == "refused" for event in events)
        if row["run"] != "pods-first-run":          # it stopped with its sessions open
            assert int(row["raw"]) == sum(tokens.get("total_tokens", 0) for tokens in ended)
            assert int(row["folded"]) == sum(tokens.get("charged_tokens", 0) for tokens in ended)
    assert sum(actions.values()) == 11_849 and sum(refused.values()) == 22


def test_the_figure_program_prints_the_numbers_and_draws_the_nine_figures(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("org_results_figures", RESULTS / "figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    monkeypatch.setattr(figures, "OUT", tmp_path)
    runs, paths, repeated = figures.load()
    assert figures.numbers(runs, paths, repeated).startswith("runs 28, with a final set 23; baseline 1.2416")
    tables = figures.tables(runs, paths, repeated)
    assert sorted(tables) == ["Table 4", "Table 7", "Table 8", "Table 9"] and len(tables["Table 4"].splitlines()) == 2 + 28 + 1
    assert "| Flat | hard | GPT | 5.89 ± 0.66 | 5.18 ± 0.64 | 4.59 ± 1.67 | 10.80 (90%) | 235 → 48 → 12 | passed by a person |" in tables["Table 4"]
    for name in ("lead", "budget", "rounds"):
        getattr(figures, f"fig_{name}")(runs, paths)
    for name in ("sealed", "versions", "levels", "spend", "curves", "gates"):
        getattr(figures, f"fig_{name}")(runs)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        f"{name}.png" for name in ("lead", "budget", "rounds", "sealed", "versions", "levels", "spend", "curves", "gates"))


def test_the_chart_program_draws_the_nine_organizations():
    spec = importlib.util.spec_from_file_location("org_results_charts", RESULTS / "org_charts.py")
    charts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(charts)
    drawing = charts.figure()
    names = ("Flat", "Functional", "Divisional", "Pods", "Investment committee", "Matrix", "Academic lab", "Red team", "Startup")
    assert drawing.startswith("<svg") and all(f">{name}</text>" in drawing for name in names)
