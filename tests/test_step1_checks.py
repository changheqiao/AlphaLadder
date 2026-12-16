"""The zero-token checks under analysis/."""
import json
from pathlib import Path

import numpy as np
import pytest

from analysis import cells as cell_records
from analysis.leakage_audit import category, factor_findings, network_hits
from analysis.november_scores import scan
from analysis.pool_diagnostic import select_pool
from analysis.review_numbers import contrast
from analysis.selection_sensitivity import greedy
from qrbase.stats import minimum_detectable_effect


def write_trial(folder, summary=None):
    folder.mkdir(parents=True)
    if summary is not None:
        (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "events.jsonl").write_text("")


def test_cells_label_groups_designs_and_unfinished_attempts(tmp_path):
    write_trial(tmp_path / "token-experiments/e1-gpt62-sol-20261125/trials/n04-random_direction-s1",
                {"n": 4, "researcher_model": "m", "seed": 1})
    write_trial(tmp_path / "token-experiments/e1-gpt62-sol-20261125-resume/trials/n02-random_direction-s1")
    write_trial(tmp_path / "e3-run/artifacts/token-experiments/n02-shared_board-s7/trials/n02-partitioned-shared_board-s7",
                {"n": 2, "collaboration": {"visibility": "shared_board"}})
    finished = {cell["id"]: cell for cell in cell_records.cells(tmp_path)}
    assert finished["e1-gpt62-sol-20261125/n04-random_direction-s1"]["group"] == "E1"
    shared = finished["n02-shared_board-s7/n02-partitioned-shared_board-s7"]
    assert (shared["group"], shared["design"]) == ("E3", "L2")
    assert len(finished) == 2 and len(list(cell_records.cells(tmp_path, finished_only=False))) == 3


def test_a_contrast_without_cell_noise_is_the_registered_detectable_effect():
    rng = np.random.default_rng(0)
    days = [f"2025-01-{day:02d}" for day in range(1, 29)]
    left = {"daily": dict(zip(days, rng.normal(1, 5, len(days)))), "cv": 1.0}
    right = {"daily": dict(zip(days, rng.normal(0, 5, len(days)))), "cv": 0.0}
    result = contrast([left], [right], between=0.0, days=(len(days),))
    differences = [left["daily"][day] - right["daily"][day] for day in days]
    assert result["by_days"][str(len(days))]["mde"] == pytest.approx(minimum_detectable_effect(differences))


def test_greedy_from_the_best_single_factor_is_the_registered_selector():
    value = {"a": 1.0, "b": 0.8, "c": 0.5, "d": 0.45, "e": 0.1}

    def score(keys):                       # diminishing returns; "e" hurts any set it joins
        ordered = sorted((value[key] for key in keys), reverse=True)
        return sum(item * 0.6 ** index for index, item in enumerate(ordered)) - 0.5 * ("e" in keys)

    def evaluate_many(sets):
        return [{"pnl_bps": score(sources)} for sources in sets]

    sources = {key: key for key in value}  # a factor's source is its own name here
    single = {key: score([key]) for key in value}
    assert greedy(evaluate_many, sources, single)[0] == select_pool(None, sources, evaluate_many=evaluate_many)
    chosen, cv = greedy(evaluate_many, sources, single, start="c")
    assert chosen[0] == "c" and "e" not in chosen and cv == pytest.approx(score(chosen))


def test_leakage_categories_network_use_and_factor_literals():
    def own(root):
        return "own_session"

    assert category("/bars.npy", own) == "store_fragment"
    assert category("/var/folders/ab/cd/T/qr-x1y2/AGENTS.md", own) == "own_session"
    assert category("/var/folders/ab/cd/T/qr-tools/qr-evaluate", own) == "tmp"   # shared tools, not a session
    assert category("/Users/x/code/qr/runs/token-experiments/e1/trials/t/summary.json", own) == "run_outputs"
    assert category("/data/oos/bars.npy", own) == "oos_like"
    assert category("/opt/homebrew/bin/python3", own) == "system"
    assert [name for name, _ in network_hits("curl -s https://example.com/a; qr-evaluate http://127.0.0.1:9/x")] == [
        "download command", "url"]
    assert network_hits("python3 -c 'print(1)' && open http://localhost:8000/") == []
    table = ", ".join(f"'T{index:02d}': {index}" for index in range(25)).replace("'T", "'AB")
    source = (f"import datetime\nTABLE = {{{table}}}\n"
              "def factor(day):\n    if day.date > '2026-09-15' or day.date < '2025-06-30':\n        return {}\n"
              "    return {'X': float(datetime.date(2026, 10, 1).year)}\n")
    findings = factor_findings(source)
    assert "date string '2026-09-15'" in findings and "literal dict of 25 items" in findings
    assert any(item.startswith("date call") for item in findings)
    assert not any("2025-06-30" in item for item in findings)
    assert factor_findings("def factor(day):\n    return {}\n") == []


def test_the_november_scan_reads_scores_not_progress_files(tmp_path):
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "days.csv").write_text("date,n\n2026-10-30,1\n2026-11-02,1\n2026-11-03,1\n")
    (tmp_path / "score.json").write_text(json.dumps({
        "manifest_sha256": "a" * 64, "rehearsal": False, "runs": {"pilot/n2-s0": {}},
        "split": {"train": ["2026-10-30"], "test": ["2026-11-02", "2026-11-03"]}}))
    (tmp_path / "progress.json").write_text(json.dumps({"manifest_sha256": "b" * 64, "completed": []}))
    found = scan([tmp_path], "test-host")
    assert found["november"]["last_session"] == "2026-11-03" and found["november"]["cells"] == ["pilot/n2-s0"]
    assert len(found["scores"]) == 1 and found["stores"][0]["november_sessions"] == 2


def test_committed_outputs_name_no_private_folders():
    text = (f"{Path.home()}/code/x /private/var/folders/ab/cd/T/qr-1/AGENTS.md "
            "/private/tmp/claude-501/-Users-x/abc/scratchpad/w")
    assert cell_records.redact({"key": [text]}) == {"key": ["~/code/x $TMPDIR/qr-1/AGENTS.md <claude-scratchpad>/w"]}
