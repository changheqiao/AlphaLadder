import json
import os

import pytest

from analysis.private_reuse import audit_trial, main
from research_runtime import private_reuse as scanner
from research_runtime.private_reuse import History, private_hint, scan_work


def write(work, path, text):
    target = work / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def test_static_imports_are_distinct_local_edges_only(tmp_path):
    write(tmp_path, "local.py", "import local")
    write(tmp_path, "pkg/helper.py", "raise Exception('do not run me')")
    write(tmp_path, "pkg/first.py", "import helper\nfrom . import helper\nimport math")
    write(tmp_path, "pkg/second.py", "from .helper import x\nfrom local import y")
    write(tmp_path, "main.py", "from pkg import helper as h\nimport pkg.helper\nimport local as y")
    result = scan_work(tmp_path)
    assert result["files"] == 5
    assert [(r["module"], r["count"]) for r in result["imports"]] == [("pkg.helper", 3), ("local", 2)]
    assert "pkg/helper.py" in private_hint(result)
    assert "do not run me" not in json.dumps(result)


def test_nested_function_ast_grouping_and_overlap(tmp_path):
    helper = "def resid(x):\n    def wavg(): return '保密'\n    return x + wavg()"
    write(tmp_path, "a.py", helper)
    write(tmp_path, "b.py", helper.replace("x +", "x+"))
    write(tmp_path, "c.py", helper.replace("保密", "different"))
    result = scan_work(tmp_path)
    outer, inner = result["duplicates"]
    assert outer["count"] == inner["count"] == 2
    assert outer["kind"] == "residual" and inner["kind"] == "weighted_mean"
    assert outer["repeated_chars"] == result["repeated_chars"] == len(helper) - 1
    assert "保密" not in json.dumps(result, ensure_ascii=False)
    hint = private_hint(result)
    assert "resid" in hint and "wavg" in hint and "standalone" in hint
    assert "research_runtime.stats" in hint and "residual, weighted_mean" in hint


def test_nested_helpers_inside_different_experiments(tmp_path):
    for i in range(3):
        write(tmp_path, f"e{i}.py", f"def test{i}():\n    def roll(x): return x + 1\n    return roll({i})")
    summary = scan_work(tmp_path)
    group, = summary["duplicates"]
    assert (group["kind"], group["count"], group["new_copies"]) == ("rolling", 3, 2)
    assert "trailing_mean" in private_hint(summary)


def test_exclude_supplied_material_standalone_factors_and_bad_files(tmp_path):
    helper = "def rk(x): return x\n"
    for path in ("example_factor.py", "baseline_factors/a.py", "reading/b.py", ".tmp/c.py"):
        write(tmp_path, path, helper)
    write(tmp_path, "f.py", helper + "def factor(day): return {}")
    write(tmp_path, "x.py", helper)
    write(tmp_path, "bad.py", "def bad()")
    write(tmp_path, "unsafe\nname.py", helper)
    result = scan_work(tmp_path)
    assert result["skipped"] == 2 and result["files"] == 2 and result["factor_files"] == 1
    assert private_hint(result) == ""


def test_links_special_paths_and_limits(tmp_path, monkeypatch):
    work = tmp_path / "work"
    target = write(tmp_path, "other/secret.py", "def x(): return True")
    work.mkdir()
    (work / "link.py").symlink_to(target)
    (work / "dir").symlink_to(target.parent)
    (work / "copy.py").hardlink_to(target)
    os.mkfifo(work / "fifo.py")
    assert scan_work(work)["files"] == 0
    assert scan_work(work / "dir")["truncated"]
    write(work, "a.py", "x=10")
    write(work, "b.py", "x=20")
    write(work, "big.py", "x=100000")
    monkeypatch.setattr(scanner, "MAX_FILE_BYTES", 5)
    assert scan_work(work)["files"] == 2
    monkeypatch.setattr(scanner, "MAX_BYTES", 6)
    result = scan_work(work)
    assert result["files"] == 1 and result["truncated"]
    monkeypatch.setattr(scanner, "MAX_ENTRIES", 1)
    assert scan_work(work)["truncated"]


def test_snapshot_deltas_track_edges_and_functions_independently(tmp_path):
    seen = History()
    helper = "def rk(x): return x"
    write(tmp_path, "lib.py", helper)
    write(tmp_path, "run.py", "import lib")
    first = scan_work(tmp_path, seen=seen)
    assert first["new_paths"] == 2 and len(first["imports"]) == 1
    write(tmp_path, "run.py", "import lib\n" + helper)
    second = scan_work(tmp_path, seen=seen)
    assert second["imports"] == [] and second["new_paths"] == 0
    assert second["duplicates"][0]["new_copies"] == 1
    assert second["duplicates"][0]["kind"] == "rank"
    write(tmp_path, "run.py", "import lib\n" + helper + "\nprint(3)")
    third = scan_work(tmp_path, seen=seen)
    assert third["imports"] == third["duplicates"] == [] and third["repeated_chars"] == 0


def event(label, seat, number, phase="research"):
    return dict(type="session_ended", session=label, agent=seat, round=number, phase=phase)


def test_trial_uses_end_order_and_never_combines_seats(tmp_path):
    events = [event("01-r01-support-1", "r01", 1, "support"),
              event("01-r01-research-1", "r01", 1), event("01-r02-research-1", "r02", 1),
              event("02-r01-research-1", "r01", 2)]
    helper = "def rk(x): return x"
    for i, row in enumerate(events):
        work = tmp_path / "sessions" / row["session"] / "work"
        write(work, "lib.py", helper)
        if i in {1, 3}:
            write(work, "run.py", "import lib\n" + helper)
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="finished"):
        audit_trial(tmp_path)
    with log.open("a") as stream:
        stream.write('{"type":"trial_finished"}\n')
    out = tmp_path / "report.json"
    main([str(tmp_path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["totals"] == dict(seats=2, sessions=4, limited_sessions=0,
                                    import_edges=1, duplicate_copies=1, repeated_chars=len(helper))
    assert [r["new_paths"] for r in report["sessions"]] == [1, 1, 1, 0]
    assert report["sessions"][1]["duplicates"][0]["count"] == 2
    assert helper not in out.read_text()


def test_reject_unsafe_session_label(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_text(json.dumps(event("../escape", "r01", 1)) + '\n{"type":"trial_finished"}\n')
    with pytest.raises(ValueError, match="unsafe"):
        audit_trial(tmp_path)


def test_bad_encoding_and_oversized_imports_are_skipped(tmp_path):
    write(tmp_path, "huge.py", "from package import " + ",".join(f"x{i}" for i in range(600)))
    (tmp_path / "bad.py").write_bytes(b"\xff\xfe")
    (tmp_path / "good.py").write_bytes(b"\xef\xbb\xbfdef rk(x): return x")
    result = scan_work(tmp_path)
    assert result["files"] == 1 and result["skipped"] == 2
