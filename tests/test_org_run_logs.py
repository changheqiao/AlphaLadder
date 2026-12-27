"""The published logs of the organization runs replay with the rule checker and the charters' audits."""
import csv
import gzip
import hashlib
import re
from pathlib import Path

import pytest

from charter.host import audit as pods_audit
from committee_charter.host import audit as committee_audit
from orchestrator.org import checker

LOGS = Path(__file__).resolve().parents[1] / "org-run-logs"
ROWS = list(csv.DictReader((LOGS / "MANIFEST.csv").open()))
AUDITS = {"pods": pods_audit, "committee": committee_audit}


@pytest.fixture(scope="module")
def unpacked(tmp_path_factory):
    """Each run as the programs read it: `trial.json` and the plain `events.jsonl`."""
    root = tmp_path_factory.mktemp("org-run-logs")
    for row in ROWS:
        folder = root / row["folder"]
        folder.mkdir()
        (folder / "trial.json").write_bytes((LOGS / row["folder"] / "trial.json").read_bytes())
        (folder / "events.jsonl").write_bytes(gzip.open(LOGS / row["folder"] / "events.jsonl.gz").read())
    return root


def test_manifest_names_every_file_with_its_digest():
    assert len(ROWS) == 28 and sorted(row["folder"] for row in ROWS) == sorted(p.name for p in LOGS.iterdir() if p.is_dir())
    for row in ROWS:
        for name, key in (("trial.json", "trial_json"), ("events.jsonl.gz", "events_gz")):
            data = (LOGS / row["folder"] / name).read_bytes()
            assert len(data) == int(row[f"{key}_bytes"]) and hashlib.sha256(data).hexdigest() == row[f"{key}_sha256"]


def test_rule_checker_replays_every_run(unpacked):
    reports = [checker.check(str(unpacked / row["folder"])) for row in ROWS]
    assert all(report["problems"] == [] for report in reports)
    assert sum(report["actions"] for report in reports) == sum(int(row["org_action"]) for row in ROWS) == 11_849
    assert sum(report["refused"] for report in reports) == 22 and sum(report["carried_out"] for report in reports) == 0


def test_charter_audits_replay_the_five_charter_runs(unpacked, tmp_path):
    reports = {row["folder"]: AUDITS[row["charter"]].report(unpacked / row["folder"], tmp_path / row["folder"])
               for row in ROWS if row["charter"]}
    assert sorted(reports) == ["committee-soft-haiku", "committee-soft-opus", "committee-verified-haiku",
                               "pods-soft-opus", "pods-verified-opus"]
    assert all(report["problems"] == [] for report in reports.values())
    reviews = reports["committee-soft-haiku"]["reviews"]
    assert (reviews["asked"], reviews["asked_of_the_third_before_the_two_disagreed"]) == (66, 11)
    assert reports["committee-verified-haiku"]["reviews"]["asked_of_the_third_before_the_two_disagreed"] == 0
    assert reports["pods-soft-opus"]["decision"]["moves"] == {"pod1": -240000, "pod3": 160000, "pod4": 80000}


def test_no_digest_and_no_amount_in_dollars_is_left():
    left = re.compile(r'sha256_12|\[redacted \d+ chars x|"(?:cost_usd|spent_usd)": [0-9]')
    for row in ROWS:
        assert not left.search(gzip.open(LOGS / row["folder"] / "events.jsonl.gz", "rt").read())
