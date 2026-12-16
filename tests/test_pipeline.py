import json

import pytest

from analysis.notebook_support import human_score
from qrbase import pipeline


def custom_shares(day):
    return day.shares().to_dict()


def test_pipeline_compiles_notebook_code_and_keeps_human_ledger_separate(engine, tmp_path):
    selected = pipeline.factors(extra=[custom_shares])
    X = pipeline.compute(selected, engine.data, cache=engine.cache)
    assert X.table().index.names == ["day", "ticker"]
    assert list(X.table().columns) == list(X.ids)
    assert X.table().shape == (len(engine.data.days) * len(engine.data.tickers), 1)

    data = engine.data
    partition = pipeline.split(data.days, train_end=data.days[7])
    trained = pipeline.train(X, data.target, partition, fixed_model=engine.model)
    report = pipeline.evaluate(trained, X, data, partition.test)
    assert report.table().index.tolist() == list(data.days[8:])

    trial_log = tmp_path / "trials" / "example" / "events.jsonl"
    trial_log.parent.mkdir(parents=True)
    original = b'{"type": "evaluate"}\n'
    trial_log.write_bytes(original)
    human = human_score(tmp_path, "custom", X, data, partition)
    assert human.daily == report.daily
    assert trial_log.read_bytes() == original
    entry = json.loads((tmp_path / "human" / "events.jsonl").read_text())
    assert entry["actor"] == "human"
    assert entry["factor_ids"] == list(X.ids)


def test_dev_loader_rejects_oos_before_opening_arrays(tmp_path):
    (tmp_path / "meta.json").write_text('{"store": "oos"}')
    with pytest.raises(ValueError, match="does not accept"):
        pipeline.load_data("dev", root=tmp_path)


def test_notebook_defaults_find_runs_from_notebook_directory(tmp_path, monkeypatch):
    from analysis.notebook_support import paths

    (tmp_path / "PROBLEM.md").touch()
    cwd = tmp_path / "notebooks"
    cwd.mkdir()
    monkeypatch.delenv("QR_RUNS_DIR", raising=False)
    monkeypatch.delenv("QR_DEV_STORE", raising=False)
    monkeypatch.chdir(cwd)
    assert paths() == (tmp_path / "runs", tmp_path / "runs" / "fixture")
