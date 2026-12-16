import hashlib
import json

import numpy as np
import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.scheduler import Scheduler, Trial
from qrbase.artifacts import file_hash, write_json
from qrbase.data import CUTOFF, FIELDS, MINUTES, NATIVE_FILES, Market, Store
from score.manifest import main as manifest
from score.score_oos import main as score


def test_native_mmap_membership_and_clock(engine, tmp_path):
    original = engine.market.stores[0]
    root = tmp_path / "dev"
    root.mkdir()
    fields = [*FIELDS, "vwap", "transactions"]
    bars = np.pad(original.bars, ((0, 0), (0, 0), (0, 0), (0, 2)))
    target = np.array(original.target)
    member = np.array(original.member)
    early = 2
    lag = np.zeros(target.shape, dtype=int)
    lag[1, 1] = 1
    arrays = {
        "bars": bars, "member": member, "sector": np.zeros(len(original.sids), dtype=np.int8),
        "shares": original.shares, "target": target, "price_1500": bars[:, :, CUTOFF - 1, 3],
        "price_1500_lag": lag, "daily": bars[:, :, -1],
    }
    for name, values in arrays.items():
        np.save(root / f"{name}.npy", values, allow_pickle=False)
    write_json(root / "meta.json", {
        "store": "dev", "minutes": MINUTES, "bar_fields": fields, "daily_fields": fields,
        "n_days": len(original.dates), "n_securities": len(original.sids), "sectors": ["Example"],
    })
    (root / "days.csv").write_text("day,early_close\n" + "".join(
        f"{day},{i == early}\n" for i, day in enumerate(original.dates)
    ))
    (root / "tickers.csv").write_text("col,sid\n" + "".join(
        f"{i},{sid}\n" for i, sid in enumerate(original.sids)
    ))
    (root / "symbols.csv").write_text(
        "col,ticker,first_day,last_day\n"
        f"1,OLD,{original.dates[0]},{original.dates[0]}\n"
        f"1,NEW,{original.dates[1]},{original.dates[-1]}\n"
    )
    (root / "SHA256SUMS").write_text("".join(f"{file_hash(root / name)}  {name}\n" for name in NATIVE_FILES))
    store = Store(tmp_path, verify=True)
    market = Market(store)
    assert isinstance(store.bars, np.memmap)
    assert early not in market.scoring_rows
    assert np.isnan(market.target[1, 1])
    assert "OLD" in market.cross_section(0)["tickers"]
    assert "NEW" in market.cross_section(1)["tickers"]
    _, labels, history = next(market.bars_for("minutes", 1, 1))
    assert "NEW" in labels and "OLD" not in labels
    assert history.shape[1] == 390
    assert next(market.bars_for("today", 1))[2].shape[1] == 330
    clock = store.check_clock()
    assert clock["compared"] > 0 and clock["mismatches"] == 0
    # Deliberately misalign the label price to the 15:00 bar: the data check must catch it.
    np.save(root / "price_1500.npy", bars[:, :, CUTOFF, 3], allow_pickle=False)
    assert Store(tmp_path).check_clock()["mismatches"] > 0
    with (root / "symbols.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        store.verify()


def test_t9_frozen_rehearsal_matches_cv_and_seals(engine, tmp_path):
    trial = Scheduler(Trial(), engine, FakeAdapter(), tmp_path / "trial")
    info = trial.run()
    source = engine.market.stores[0].root
    bundle = tmp_path / "manifest.json"
    manifest([str(trial.directory), "--output", str(bundle)])
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    start, end = engine.market.dates[-3], engine.market.dates[-1]
    output = tmp_path / "scores.json"
    args = [
        "--manifest", str(bundle), "--sha256", sha, "--development", str(source),
        "--rehearse-from", start, "--output", str(output),
    ]
    assert score(args) == 0
    result = json.loads(output.read_text())
    scores = result["runs"][trial.directory.name]["score"]
    assert result["split"] == {"train": list(engine.data.days[:-3]), "test": list(engine.data.days[-3:])}
    sources = [(trial.directory / "factors" / f"{key}.py").read_text() for key in info["final_set"]]
    expected = engine.evaluate(sources, [{"train_end": engine.market.dates[-4], "valid_start": start, "valid_end": end}])
    assert scores["daily"] == expected["daily"]
    assert score(args) == 2
    assert len(result["factors"]) == info["distinct_factors"]


def test_oos_probe_refuses_worker_with_host_data_access(engine, tmp_path):
    from qrbase.runner import FactorError, Runner

    path = engine.market.stores[0].root / "bars.npy"
    with pytest.raises(FactorError, match="protected store"):
        Runner(engine.market, tmp_path).verify_isolation([path])


def test_sealed_receipt_blocks_second_output(tmp_path):
    from score.score_oos import release

    output = tmp_path / "one.json"
    receipt = tmp_path / ".sealed.json"
    with release(output, "digest", receipt):
        write_json(output, {"ok": True})
    with pytest.raises(ValueError, match="already published"):
        with release(tmp_path / "two.json", "digest", receipt):
            pytest.fail("Second score was allowed")
