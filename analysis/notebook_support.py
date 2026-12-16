"""Development-only notebook settings and a separate human evaluation ledger."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from qrbase import pipeline
from qrbase.artifacts import json_bytes
from qrbase.model import FixedModel


def paths():
    workspace = Path.cwd()
    if workspace.name == "notebooks" and (workspace.parent / "PROBLEM.md").is_file():
        workspace = workspace.parent
    runs = Path(os.environ.get("QR_RUNS_DIR", workspace / "runs")).expanduser().resolve()
    development = Path(os.environ.get("QR_DEV_STORE", runs / "fixture")).expanduser()
    return runs, development


def choose_trial(runs, *, required=False):
    configured = os.environ.get("QR_TRIAL_DIR")
    if configured:
        trial = Path(configured).expanduser().resolve()
        if not (trial / "summary.json").is_file():
            raise ValueError("QR_TRIAL_DIR must point to a completed trial")
        return trial
    candidates = list((runs / "trials").glob("*/summary.json"))
    if candidates:
        return max(candidates, key=lambda path: path.stat().st_mtime_ns).parent
    if required:
        raise ValueError("Run a fake trial or set QR_TRIAL_DIR to a completed trial")
    return None


def holdout(data):
    if data.days[0] <= "2026-03-31" < data.days[-1]:
        end = "2026-03-31"
    else:
        end = data.days[max(0, len(data.days) * 2 // 3 - 1)]
    return pipeline.split(data.days, train_end=end)


def trial_summary(trial, data):
    summary = json.loads((trial / "summary.json").read_text())
    if (summary["data_id"], summary["model_id"]) != (data.market.id, FixedModel().id):
        raise ValueError("Select the trial's development data and fixed model")
    return summary


def human_score(runs, label, X, data, partition):
    """Score once and write an entry in runs/human, outside any trial."""
    model = FixedModel()
    fitted = pipeline.train(X, data.target, partition, fixed_model=model)
    report = pipeline.evaluate(fitted, X, data, partition.test)
    ledger = runs / "human" / "events.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("ab") as stream:
        stream.write(json_bytes({
            "time": datetime.now(timezone.utc).isoformat(), "type": "evaluate", "actor": "human",
            "label": label, "data_id": data.id, "model_id": model.id,
            "factor_ids": X.ids, "strategy": X.factors.strategy,
            "train_end": data.days[partition.train[-1]],
            "valid_start": data.days[partition.test[0]], "valid_end": data.days[partition.test[-1]],
            "pnl_bps": report.as_dict()["pnl_bps"],
        }) + b"\n")
    return report
