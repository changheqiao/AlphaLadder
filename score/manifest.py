"""Bundle pre-registered scoring inputs and their exact factor code."""
import argparse
import hashlib
import json
from pathlib import Path

from orchestrator.events import read_events, replay
from qrbase import pipeline
from qrbase.artifacts import atomic_bytes, digest, json_bytes
from qrbase.runner import factor_id, scan


BASELINES = ("zero", "momentum", "reversal", "ten_factors")
BASELINE_ID = digest({
    baseline: [spec.id for spec in pipeline.factors(baseline=baseline).specs]
    for baseline in BASELINES
})


def make_manifest(trials):
    runs, factors = {}, {}
    data_id, model_id = None, None
    for path in sorted(map(Path, trials)):
        if path.name in runs or path.name in BASELINES:
            raise ValueError(f"Duplicate or reserved trial name: {path.name}")
        summary = json.loads((path / "summary.json").read_text())
        events = list(read_events(path / "events.jsonl"))
        if not events or events[-1]["type"] != "trial_finished":
            raise ValueError(f"Trial did not finish: {path}")
        state = replay(path / "events.jsonl")
        final = state["final_set"]
        pool = json.loads((path / "pool_diagnostic.json").read_text())["factor_ids"]
        accepted = sorted(state["library"])
        if final != summary["final_set"] or not set(final + pool).issubset(accepted):
            raise ValueError(f"Trial sets are inconsistent: {path}")
        if data_id is None:
            data_id, model_id = summary["data_id"], summary["model_id"]
        if (data_id, model_id) != (summary["data_id"], summary["model_id"]):
            raise ValueError("All trials must share the development store and fixed model")
        for key in accepted:
            source = (path / "factors" / f"{key}.py").read_text()
            if key != factor_id(source):
                raise ValueError(f"Factor code was changed after submission: {key}")
            scan(source)
            factors[key] = source
        lead_reads = {key for event in events if event["type"] == "read" and event.get("agent") == "lead"
                      for key in event.get("factor_ids", [])}
        audits = [event for event in events if event["type"] == "transcript_audit"]
        runs[path.name] = {
            **{key: summary[key] for key in ("structure", "n", "seed", "matched_n", "fix", "spent_usd",
                                            "evaluate_calls", "submissions", "distinct_factors", "select_failure")},
            "final_set": final, "pool": pool, "accepted": accepted, "cv": summary["cv"],
            "lead_reads": len(lead_reads), "audit_flags": sum(len(audit["flagged"]) for audit in audits),
            "scratch_analyses": sum(audit["scratch_analyses"] for audit in audits),
            "lead_tokens": sum(
                sum(event["tokens"].get(key, 0) for key in ("input_tokens", "output_tokens"))
                for event in events if event["type"] == "session_ended" and event.get("agent") == "lead"
            ),
            "factors": {key: {
                field: state["library"][key][field] for field in ("name", "max_abs_corr", "submissions")
            } for key in accepted},
        }
        if "token_budget_per_agent" in summary:
            runs[path.name].update({
                key: summary[key] for key in ("token_budget_per_agent", "total_tokens", "agents")
            })
    if not runs:
        raise ValueError("Provide at least one completed trial")
    return {"version": 1, "data_id": data_id, "model_id": model_id, "baseline_id": BASELINE_ID,
            "baselines": list(BASELINES), "runs": runs, "factors": factors}


def load_manifest(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Manifest SHA-256 differs from the committed hash")
    manifest = json.loads(raw)
    if manifest["version"] != 1 or manifest["baseline_id"] != BASELINE_ID or manifest["baselines"] != list(BASELINES):
        raise ValueError("Unsupported manifest or different baseline code")
    for key, source in manifest["factors"].items():
        if key != factor_id(source):
            raise ValueError("Factor hash does not match its code")
        scan(source)
    for run in manifest["runs"].values():
        for label in ("accepted", "final_set", "pool"):
            ids = run[label]
            if len(ids) != len(set(ids)) or not set(ids).issubset(manifest["factors"]):
                raise ValueError(f"Invalid factor IDs in {label}")
            if label != "accepted" and (len(ids) > 32 or not set(ids).issubset(run["accepted"])):
                raise ValueError(f"Invalid factor set in {label}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-manifest")
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Manifest output already exists")
    raw = json_bytes(make_manifest(args.trials)) + b"\n"
    atomic_bytes(args.output, raw)
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
