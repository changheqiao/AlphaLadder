"""Functional V4 postflight. Replay only, without another model or a new factor execution."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from functional_v3.host.queue import read, require
from functional_v3.host.review import CAP, CELL, _dispatch
from orchestrator import trajectory
from orchestrator.events import read_events
from orchestrator.org import sweep
from orchestrator.token_sweep import session_spend
from qrbase.artifacts import file_hash, json_bytes


ZERO = dict(charged_tokens=0, raw_tokens=0, sessions=0)


def replay_reports(trial, behavior, spend):
    """Compare fresh context and organization evidence to the archived reports."""
    from analysis.functional_context import report as context_report
    from .audit import report as organization_report

    with TemporaryDirectory(prefix="functional-v4-review-") as tmp:
        for name, report in (("context", context_report), ("functional_v4", organization_report)):
            path = Path(tmp) / name
            path.mkdir()
            summary = report(trial, path)
            saved = trial / "behavior" / name / "summary.json"
            require(not saved.is_symlink() and file_hash(path / "summary.json") == file_hash(saved),
                    f"Changed {name} summary")
            if name == "context":
                require(summary["behavior_status"] == behavior["behavior_status"]
                        and summary["rounds_played"] == behavior["rounds_played"]
                        and summary["team_token_budget"] == CAP
                        and all(r["verified_prompts"] == r["sessions"] for r in summary["roles"])
                        and all(sum(r[k] for r in summary["roles"]) == v for k, v in spend.items()),
                        "Unreconciled context report")
            else:
                return summary


def report(root, *, simulated):
    """Use inside the launch profile. Only proven zero-work seats may be idle."""
    from .idle import review_cell

    trial = root / "trials" / CELL
    require(trial.resolve(strict=True) == trial and list(trial.parent.iterdir()) == [trial],
            "Unexpected Functional V4 trial directory")
    plan, progress, ledger = (read(root / name) for name in ("plan.json", "progress.json", "ledger.json"))
    with (root / "registry.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    behavior = read(trial / "behavior/summary.json")
    played, pool = behavior["rounds_played"], behavior["team_pool_remaining"]
    summary, seats = (read(trial / name) for name in ("summary.json", "agent_ledger.json"))
    manifest = root / "oos-manifest.json"  # Development manifest metadata only.
    signature = file_hash(manifest)
    settings = read(root / "settings" / (CELL + ".json"))
    require(plan["order"] == [CELL] and progress["complete"] is True and progress["active"] is None
            and progress["completed"] == [CELL] and progress["stopped"] is None and not progress["egress"]
            and progress["failed"] == {} and not (set(progress["notes"]) - {CELL})
            and progress["attempts"] == {CELL: [dict(trial=CELL, status="ok")]}
            and row["experiment"] == root.name and row["trial"] == CELL and row["template"] == "functional"
            and row["binding"] == "hard" and row["status"] == "ok"
            and signature == row["manifest_sha256"] == progress["manifest_sha256"]
            and (root / "oos-manifest.json.sha256").read_text().split() == [signature, manifest.name]
            and all(row[k] == settings[k] for k in ("prompt_sha256", "template_sha256", "settings_id", "variation_id"))
            and row["variation_id"] == plan["variation_ids"]["functional-hard"], "Incomplete or changed sweep")
    require((plan["rehearsal"] is not None) == simulated and plan["provider"] == "codex"
            and plan["transport"] == row["transport"] == ("scripted" if simulated else "exec")
            and plan["model"] == ("scripted" if simulated else "gpt-6.2-sol")
            and plan["budget_policy"] == row["budget_policy"] == "rolling"
            and plan["roll_until_spent"] and plan["developer_tools"] and plan["shared_runtime"]
            and plan["rerun_rule"]["reruns_per_cell"] == 0 and plan["seeds"] == [summary["seed"]] == [1605851573]
            and summary["division"] == plan["division"] == "random_direction"
            and summary["adapter"] == (sweep.PipedScriptedOrg.__name__ if simulated else "GuardedOfflineCodex")
            and summary["code"]["source_sha256"] == trajectory.code_identity()["source_sha256"],
            "Unexpected plan, adapter or source")
    require(sweep.leak_screen(trial, summary["final_set"]) == read(trial / "leak-screen.json")
            and json_bytes(sweep.checker.check(trial)) == json_bytes(read(trial / "org-check.json")),
            "Screening or organization checks differ")

    # A fixture reports simulated charges but must leave the paid ledger strictly empty.
    actual = session_spend(root)
    spend = {k: behavior["totals"][k] for k in ZERO} if simulated else actual
    charged = spend["charged_tokens"]
    template = plan["templates"]["functional"]
    require(ledger["prior_experiments"] == plan["prior_spend"] == ZERO
            and ledger["this_experiment"] == actual == (ZERO if simulated else spend)
            and ledger["charged_tokens_total"] == actual["charged_tokens"]
            and ledger["spend_cap"] == plan["spend_cap_charged_tokens"] == template["team_token_budget"] == CAP
            and 0 < charged <= CAP and 0 <= pool == behavior["unspent"] == CAP - charged
            and behavior["team_token_budget"] == int(row["team_token_budget"]) == CAP
            and spend["raw_tokens"] == int(row["total_tokens"]) == summary["total_tokens"]
            and all(behavior["totals"][k] == v for k, v in spend.items()), "Rolling ledger mismatch")
    require(plan["rounds"] == behavior["rounds_planned"] == 2 <= played == int(row["actual_rounds"])
            and behavior["stop_reason"] in {"insufficient_for_full_round", "no_new_scored_factor", "session_limit"},
            "Unexpected rolling close")
    # The native check expects only the money assigned to seats. Released credit
    # remains in the pool above. Use actual rounds so that extensions are checked.
    roster = dict(plan, rounds=played, templates={"functional": dict(template, team_token_budget=CAP - pool)})
    result = review_cell(trial, roster, spend, progress["notes"].get(CELL, []), final=True, digest=signature)
    result.update(unused_tokens=pool, team_pool_remaining=pool, team_token_budget=CAP, rounds_played=played,
                  rounds_planned=plan["rounds"], stop_reason=behavior["stop_reason"], spend=spend,
                  source_sha256=summary["code"]["source_sha256"], manifest_sha256=signature)
    require(spend["raw_tokens"] == sum(s["tokens"]["total_tokens"] for s in seats.values())
            and spend["sessions"] == sum(s["tokens"]["sessions"] for s in seats.values())
            and all(len(s["round_charged_tokens"]) == played
                    and sum(s["round_charged_tokens"]) == s["tokens"]["charged_tokens"] for s in seats.values()),
            "Seat totals mismatch")
    if simulated:
        # Fixture adapters do not create paid token-usage files.
        events = list(read_events(trial / "events.jsonl"))
        labels = {e["session"] for e in events if e["type"] == "session_ended"}
        notices = [e["session"] for e in events if e["type"] == "context_dispatch"]
        require(set(notices) == labels and len(labels) == len(notices) == spend["sessions"]
                and not any((trial / "sessions").glob("*/token-usage.jsonl")), "Fixture dispatch mismatch")
    else:
        result["context_dispatch"] = _dispatch(trial, seats, spend, behavior)
    org = replay_reports(trial, behavior, spend)
    result["functional_v4"] = {k: org[k] for k in ("verified", "totals", "approved_after_fail", "selected_after_fail")}
    if org["verified"] is not True:
        result["attention"].append("Incomplete V4 organization audit")
        result["checks_passed"] = False
    return result
