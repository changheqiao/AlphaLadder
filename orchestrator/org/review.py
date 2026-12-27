"""Local checks between paid cells. Consume receipts only, never candidate code."""
from collections import Counter
import csv
import hashlib
import json

from orchestrator.events import read_events
from orchestrator.scheduler import GOOD_STATUSES
from orchestrator.trajectory import code_identity


def review_cell(directory, plan, delta, notes, *, final, digest):
    """Missing or inconsistent receipts stop the queue. Preserve the completed trial."""
    def load(name):
        return json.loads((directory / name).read_text())

    attention = []

    def check(ok, reason):
        if not ok:
            attention.append(reason)

    root = directory.parent.parent
    with (root / "registry.csv").open(newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if r["trial"] == directory.name]
    simulated = plan["rehearsal"] is not None
    name = row["template"]
    config = plan["templates"][name]
    budget = config["team_token_budget"]
    trial, ledger = load("summary.json"), load("agent_ledger.json")
    behavior, runtime = load("behavior/summary.json"), load("behavior/runtime/summary.json")
    rules, screen = load("org-check.json"), load("leak-screen.json")
    resources = load("resource-summary.json")
    check(not notes and row["status"] == "ok", "incomplete reports")
    manifest = root / ("oos-manifest.json" if final else "oos-manifest.partial.json")
    check(hashlib.sha256(manifest.read_bytes()).hexdigest() == digest == row["manifest_sha256"],
          "manifest mismatch")
    check(trial["code"]["source_sha256"] == code_identity()["source_sha256"], "harness changed")
    check(trial["data_id"] == plan["development_id"] and trial["model_id"] == plan["model_id"]
          and row["model"] == plan["model"] and row["infrastructure_id"] == plan["infrastructure_id"],
          "plan mismatch")
    sandbox = plan["runtime"]["read_guard"]["sandbox_layer"]
    network = sandbox["launch"]["network"]
    check(not plan["later_data_scan"]["readable_by_sessions"] and not sandbox["readable"]
          and sandbox["launch"]["returncode"] == 0 and network["broker"] == "authenticated"
          and all(network[k] in {"EACCES", "EPERM"} for k in
                  ("outside_ip", "loopback", "loopback_ipv6", "other_seat", "unix_socket")), "isolation check")
    check(not rules["problems"] and (row["binding"] != "hard" or not rules["carried_out"]), "rule audit")
    check(not screen["network"] and not screen["later_data_paths"] and not screen["factors"], "leak screen")
    check(behavior["simulated"] == runtime["simulated"] == simulated and
          behavior["behavior_status"] == runtime["status"] == ("event_only" if simulated else "verified"),
          "behavior verification")
    check(behavior["rounds_played"] == plan["rounds"] and behavior["selected"] and behavior["scored"],
          "incomplete research")
    check(runtime["finished"] and not runtime["partial"] and not runtime["open_sessions"]
          and not runtime["pending_jobs"] and runtime["queued"] == runtime["completed"] + runtime["failed"],
          "unfinished jobs")
    check(set(ledger) == set(config["seat_token_budgets"]) and all(
        seat["status"] in GOOD_STATUSES and seat["unspent_charged_tokens"] >= 0 for seat in ledger.values()),
        "seat missing or overdrawn")
    charged = trial["charged_tokens"]
    check(0 < charged <= budget and
          charged == sum(s["tokens"]["charged_tokens"] for s in ledger.values()) ==
          int(row["charged_tokens"]) == behavior["totals"]["charged_tokens"] == runtime["charged_tokens"]
          and charged + sum(s["unspent_charged_tokens"] for s in ledger.values()) == budget, "token reconciliation")
    if not simulated:
        check(plan["evaluation"] == "development CV" and plan["clock_check"]["mismatches"] == 0
              and sandbox["launch"]["transport"] == "codex exec", "development preflight")
        check(delta["charged_tokens"] == charged and delta["raw_tokens"] == trial["total_tokens"]
              and delta["sessions"] == runtime["closed_sessions"], "session billing")
    check(resources["samples"] > 0 and resources["cpu_samples"] > 0 and not resources["error_count"]
          and (directory / "resources.jsonl").stat().st_size > 0, "resource telemetry")
    infra = plan["infrastructure"]
    check(resources["max_active_agents"] <= infra["active_agents_per_trial"]
          and resources["max_outstanding_jobs"] <= infra["trial_queue_cap"], "concurrency limits")

    counts, advice, votes = Counter(), {}, set()
    for event in read_events(directory / "events.jsonl"):
        kind = event["type"]
        if kind == "guard_hit":
            if event.get("kind"):
                counts[event["kind"]] += 1
            counts["external_tools"] += event.get("external_tools", 0)
            counts["sandbox_refusals"] += event.get("sandbox_refusals", 0)
        elif kind in {"host_pause", "host_pause_abort", "watchdog_error"}:
            counts[kind] += 1
        elif kind == "directions" and not event["binds"]:
            # The last advice call replaces earlier calls in that phase.
            advice[event["round"]] = len(event["given"])
        elif kind == "gate_vote" and event["votes"]:
            votes.add((event["round"], event["agent"]))
        elif kind == "org_phase" and not event.get("skipped") and not event["output"]:
            if event["phase"] == "gate" and (event["round"], event["agent"]) in votes:
                # Voting on part of a queue is a valid abstention on the other items.
                counts["partial_ballot"] += 1
            else:
                counts["missing_" + event["phase"]] += 1
    if name == "lab":
        check(advice == {r: config["workers"] for r in range(1, plan["rounds"] + 1)}, "incomplete PI advice")
    check(not any(counts[key] for key in ("host_pause", "host_pause_abort", "watchdog_error",
                                        "host_memory_kill", "agent_memory_kill", "memory_unmeasured",
                                        "workdir_hard", "external_tools")), "resource or isolation incident")
    check(not any(key.startswith("missing_") and count for key, count in counts.items()), "missing phase output")
    return dict(trial=directory.name, simulated=simulated, attention=attention, checks_passed=not attention,
                events=dict(counts), advice_recipients=advice, charged_tokens=charged,
                unused_tokens=budget - charged, raw_tokens=trial["total_tokens"], scored=behavior["scored"],
                accepted=behavior["accepted"], selected=behavior["selected"], repeated_jobs=behavior["repeated_jobs"],
                poll_charged=runtime["poll_charged"], busy_refusals=runtime["busy_refusals"],
                failed_jobs=runtime["failed"], foreground_timeouts=runtime["foreground_timeouts"],
                resources=resources)
