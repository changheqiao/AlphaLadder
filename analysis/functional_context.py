"""Audit role context on a completed Functional run without invoking any archived code.

    python -m analysis.functional_context --trial TRIAL --out DIR [--baseline V2_TRIAL]

Only export counters and structural labels. Launch character counts measure the exact
prompt, including the appended brief. Request charges describe *whole replies* with
specific observed actions, never hidden reasoning or an estimate of avoidable cost.
"""
import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
import re
import sys

from analysis import agent_behavior, functional_behavior as behavior
from analysis.behavior_feedback import verified_entries
from analysis.private_reuse import audit_trial
from orchestrator.events import read_events
from qrbase.artifacts import write_json
from research_runtime.private_reuse import _kind


# Match only specific observable work. An unclassified script can be valuable research.
PRIMARY = {
    "lead": r"qr-direct\b",
    "idea": r"qr-handover\b|\b(?:dayview|sample_days|panel|target|minutes|today)\s*\(",
    "support": r"qr-toolbox\s+(?:claim|publish|decline)\b",
    "code": r"qr-(?:submit|quick|handover)\b|def\s+factor\s*\(",
    "test": r"qr-(?:handover|evaluate)\b",
    "validation": r"qr-(?:vote|evaluate)\b",
}
BUCKETS = ("primary", "helper_signal", "mixed", "unclassified")
ACTION_COUNTS = tuple(f"{group}_{unit}" for group in BUCKETS for unit in ("requests", "charged"))
LAUNCH = ("prompt_chars", "brief_chars", "instructions_chars")
EXTRA = ("first_input_tokens", "context_reads", "source_reads", "read_chars",
         "duplicate_helpers", "repeated_chars", "import_edges")
COUNTS = (*behavior.COUNT, *LAUNCH, *EXTRA, "requests", *ACTION_COUNTS, "ideas", "tested", "votes")
DELIVERY = ("items", "test", "test_fail", "gate", "validation", "reject", "stopped", "back")
FEEDBACK_COUNTS = tuple(f"{k}_{suffix}" for k in DELIVERY for suffix in ("eligible", "shown")) + (
    "test_with_note", "test_fail_with_note", "validation_with_reason", "reject_with_reason",
    "stopped_with_reason", "back_with_note", "items_cited")
EVIDENCE = dict(items="shown", test="with_note", test_fail="with_note", gate="shown",
                validation="with_reason", reject="with_reason", stopped="with_reason", back="with_note")
MATCH = ("template", "seed", "binding", "budget_policy", "cached_input_weight",
         "rounds_planned", "simulated", "adapter", "model_id", "data_id", "researcher_model", "lead_model")
MEASURES = {
    "launch": "Unicode characters in prompt.txt after matching brief.json. Instructions include the separator. "
              "First input tokens are actual metered input, including any extra runtime context.",
    "actions": "Whole responses grouped by observable work. Helper signals require writing a named rank, "
               "residual, weighted mean or rolling function. Mixed includes a primary action too. "
               "No inference of intent, waste or savings.",
    "reuse": "Distinct new copies of equal function ASTs in seat snapshots, excluding factor files. "
             "Incomplete scans leave counts unset.",
    "feedback": "First verified launch of the next round for the original recipient. Test and return notes "
                "must be nonempty. Validation and stop reasons must exactly match logged evidence. A gate "
                "status alone does not establish delivery of a vote or reason. Citations are self-reported.",
    "feedback_rates": {group: group + "_" + metric + " / " + group + "_eligible"
                       for group, metric in EVIDENCE.items()},
}


def _ratio(value, count):
    return value / count if value is not None and count else None


def _safe_events(trial):
    paths = ("sessions", "trial.json", "events.jsonl", "agent_ledger.json", "selection.json")
    if any((trial / p).is_symlink() for p in paths):
        raise ValueError("Expected local trial artifacts")
    events = list(read_events(trial / "events.jsonl"))
    if not any(e["type"] == "trial_finished" for e in events):
        raise ValueError("Expected a finished trial")
    for event in events:
        if event["type"] != "session_ended":
            continue
        name = event["session"]
        base = trial / "sessions" / name
        files = ("prompt.txt", "brief.json", "transcript.jsonl", "token-usage.jsonl",
                 "rollout.jsonl", "rollout.jsonl.zst")
        if (not re.fullmatch(r"[\w-]+", name) or base.is_symlink()
                or any((base / file).is_symlink() for file in files)
                or ("transcript" in event and Path(event["transcript"]).parent.name != name)):
            raise ValueError("Unsafe session artifact or inconsistent transcript")
    return events


def _launch(trial, session, dispatch):
    base = trial / "sessions" / session["session"]
    try:
        prompt = (base / "prompt.txt").read_text()
        brief = json.loads((base / "brief.json").read_text())
        encoded = prompt.rstrip().rsplit("\n\n", 1)[-1]
        if (json.loads(encoded) != brief or brief["org"]["seat"] != session["role"]
                or brief["round"]["number"] != session["research_round"]
                or (dispatch and (dispatch["prompt_chars"] != len(prompt)
                                  or dispatch["brief_chars"] != len(encoded)))):
            raise ValueError
        sizes = {}
        # Only scheduler-owned field names. Nested IDs and free text never become CSV labels.
        for key, value in brief.items():
            for field, part in (value.items() if key == "org" else [(key, value)]):
                name = "org." + field if key == "org" else field
                sizes[name] = len(json.dumps(part, ensure_ascii=False))
        sizes["__json__"] = len(encoded) - sum(sizes.values())
        if sizes["__json__"] < 0:
            raise ValueError
        return (dict(prompt_status="verified", prompt_chars=len(prompt), brief_chars=len(encoded),
                     instructions_chars=len(prompt) - len(encoded)), sizes, brief["org"])
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        status = "missing" if isinstance(exc, OSError) else "inconsistent"
        return dict(prompt_status=status, **dict.fromkeys(LAUNCH)), {}, None


def _classify(role, calls, request):
    text = "\n".join(command for _, command in calls)
    helper = bool(request["script_edits"] or "<<" in text or "apply_patch" in text) and any(
        _kind(name) != "other" for name in re.findall(r"(?m)^\+?\s*def\s+(\w+)\s*\(", text))
    primary = (re.search(PRIMARY[role], text) is not None or
               role == "code" and (request["quick"] or request["submit"]) or
               role in {"validation", "test"} and request["evaluate"])
    if role == "support":
        primary, helper = primary or helper or request["script_edits"], False
    if helper:
        return "mixed" if primary else "helper_signal"
    return "primary" if primary else "unclassified"


def _actions(trial, session, batch):
    if not batch:
        return dict.fromkeys(("first_input_tokens", *ACTION_COUNTS))
    rollout = trial / "sessions" / session["session"] / "rollout.jsonl"
    if not rollout.exists():
        rollout = rollout.with_suffix(".jsonl.zst")
    counts = dict.fromkeys(ACTION_COUNTS, 0)
    for request, (line, _, calls) in zip(batch, islice(behavior.tool_windows(rollout), len(batch)), strict=True):
        if line != request["usage_line"]:
            raise ValueError("Request evidence changed during audit")
        bucket = _classify(session["role"], calls, request)
        counts[bucket + "_requests"] += 1
        counts[bucket + "_charged"] += request["charged_tokens"]
    return dict(first_input_tokens=batch[0]["input_tokens"], **counts)


def _session_rows(trial, events, tables):
    snapshots = {s["session"]: s for s in audit_trial(trial)["sessions"]}
    requests, reads, dispatch = defaultdict(list), defaultdict(list), {}
    for request in tables["requests"]:
        requests[request["session"]].append(request)
    for event in events:
        if event["type"] == "context_read":
            reads[event["session"]].append(event)
        elif event["type"] == "context_dispatch":
            if event["session"] in dispatch:
                raise ValueError("Duplicate context dispatch")
            dispatch[event["session"]] = event
    if (reads.keys() | dispatch.keys()) - snapshots.keys():
        raise ValueError("Context evidence refers to an unknown session")
    rows, fields, briefs = [], [], {}
    for session in tables["sessions"]:
        name = session["session"]
        role = "support" if session["phase"] == "support" else session["role"]
        for event in reads[name] + ([dispatch[name]] if name in dispatch else []):
            if any(event[k] != session[k] for k in ("agent", "round", "phase")) or event.get("role", role) != role:
                raise ValueError("Context event assigned to wrong session")
        if any(not session["start_seq"] < r["seq"] < session["end_seq"] or
               type(r["source"]) is not bool or type(r["chars"]) is not int or r["chars"] < 0
               for r in reads[name]):
            raise ValueError("Invalid on-demand context evidence")
        launch, sizes, org = _launch(trial, session, dispatch.get(name))
        briefs[name] = org
        identity = dict(session=name, agent=session["agent"], research_round=session["research_round"], role=role)
        fields.extend(dict(**identity, field=k, chars=n) for k, n in sizes.items())
        row = dict(**identity, phase=session["phase"], peak_context=session.get("peak_context"), **launch)
        row.update({k: session.get(k) for k in COUNTS if k not in row})
        if name in dispatch or reads[name]:
            row.update(context_reads=len(reads[name]), source_reads=sum(int(e["source"]) for e in reads[name]),
                       read_chars=sum(e["chars"] for e in reads[name]))
        snap = snapshots[name]
        if not (snap["skipped"] or snap["truncated"]):
            row.update(duplicate_helpers=sum(d["new_copies"] for d in snap["duplicates"]),
                       repeated_chars=snap["repeated_chars"], import_edges=sum(i["count"] for i in snap["imports"]))
        row.update(_actions(trial, row, requests[name]))
        rows.append(row)
    return rows, fields, briefs


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def _feedback(trial, events, tables, briefs, rounds):
    """Count eligible evidence once per original owner at their next round's first launch."""
    first, owners, stops, votes = {}, {}, {}, {}
    items, backs, cited = defaultdict(set), defaultdict(set), defaultdict(set)
    for s in sorted(tables["sessions"], key=lambda r: r["start_seq"]):
        if s["phase"] == "research":
            first.setdefault((s["research_round"], s["agent"]), s)
    for e in events:
        if e["type"] == "handover":
            if e["kind"] == "ideas":
                for item in e["items"]:
                    key = (e["round"] + 1, e["agent"])
                    if item in owners:
                        raise ValueError("Ambiguous idea owner")
                    owners[item] = key
                    items[key].add(item)
                for refs in e.get("feedback_refs", {}).values():
                    cited[e["round"], e["agent"]].update(refs)
            elif e["kind"] == "stopped":
                stops.update({item: (e["seq"], row["reason"]) for item, row in e["stopped"].items()})
            elif e["kind"] == "back":
                for item, recipient in e["back"].items():
                    backs[e["round"] + 1, recipient].add(item)
        elif e["type"] == "gate_vote":
            votes[e["seq"]] = e
    outcomes = defaultdict(list)
    for factor in tables["factors"]:
        if factor["idea"] in owners:
            outcomes[owners[factor["idea"]]].append(factor)

    rows = []
    for key in sorted(items.keys() | backs.keys()):
        number, agent = key
        session = first.get(key)
        org = briefs.get(session["session"]) if session else None
        status = ("final_round" if number > rounds else "no_next_session" if not session else
                  "unverified" if org is None else "verified")
        entries = []
        if status == "verified" and items[key]:
            try:
                entries = verified_entries(trial, session, events, tables["factors"])
            except ValueError:
                status = "unverified"
        shown = {r["item"]: r for r in entries if r["item"] in items[key]}
        evidence = {f["factor_id"]: f for entry in shown.values() for f in entry["factors"]}
        returns = {(r.get("factor_id") or r.get("item")): r for r in (org or {}).get("inbox", [])
                   if "sent_back_by" in r}
        counts = Counter(items_eligible=len(items[key]), items_shown=len(shown),
                         items_cited=len(items[key] & cited[key]), back_eligible=len(backs[key]))
        for item in backs[key] & returns.keys():
            counts["back_shown"] += 1
            counts["back_with_note"] += _has_text(returns[item].get("note"))
        for item in items[key] & stops.keys():
            seq, reason = stops[item]
            stopped = shown.get(item, {}).get("stopped") or {}
            counts["stopped_eligible"] += 1
            if stopped and session and seq < session["start_seq"]:
                counts["stopped_shown"] += 1
                counts["stopped_with_reason"] += _has_text(reason) and stopped.get("reason") == reason
        for f in outcomes[key]:
            fid = f["factor_id"]
            feedback = evidence.get(fid, {})
            # V2's gate state is a decision, not necessarily an individual validator's vote.
            if f["gate_result"] in {"approved", "rejected"}:
                counts["gate_eligible"] += 1
                counts["gate_shown"] += feedback.get("gate") in {"joined", "rejected"}
            if f["test"]:
                stages = [r for r in feedback.get("stages", []) if r["stage"] == "test"]
                for group in ("test", "test_fail") if f["test"] == "fail" else ("test",):
                    counts[group + "_eligible"] += 1
                    if stages:
                        counts[group + "_shown"] += 1
                        counts[group + "_with_note"] += _has_text(stages[-1].get("note"))
            if f["vote"]:
                validation = feedback.get("validation") or {}
                reason = votes[f["vote_seq"]].get("reasons", {}).get(fid)
                for group in ("validation", "reject") if f["vote"] == "reject" else ("validation",):
                    counts[group + "_eligible"] += 1
                    if session and f["vote_seq"] < session["start_seq"] and validation.get("vote") == f["vote"]:
                        counts[group + "_shown"] += 1
                        counts[group + "_with_reason"] += _has_text(reason) and reason == validation.get("reason")
        rows.append(dict(agent=agent, source_round=number - 1, next_round=number, status=status,
                         **{k: counts[k] if status == "verified" or k.endswith("_eligible") or k == "items_cited"
                            else None for k in FEEDBACK_COUNTS}))
    return rows


def _aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        counts = {k: sum(r[k] for r in group) if all(r[k] is not None for r in group) else None for k in COUNTS}
        yield dict(zip(keys, key), sessions=len(group), verified_prompts=sum(
            r["prompt_status"] == "verified" for r in group), **counts,
            mean_prompt_chars=_ratio(counts["prompt_chars"], len(group)),
            mean_first_input_tokens=_ratio(counts["first_input_tokens"], len(group)),
            **{k + "_share": _ratio(counts[k + "_charged"], counts["charged_tokens"]) for k in BUCKETS},
            peak_context=max((r["peak_context"] for r in group if r["peak_context"] is not None), default=None))


def _audit(trial):
    events = _safe_events(trial)
    meta = {}
    tables = behavior.report(trial, meta)
    if meta["template"] != "functional":
        raise ValueError("This audit is for Functional trials")
    if meta["adapter"] == "Rehearsal":
        meta["simulated"] = True
    rows, fields, briefs = _session_rows(trial, events, tables)
    feedback = _feedback(trial, events, tables, briefs, meta["rounds_played"])
    actual = json.loads((trial / "trial.json").read_text())
    summary = {key: meta[key] if key in meta else actual.get(key) for key in MATCH}
    summary.update({k: meta[k] for k in ("team_token_budget", "rounds_played", "unspent", "behavior_status",
                                        "scored", "selected")})
    charged = meta["totals"]["charged_tokens"]
    roles = list(_aggregate(rows, ("role",)))
    verified = [r for r in feedback if r["status"] == "verified"]
    evidence = Counter({k: sum(r[k] for r in verified) for k in FEEDBACK_COUNTS})
    summary.update(schema_version=1, measures=MEASURES, charged_tokens=charged, roles=roles,
                   budget_share=_ratio(charged, meta["team_token_budget"]),
                   charged_per_scored=_ratio(charged, meta["scored"]) if not meta["simulated"] else None,
                   charged_per_selected=_ratio(charged, meta["selected"]) if not meta["simulated"] else None,
                   feedback_status=dict(Counter(r["status"] for r in feedback)),
                   feedback_verified=dict(evidence) if verified else None,
                   feedback_rates={group: _ratio(evidence[group + "_" + metric], evidence[group + "_eligible"])
                                   for group, metric in EVIDENCE.items()},
                   feedback_unverified={k: sum(r[k] for r in feedback if r["status"] in
                                               ("no_next_session", "unverified"))
                                        for k in FEEDBACK_COUNTS if k.endswith("_eligible")})
    return summary, dict(sessions=rows, roles=roles, brief_fields=fields, feedback=feedback,
                         seat_rounds=list(_aggregate(rows, ("research_round", "agent", "role"))))


def _write(out, summary, tables):
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        path = out / (key + ".csv")
        if path.is_symlink():
            raise ValueError("Unexpected output symlink")
        if rows:
            agent_behavior.write(path, rows)
        else:
            path.write_text("")
    write_json(out / "summary.json", summary)


def _difference(current, previous, keys):
    return {k: current[k] - previous[k] if None not in (current[k], previous[k]) else None for k in keys}


def report(trial: Path, out: Path, *, baseline: Path | None = None) -> dict:
    """Optionally compare paired trials. Surface cap differences, e.g. residual retry budgets."""
    summary, tables = _audit(Path(trial))
    if baseline is not None:
        reference, reference_tables = _audit(Path(baseline))
        differing = [key for key in MATCH if summary[key] != reference[key]]
        if differing:
            raise ValueError("Unmatched trial settings: " + ", ".join(differing))
        delta = _difference(summary, reference, ("team_token_budget", "charged_tokens", "budget_share",
                                                "scored", "selected", "charged_per_scored", "charged_per_selected"))
        delta["feedback_rates"] = _difference(summary["feedback_rates"], reference["feedback_rates"], EVIDENCE)
        prior = {r["role"]: r for r in reference["roles"]}
        keys = ("sessions", "charged_tokens", "mean_prompt_chars", "mean_first_input_tokens",
                "peak_context", "duplicate_helpers", "repeated_chars", *(k + "_share" for k in BUCKETS))
        delta["roles"] = [dict(role=r["role"], **_difference(r, prior[r["role"]], keys))
                          for r in summary["roles"] if r["role"] in prior]
        warnings = []
        if delta["team_token_budget"]:
            warnings.append(f"Trial budgets differ ({summary['team_token_budget']:,} vs "
                            f"{reference['team_token_budget']:,}). Costs use actual trial charges only. "
                            "Earlier failed attempts are excluded.")
        if any(s["feedback_unverified"]["items_eligible"] for s in (summary, reference)):
            warnings.append("Some items lack a verified next prompt. Coverage rates exclude those items.")
        summary.update(baseline=reference, delta=delta, comparison_warnings=warnings)
        _write(Path(out) / "baseline", reference, reference_tables)
    _write(Path(out), summary, tables)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args(argv)
    summary = report(args.trial, args.out, baseline=args.baseline)
    for warning in summary.get("comparison_warnings", []):
        print(warning, file=sys.stderr)


if __name__ == "__main__":
    main()
