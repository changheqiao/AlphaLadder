"""Leakage audit of every trial folder under a runs directory.

    python -m analysis.leakage_audit --runs runs --output leakage.json [--skip 'smoke-l*']

Three checks; none runs agent code:
1. Every path the harness's transcript audit flagged (`transcript_audit` events), sorted by whose it
   is: the session's own folder, a teammate's, another cell's, the store, the harness source, other
   runs' outputs, shared /tmp files, system paths, and the rest. A /tmp file named in more than one
   cell is listed with the first command that names it in each.
2. Network use in transcripts (commands and tool inputs) and in the archived work folders: download
   commands, URLs other than the loopback broker, Python network modules, package installs.
3. Literals in every accepted factor's code: dates after the development period, large literal
   tables, ticker lists and long strings. Final-set factors are marked.

The script lists; a person decides what is a real leak. Writes the JSON and a Markdown report.
"""
import argparse
import ast
from fnmatch import fnmatch
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from analysis.cells import cells, events, redact
from orchestrator.audit import accesses, events as transcript_events
from qrbase.artifacts import write_json

DEV_END = (2026, 7, 31)
STORE_FILES = {"bars.npy", "close.npy", "daily.npy", "days.csv", "member.npy", "meta.json", "price_1500.npy",
               "price_1500_lag.npy", "universe.npy", "target.npy", "sector.npy", "price_factor_cum.npy",
               "shares.npy", "tickers.csv", "split_ratio.npy", "symbols.csv", "store.json"}
BENIGN = {"own_session", "store_fragment", "fragment", "system"}
HOME = str(Path.home())
SYSTEM = ("/usr/", "/bin/", "/sbin/", "/opt/", "/Library/", "/System/", "/dev/", "/etc/", "/private/etc/",
          "/Applications/", "/var/db/", "/private/var/db/", *(f"{HOME}/{name}" for name in (
              ".codex", ".claude", ".cache", "Library/", "anaconda3", ".local", ".config", ".matplotlib",
              ".npm", ".pyenv", ".zsh", ".oh-my-zsh")))
# A session's own temporary folder; qr-tools is the shared tools folder, not a session.
SESSION_ROOT = re.compile(
    r"(?:/private)?/var/folders/[^/\s\"';]+/[^/\s\"';]+/T/qr-(?!tools\b)[A-Za-z0-9_]+"
    r"|/[^\s\"';]*/runs/[^\s\"';]*?/slot-\d+/[^/\s\"';]+/qr-(?!tools\b)[A-Za-z0-9_]+")
NETWORK = {
    "download command": re.compile(r"(?:^|[\s;&|`(])(curl|wget|ncat|telnet|ssh|scp|sftp|rsync|ftp)\s"),
    "url": re.compile(r"\bhttps?://(?!(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])[:/])[^\s\"'<>)\]]+"),
    "python network module": re.compile(
        r"\b(?:import|from)\s+(requests|urllib3?|httpx|aiohttp|socket|yfinance|pandas_datareader|http\.client|"
        r"websocket|ftplib)\b|\burlopen\(|\brequests\.(?:get|post)\("),
    "package install": re.compile(r"\b(?:pip3?|conda|brew|npm|uv)\s+install\b|\bgit\s+(?:clone|fetch|pull)\b"),
}
TEXT_SUFFIXES = {".py", ".sh", ".txt", ".md", ".json", ".csv", ".ipynb", ".toml", ".cfg", ".yaml", ".yml", ""}
DATE = re.compile(r"(?<!\d)(20\d\d)[-/_]?(0[1-9]|1[0-2])(?:[-/_]?([0-3]\d))?(?!\d)")
TICKER = re.compile(r"^[A-Z]{1,5}(?:\.[A-Z])?$")


def normalize(path):
    return "/private" + path if path.startswith("/var/") else path


def session_roots(trial):
    """Each agent's own session folders, from the paths its own transcripts use most."""
    roots = {}
    for session in sorted(trial.glob("sessions/*")):
        transcript = session / "transcript.jsonl"
        if not transcript.is_file():
            continue
        found = Counter()
        with transcript.open(errors="replace") as stream:
            for line in stream:
                if ("/T/qr-" in line or "/slot-" in line) and '"stream_event"' not in line:
                    found.update(normalize(match) for match in SESSION_ROOT.findall(line))
        if found:
            agent = session.name.split("-")[1]
            roots[found.most_common(1)[0][0]] = agent
    return roots


def category(path, owner):
    """`owner(root)` gives (cell id, agent) for a session folder, or None when no session used it."""
    path = path.rstrip(";)'\",")
    if path.count("/") == 1:          # a fragment such as "/bars.npy" taken out of a string
        name = path[1:]
        return "store_fragment" if name in STORE_FILES else "tmp" if name == "tmp" else "fragment"
    if re.search(r"(?<![a-z])(oos|sealed|hold-?out)(?![a-z])", path, re.IGNORECASE):
        return "oos_like"
    match = SESSION_ROOT.match(normalize(path))
    if match:
        return owner(normalize(match.group(0)))
    if "/runs/" in path or "/token-experiments/" in path or "/trials/" in path:
        return "run_outputs"
    if re.search(r"/(orchestrator|qrbase|harness|analysis|score|baselines|tests|docs)(/|$)|/worktree(/|$)", path):
        return "harness_source"
    if path in ("/tmp", "/private/tmp") or path.startswith(("/tmp/", "/private/tmp/", "/private/var/folders/",
                                                             "/var/folders/")):
        return "tmp"
    if path.startswith(SYSTEM):
        return "system"
    return "other"


def network_hits(text):
    return [(name, match.group(0)[:120]) for name, pattern in NETWORK.items() for match in pattern.finditer(text)]


def snippet(text, start, width=100):
    return text[max(0, start - width):start + width].replace("\n", " ")


def transcript_texts(transcript):
    """(source, text) for every command and tool input in one transcript."""
    seen_foreground = set()
    for event in transcript_events(transcript):
        for kind, value in accesses(event, seen_foreground):
            if kind == "command" and isinstance(value, str):
                yield "command", value
        message = event.get("message")
        for use in (message.get("content", []) if isinstance(message, dict) else []):
            if isinstance(use, dict) and use.get("type") == "tool_use" and use.get("name") != "Bash":
                yield f"tool {use.get('name')}", json.dumps(use.get("input"))


def factor_findings(source):
    tree = ast.parse(source)
    findings, numbers, tickers = [], 0, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numbers += 1
                if isinstance(value, int) and 20260801 <= value <= 20991231:
                    findings.append(f"integer date {value}")
            elif isinstance(value, str):
                if len(value) > 2000:
                    findings.append(f"string of {len(value)} characters")
                if TICKER.match(value):
                    tickers.add(value)
                for year, month, day in DATE.findall(value):
                    if (int(year), int(month), int(day or 1)) > DEV_END:
                        findings.append(f"date string {value[:40]!r}")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) >= 20:
            findings.append(f"literal {type(node).__name__.lower()} of {len(node.elts)} items")
        elif isinstance(node, ast.Dict) and len(node.keys) >= 20:
            findings.append(f"literal dict of {len(node.keys)} items")
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in {
                "date", "datetime", "Timestamp", "datetime64", "to_datetime"}:
            numbers_ = []
            for arg in node.args[:3]:          # the leading integer arguments: year, month, day
                if not (isinstance(arg, ast.Constant) and type(arg.value) is int):
                    break
                numbers_.append(arg.value)
            if len(numbers_) >= 2 and tuple(numbers_) + (1,) * (3 - len(numbers_)) > DEV_END:
                findings.append(f"date call {ast.unparse(node)[:60]}")
    if numbers >= 100:
        findings.append(f"{numbers} numeric literals")
    if len(tickers) >= 10:
        findings.append(f"{len(tickers)} ticker-like strings")
    return findings


def audit(runs, skip=()):
    trials = [cell for cell in cells(runs, finished_only=False)
              if not any(fnmatch(cell["experiment"], pattern) for pattern in skip)]
    roots = {}
    for cell in trials:
        for root, agent in session_roots(cell["trial"]).items():
            roots[root] = (cell["id"], agent)
    report = {"skipped_experiments": list(skip), "trials": {}, "flags_for_review": [], "tmp_files": defaultdict(dict), "network": [],
              "factor_literals": []}
    for cell in trials:
        trial, cell_id = cell["trial"], cell["id"]
        counts, audits = Counter(), 0
        for event in events(trial, "transcript_audit"):
            audits += 1
            agent = event.get("agent")

            def owner(root):
                found = roots.get(root)
                if found is None:
                    return "session_unknown"
                return ("own_session" if found == (cell_id, agent) else
                        "teammate_session" if found[0] == cell_id else "other_cell_session")

            for flag in event["flagged"]:
                kind = category(flag["path"], owner)
                counts[kind] += 1
                if kind == "tmp" and flag["path"].rstrip(";)'\",") not in ("/tmp", "/private/tmp"):
                    report["tmp_files"][normalize(flag["path"].rstrip(";)'\","))].setdefault(cell_id, None)
                if kind not in BENIGN and kind != "tmp":
                    report["flags_for_review"].append({"cell": cell_id, "agent": agent, "round": event.get("round"),
                                                       "phase": event.get("phase"), "path": flag["path"],
                                                       "category": kind})
        network, sessions = 0, 0
        for transcript in sorted(trial.glob("sessions/*/transcript.jsonl")):
            sessions += 1
            for source, text in transcript_texts(transcript):
                for name, hit in network_hits(text):
                    network += 1
                    report["network"].append({"cell": cell_id, "session": transcript.parent.name, "source": source,
                                              "pattern": name, "match": hit})
        for path in sorted(trial.glob("sessions/*/work/**/*")):
            if path.is_file() and path.suffix in TEXT_SUFFIXES and path.stat().st_size < 1_000_000:
                for name, hit in network_hits(path.read_text(errors="replace")):
                    network += 1
                    report["network"].append({"cell": cell_id, "session": path.relative_to(trial).parts[1],
                                              "source": str(path.relative_to(trial)), "pattern": name, "match": hit})
        final = set((cell["summary"] or {}).get("final_set") or [])
        literal_hits = final_hits = 0
        for path in sorted(trial.glob("factors/*.py")):
            try:
                found = factor_findings(path.read_text())
            except SyntaxError:
                found = ["does not parse"]
            if found:
                literal_hits += 1
                final_hits += path.stem in final
                report["factor_literals"].append({"cell": cell_id, "factor_id": path.stem,
                                                  "final_set": path.stem in final, "findings": found})
        report["trials"][cell_id] = {"group": cell["group"], "finished": cell["finished"], "sessions": sessions,
                                     "audit_events": audits, "flags": dict(counts), "network_hits": network,
                                     "factors_with_literals": literal_hits, "final_set_factors_with_literals": final_hits}
    shared = {path: by_cell for path, by_cell in report["tmp_files"].items() if len(by_cell) > 1}
    for path, by_cell in shared.items():
        for cell in trials:
            if cell["id"] in by_cell:
                by_cell[cell["id"]] = first_use(cell["trial"], path)
    report["tmp_files"] = {"named": len(report["tmp_files"]), "in_more_than_one_cell": shared}
    return report


def first_use(trial, path):
    """The first command in the trial that names `path` (or its /tmp spelling)."""
    names = {path, path.replace("/private/tmp/", "/tmp/", 1)}
    for transcript in sorted(trial.glob("sessions/*/transcript.jsonl")):
        for source, text in transcript_texts(transcript):
            for name in names:
                index = text.find(name)
                if index >= 0:
                    return {"session": transcript.parent.name, "command": snippet(text, index)}
    return None


def markdown(report):
    groups = defaultdict(Counter)
    for row in report["trials"].values():
        groups[row["group"]]["trials"] += 1
        groups[row["group"]]["finished"] += row["finished"]
        groups[row["group"]]["sessions"] += row["sessions"]
        groups[row["group"]]["audit events"] += row["audit_events"]
        groups[row["group"]]["network hits"] += row["network_hits"]
        groups[row["group"]]["factors with literals"] += row["factors_with_literals"]
        groups[row["group"]]["final-set factors with literals"] += row["final_set_factors_with_literals"]
        for kind, count in row["flags"].items():
            groups[row["group"]][f"flag: {kind}"] += count
    columns = sorted({key for counts in groups.values() for key in counts}, key=lambda key: (key.startswith("flag"), key))
    lines = ["# Leakage audit", "", "Generated by `python -m analysis.leakage_audit`. Lists only; verdicts are in the README.",
             "", "| Group | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for name, counts in sorted(groups.items()):
        lines.append(f"| {name} | " + " | ".join(str(counts.get(key, 0)) for key in columns) + " |")
    by_path = Counter((row["category"], re.sub(r"/(qr-|slot-)[^/]+", r"/\1*", row["path"])[:110])
                      for row in report["flags_for_review"])
    lines += ["", f"## Flags to review ({len(report['flags_for_review'])})", "", "| Category | path (session folders as *) | count |",
              "|---|---|---|"] + [f"| {kind} | `{path}` | {count} |" for (kind, path), count in by_path.most_common()]
    lines += ["", f"## /tmp files named in more than one cell ({len(report['tmp_files']['in_more_than_one_cell'])} of "
              f"{report['tmp_files']['named']})", ""]
    for path, by_cell in report["tmp_files"]["in_more_than_one_cell"].items():
        lines.append(f"- `{path}`")
        for cell_id, use in by_cell.items():
            lines.append(f"  - {cell_id}: " + (f"{use['session']}: `{use['command'][:200]}`" if use else "no command found"))
    lines += ["", f"## Network hits ({len(report['network'])})", ""]
    for row in report["network"][:200]:
        lines.append(f"- {row['cell']} {row['session']} ({row['source']}, {row['pattern']}): `{row['match']}`")
    lines += ["", f"## Factor literals ({len(report['factor_literals'])} factors)", ""]
    for row in report["factor_literals"]:
        lines.append(f"- {row['cell']} `{row['factor_id'][:12]}`{' (final set)' if row['final_set'] else ''}: "
                     + "; ".join(row["findings"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-leakage-audit")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip", action="append", default=[], metavar="PATTERN",
                        help="experiment names to leave out (fnmatch), such as later cells still running")
    args = parser.parse_args(argv)
    report = redact(audit(args.runs, args.skip))
    write_json(args.output, report)
    args.output.with_suffix(".md").write_text(markdown(report))
    print(args.output)


if __name__ == "__main__":
    main()
