"""Trial folders under a runs directory, labelled by experiment group, design and size."""
import json
from pathlib import Path
import re

# Sweeps put one experiment per folder; the E3 parallel dispatcher put each cell in its own
# experiment under <run>/artifacts/token-experiments. Pilot cells that finished after a restart
# are under recovered-trials.
TRIAL_GLOBS = ("token-experiments/*/trials/*", "token-experiments/*/recovered-trials/*",
               "*/artifacts/token-experiments/*/trials/*")
DESIGNS = {"isolated": "L0", "shared_library": "L1", "shared_board": "L2", "shared_ledger": "L3",
           "review_team": "L4", "lead_team": "L5", "lead_team_v2": "L5v2", "shared_ledger_reading": "L3R"}
# Committed outputs name no home folder, temporary folder or assistant scratch folder.
PRIVATE = ((re.compile(r"/private/tmp/claude-\d+/[^/\s\"']+/[^/\s\"']+/scratchpad"), "<claude-scratchpad>"),
           (re.compile(r"(?:/private)?/var/folders/[^/\s\"']+/[^/\s\"']+/T(?=/|\b)"), "$TMPDIR"),
           (re.compile(re.escape(str(Path.home()))), "~"))


def redact(value):
    if isinstance(value, str):
        for pattern, replacement in PRIVATE:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {redact(key): redact(item) for key, item in value.items()}
    return value


def trial_dirs(runs):
    """Every trial folder under `runs`, finished or not, each once."""
    seen = set()
    for pattern in TRIAL_GLOBS:
        for path in sorted(Path(runs).glob(pattern)):
            if path.is_dir() and path.resolve() not in seen:
                seen.add(path.resolve())
                yield path


def group(experiment):
    if experiment.startswith("e1-"):
        return "E1"
    if experiment.startswith("gpt62-sol-b1800000-"):
        return "pilot"
    if experiment.startswith("e3-gpt62-sol-team"):
        return "E3-v2"
    if "smoke" in experiment:
        return "smoke"
    if experiment.startswith("e3-partitioned-l0-l2-20261126-footprint") or re.match(
            r"n\d\d-(isolated|shared_)", experiment):
        return "E3"
    return "other"


def design(trial, summary=None):
    visibility = ((summary or {}).get("collaboration") or {}).get("visibility")
    if visibility is None:
        visibility = next((key for key in DESIGNS if key in Path(trial).name), None)
    return DESIGNS.get(visibility)


def cells(runs, *, finished_only=True):
    """One record per trial folder; `finished` means the trial wrote its summary."""
    for trial in trial_dirs(runs):
        path = trial / "summary.json"
        if finished_only and not path.is_file():
            continue
        summary = json.loads(path.read_text()) if path.is_file() else None
        experiment = trial.parent.parent.name
        yield {"id": f"{experiment}/{trial.name}", "trial": trial, "experiment": experiment,
               "group": group(experiment), "finished": summary is not None, "summary": summary,
               "model": (summary or {}).get("researcher_model"), "n": (summary or {}).get("n"),
               "seed": (summary or {}).get("seed"), "design": design(trial, summary)}


def events(trial, *types):
    """The trial's events of the given types (all when none are given)."""
    path = Path(trial) / "events.jsonl"
    if not path.is_file():
        return
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if not types or event.get("type") in types:
                yield event


def daily_pnl(summary):
    """Development CV PnL by session, for the sessions the CV scored."""
    return {day["date"]: day["pnl_bps"] for day in summary["cv"]["daily"]
            if day.get("scored", True) and day.get("pnl_bps") is not None}
