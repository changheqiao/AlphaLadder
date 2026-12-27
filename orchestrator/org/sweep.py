"""Run organization templates with a model in every seat: templates x bindings x seeds, one cell each.

    python -m orchestrator.org.sweep --data DEV --output RUNS --name NAME --provider claude --model MODEL \
        --templates flat pods red_team --seeds 1605851573 --token-budget 7200000 --rounds 4 --cached-weight 0.1

A cell is one team: a template, a binding and a seed, named `pods-hard-s1605851573`. The cells of
an experiment run one after another in an order shuffled by the experiment's name, so that time of
day, quota and machine load do not line up with a template or a binding. A template under which
hard binding has nothing to refuse (flat, lab) is the same run under both bindings and gets one
cell a seed. Split work across machines by seed, never by template.

The team total is `--token-budget` times the number of workers, including management costs.
Use --shared-runtime for foreground waits and batch scoring, or --budget-policy adaptive for
the same tools with dynamic round budgets. Staged teams use --budget-policy rolling.
With `--roll-until-spent` extra complete rounds can use the same pool.

Everything a paid sweep of `orchestrator.token_sweep` has is kept: the factor sandbox and the
session sandbox, the read guard, the spend cap, the disk check, the pause and rerun after an
infrastructure failure, `registry.csv`, and the manifest of every finished cell for scoring later.
Added here, before the first cell:

- every arm is checked against its budget (a round each worker can spend, a phase each manager
  can spend), so a plan that cannot run is refused before it costs anything;
- the machine is searched for data of days after the development period (a sealed store, a
  folder of sealed-window scores). Anything found where a session could read it stops the sweep;
- the read guard's probe always runs, and the checkout's documents, tests and organization
  code (the study's design and hypotheses, and that actions outside a template are counted)
  are denied to every session with the run outputs and `.git`.

After each cell the rule checker's report (`org-check.json`) and a screen for network use and for
late dates in factor code (`leak-screen.json`) are written into the trial folder and counted in
the registry. The screen lists; a person decides what is a leak.

`--check-only` runs every check and prints the plan without starting a cell. `--rehearse` runs
the whole sweep with scripted seats in place of models, through the real tool scripts and the
HTTP broker, at no cost: with `--data fixture` it takes minutes.
"""
import argparse
import csv
from importlib.resources import files
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from dataclasses import replace
from tempfile import TemporaryDirectory

from analysis.pool_diagnostic import POOL_CAP
from orchestrator import read_guard, token_sweep as ts
from orchestrator.adapter import DispatchError, FakeAdapter, claude_sandbox, environment
from orchestrator.cli import check_development, load_engine
from orchestrator.claude_exec import MeteredClaudeAdapter
from orchestrator.claude_session import PRICES
from orchestrator.org.codex import OfflineCodex, PipedScriptedOrg
from orchestrator.directions import DIVISIONS
from orchestrator.org import adaptive, broker as org_broker, checker, prompts, rolling, template as templates
from orchestrator.org.rules import BINDINGS, Rules
from orchestrator.org.scheduler import MANAGER_MIN_TOKENS, MANAGER_SESSIONS_PER_PHASE, OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import SELECTIONS, Trial
from orchestrator.settings import Settings
from qrbase import egress
from qrbase.sandbox import session_profile_sha256
from orchestrator.token_sweep import GIB, INFRASTRUCTURE_FAILURES, INFRASTRUCTURE_RERUNS, PROJECT, PROTOCOL_SEEDS
from qrbase.artifacts import json_bytes, write_json
from qrbase.data import DEV_LAST

PROTOCOL = "org-templates-v1"
# Folders of the checkout no session may read, with the run outputs, `docs/experiments` and `.git`
# of every design: the study's own design and hypotheses, results of earlier work, and the code
# and tests of the organization machinery, which say that actions outside a template are counted.
# A session's tools import `orchestrator.tools` and `qrbase` only (tested under the sandbox).
HIDDEN_IN_CHECKOUT = ("docs", "notebooks", "tests", "paper", "oos-results", "orchestrator/org")
# The search for data of later days: how deep below each place it looks, and folders it leaves out.
SCAN_DEPTH = 5
SCAN_SKIP = {"Library", "Applications", "Pictures", "Music", "Movies", "node_modules", "site-packages", "__pycache__"}
SEALED_SCORES = "oos-results"
REGISTRY_FIELDS = [
    "experiment", "trial", "template", "binding", "seed", "template_sha256", "variation_id", "settings_id",
    "model", "reasoning_effort", "transport", "rounds", "token_budget_per_worker", "team_token_budget",
    "cached_input_weight", "session_token_cap", "prompt_sha256", "status", "total_tokens", "charged_tokens",
    "dev_cv_pnl_bps", "dev_cv_se_bps", "baseline_cv_pnl_bps", "final_set_factors", "actions", "outside_actions",
    "carried_out", "refused", "rule_breaking_share", "checker_problems", "network_hits", "later_data_paths",
    "factors_to_review", "manifest_sha256", "infrastructure_id", "busy_refusals", "guard_kills", "pause_seconds",
    "budget_policy", "roll_until_spent", "shared_runtime", "actual_rounds", "behavior_status", "behavior_requests",
    "behavior_poll_requests", "behavior_poll_charged", "behavior_poll_share", "behavior_budget_share",
    "behavior_elapsed_seconds",
    "behavior_direct_phases", "behavior_direct_issued", "behavior_direct_renewed", "behavior_direct_partial",
    "behavior_direct_fallback", "behavior_direct_missing", "behavior_direct_budget_stops",
]


def label(template, binding, seed):
    return f"{template}-{binding}-s{seed}"


def arms(loaded, bindings, every_binding=False):
    """(template name, binding) for every arm. A template whose two bindings are the same run
    has one arm, under the first binding asked for, unless `every_binding` asks for both."""
    result = []
    for name, template in loaded.items():
        wanted = bindings if every_binding or Rules(template).binds() else bindings[:1]
        result += [(name, binding) for binding in wanted]
    return result


def plan_cells(name, seeds, arm_list, order="randomized"):
    cells = [(seed, template, binding) for seed in seeds for template, binding in arm_list]
    if order == "randomized":
        random.Random(f"order:{name}").shuffle(cells)
    return cells


def prompt_sha256(rules, budget_policy="fixed", shared_runtime=False):
    """Every seat's prompt as sent, TASK.md and the research helper agents import. The two
    bindings of a template have the same prompts, so the binding is in the design constants."""
    text = "".join(f"{agent}\0{prompts.prompt(rules, agent, budget_policy, shared_runtime)}\0" for agent in sorted(rules.seats))
    if rules.template.knob.get("developer_tools"):
        text += prompts.support_prompt()
    text += (files("orchestrator") / "prompts" / "TASK.md").read_text()
    text += (files("qrbase") / "research.py").read_text()
    return hashlib.sha256(text.encode()).hexdigest()


def design_constants(template, binding, budget_policy="fixed", roll_until_spent=False, rehearsal=None,
                     shared_runtime=False):
    """What shapes a seat's view and how work counts: L3's limits, and the template, the binding
    and the organization machinery's own limits. Part of the variation id."""
    base = json.loads(ts.design_constants("shared_ledger"))
    base["org"] = {"template": template.name, "template_sha256": template.sha256, "binding": binding,
                   "manager_min_tokens": MANAGER_MIN_TOKENS, "manager_sessions_per_phase": MANAGER_SESSIONS_PER_PHASE,
                   "gate_queue_cap": org_broker.GATE_QUEUE_CAP, "ideas_per_round": org_broker.IDEAS_PER_ROUND,
                   "inbox_cap": org_broker.INBOX_CAP, "reason_chars": org_broker.REASON_CHARS,
                   "directive_chars": org_broker.DIRECTIVE_CHARS, "note_chars": org_broker.NOTE_CHARS}
    if shared_runtime or budget_policy == "adaptive":
        from orchestrator import batch_tools, tools
        base["runtime"] = dict(version=adaptive.RUNTIME, wait_seconds=tools.JOB_WAIT_SECONDS,
                               max_batch_rows=batch_tools.MAX_ROWS, max_batch_parallel=2)
        if rehearsal:
            base["org"]["scripted_behavior"] = rehearsal
    if budget_policy == "adaptive":
        base["org"].update(budget_policy=adaptive.VERSION, stall_sessions=rolling.STALL_SESSIONS,
                           planning_peak_input=ts.PLANNING_PEAK_INPUT)
    if budget_policy == "rolling":
        org = base["org"]
        if template.knob.get("developer_tools"):
            org["developer_tools"] = "functional-support-v1"
        org.update(budget_policy=rolling.VERSION, roll_until_spent=roll_until_spent,
                   ideas_per_handover=org.pop("ideas_per_round"), stall_sessions=rolling.STALL_SESSIONS,
                   planning_peak_input=ts.PLANNING_PEAK_INPUT)
        if rehearsal:
            org["scripted_behavior"] = rehearsal
    return json.dumps(base, sort_keys=True)


def check_arm(template, binding, *, token_budget, rounds, cached_weight, session_tokens, division, seed,
              budget_policy="fixed", roll_until_spent=False, shared_runtime=False):
    """Refuse an arm that cannot run, before anything is spent: machinery that is not built, a
    manager seat without tokens for its phases, a worker seat that cannot spend a round. The
    scheduler built here checks its own plan and is never run."""
    config = Trial(structure="token_team", n=template.workers, rounds=rounds, seed=seed, division=division)
    scheduler = OrgScheduler(config, None, FakeAdapter(), Path("unused"), template=template, binding=binding,
                             token_budget=token_budget, cached_weight=cached_weight, session_tokens=session_tokens,
                             budget_policy=budget_policy, roll_until_spent=roll_until_spent, shared_runtime=shared_runtime)
    for agent in scheduler.rules.workers:
        try:
            ts.check_sessions(scheduler.seat_budgets[agent], session_tokens, rounds, cached_weight)
        except ValueError as exc:
            raise ValueError(f"Template {template.name!r}, seat {agent} ({scheduler.rules.seats[agent].role}, "
                             f"{scheduler.seat_budgets[agent]} tokens of the team's {scheduler.team_tokens}): {exc}") from exc
    return scheduler


def hidden_paths(output, extra=()):
    """What no session may read: what every design hides (`token_sweep.protected_paths`) and the
    checkout's documents and results."""
    own = tuple(PROJECT / name for name in HIDDEN_IN_CHECKOUT if (PROJECT / name).exists())
    return tuple(dict.fromkeys((*ts.protected_paths(output, extra), *own)))


def reading_paths(data):
    """A dev store can be selected by its parent or by the dev directory itself."""
    if data == "fixture":
        return ()
    root = Path(data).expanduser().absolute()
    roots = [root]
    if root.resolve().name == "dev":
        roots.append(root.resolve().parent)
    return tuple(dict.fromkeys(path for base in roots for path in ts.reading_packs(base)))


def later_data(directory, names):
    """{path: what it is} for what a folder holds of days after the development period. A store
    is known by its list of days (`days.csv`) or its own description (`meta.json`, `store.json`),
    a folder of sealed-window scores by its name, and a scoring pass over the sealed window by
    the receipt it left (`.sealed-<sha256>.json`), which names the file the scores were written to."""
    found = {}
    arrays = "days.csv" in names or any(name.endswith(".npy") for name in names)
    try:
        if "days.csv" in names:
            with (directory / "days.csv").open(newline="") as stream:
                days = [row["day"] for row in csv.DictReader(stream) if row.get("day")]
            if days and max(days) > DEV_LAST:
                found[str(directory)] = f"a store with days up to {max(days)}"
        if "meta.json" in names and arrays:
            meta = json.loads((directory / "meta.json").read_text())
            if isinstance(meta, dict) and meta.get("store") not in (None, "dev"):
                found[str(directory)] = f"a store marked {meta['store']!r}"
        if "store.json" in names and arrays:
            meta = json.loads((directory / "store.json").read_text())
            if isinstance(meta, dict) and meta.get("split") not in (None, "fixture"):
                dates = [day for day in meta.get("dates", []) if isinstance(day, str)]
                if meta["split"] != "development":
                    found[str(directory)] = f"a store marked {meta['split']!r}"
                elif dates and max(dates) > DEV_LAST:
                    found[str(directory)] = f"a store with days up to {max(dates)}"
    except (OSError, ValueError, KeyError, TypeError):
        if arrays:                     # it holds a store's files and cannot be told apart from a later one
            found[str(directory)] = "a store whose description cannot be read"
    if directory.name == SEALED_SCORES and names:
        found[str(directory)] = "a folder of sealed-window scores"
    for name in sorted(names):
        if name.startswith(".sealed-") and name.endswith(".json"):
            try:
                receipt = json.loads((directory / name).read_text())
                scores = Path(str(receipt["output"])).expanduser()
                scores = scores if scores.is_absolute() else directory / scores
                if scores.exists():
                    found[str(scores.resolve())] = f"scores of a pass over the sealed window (receipt {directory / name})"
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return found


def scan_later_data(roots, depth=SCAN_DEPTH):
    """Look below each root, `depth` levels down, for data of later days. Hidden folders and
    `SCAN_SKIP` are left out; a folder this account cannot open is listed as closed (a session
    runs under this account and cannot open it either)."""
    found, closed, seen = {}, [], {}
    for root in roots:
        stack = [(Path(root), 0)]
        while stack:
            directory, level = stack.pop()
            try:
                key = directory.resolve()
                if seen.get(key, depth + 1) <= level or not directory.is_dir():
                    continue          # already looked at from at least as near a root
                seen[key] = level
                entries = list(os.scandir(key))
            except PermissionError:
                closed.append(str(directory))
                continue
            except OSError:
                continue
            found.update(later_data(key, {entry.name for entry in entries}))
            if level < depth:
                for entry in entries:
                    try:
                        if (entry.is_dir(follow_symlinks=False) and not entry.name.startswith(".")
                                and entry.name not in SCAN_SKIP):
                            stack.append((Path(entry.path), level + 1))
                    except OSError:
                        continue
    return {"roots": [str(Path(root)) for root in roots], "depth": depth, "folders_looked_at": len(seen),
            "closed_to_this_account": sorted(set(closed)), "found": dict(sorted(found.items()))}


def home_roots():
    """This account's home and the shared folder: where a copy for a scoring pass is usually put."""
    return tuple(path for path in (Path.home(), Path("/Users/Shared")) if path.is_dir())


def scan_roots(store_root, output, extra=()):
    """The development store's folder and the one above it (a sealed copy is often kept beside
    it), the run output, the checkout, the home roots, and `--scan`."""
    roots = [Path(store_root), Path(store_root).parent, Path(output), PROJECT, *home_roots(),
             *(Path(path).expanduser().absolute() for path in extra)]
    return tuple(dict.fromkeys(roots))


def exposed(found, hidden):
    """The finds a session could read: those not under a path every session is denied."""
    hidden = [Path(path).resolve() for path in hidden]
    return {path: what for path, what in found.items()
            if not any(Path(path) == deny or Path(path).is_relative_to(deny) for deny in hidden)}


def leak_screen(trial, final_set=()):
    """Lists for a person to read, as `analysis.leakage_audit` makes them for a whole runs folder:
    network use in the sessions' commands, paths that look like later data, and factor code with
    late dates or large literal tables."""
    from analysis.cells import events
    from analysis.leakage_audit import category, factor_findings, network_hits, transcript_texts
    trial = Path(trial)
    network, paths, factors = [], [], []
    for transcript in sorted(trial.glob("sessions/*/transcript.jsonl")):
        for source, text in transcript_texts(transcript):
            network += [{"session": transcript.parent.name, "source": source, "pattern": name, "match": hit}
                        for name, hit in network_hits(text)]
    for event in events(trial, "transcript_audit"):
        paths += [{"agent": event.get("agent"), "round": event.get("round"), "phase": event.get("phase"),
                   "path": flag["path"]} for flag in event.get("flagged", [])
                  if category(flag["path"], lambda root: "session") == "oos_like"]
    for path in sorted(trial.glob("factors/*.py")):
        try:
            findings = factor_findings(path.read_text())
        except SyntaxError:
            findings = ["does not parse"]
        if findings:
            factors.append({"factor_id": path.stem, "final_set": path.stem in set(final_set), "findings": findings})
    return {"network": network, "later_data_paths": paths, "factors": factors}


def prior_state(directories, settings_ids, infrastructure_id, reuse_other_infrastructure=False):
    """Cells finished and tokens spent by earlier experiment directories of this launcher. Spend
    always counts. A finished cell is skipped only when its settings are exactly this run's and
    it ran on the same infrastructure (or `reuse_other_infrastructure` says that does not matter)."""
    done, spend = set(), {"raw_tokens": 0, "charged_tokens": 0, "sessions": 0}
    for directory in map(Path, directories):
        plan = json.loads((directory / "plan.json").read_text())
        if plan.get("protocol") != PROTOCOL:
            raise ValueError(f"{directory} is not an experiment of this launcher")
        progress = json.loads((directory / "progress.json").read_text())
        same_machine = plan.get("infrastructure_id") == infrastructure_id or reuse_other_infrastructure
        for name in progress.get("completed", []):
            cell = name.split("-attempt")[0]
            path = directory / "settings" / f"{cell}.json"
            if same_machine and path.is_file() and json.loads(path.read_text()).get("settings_id") == settings_ids.get(cell):
                done.add(cell)
        for key, value in ts.session_spend(directory).items():
            spend[key] += value
    return done, spend


def append_registry(path, row):
    new = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REGISTRY_FIELDS, extrasaction="raise")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in REGISTRY_FIELDS})


def behavior_result(directory, notes, *, shared_runtime=False):
    """A missing or damaged trace must never discard a completed cell or trigger paid retries."""
    try:
        from analysis.functional_behavior import write_behavior
        result = write_behavior(directory, directory / "behavior")
        if (directory / "tool_library.json").exists():
            from analysis.org_tool_behavior import report
            report(directory, directory / "behavior/tools")
        if result["behavior_status"] == "incomplete":
            notes.setdefault(directory.name, []).append("Incomplete behavior trace. See behavior/summary.json")
        return {key: value for key, value in result.items() if key in REGISTRY_FIELDS}
    except Exception as exc:
        notes.setdefault(directory.name, []).append(f"behavior: {type(exc).__name__}: {exc}"[:300])
        return {"behavior_status": "incomplete"}
    finally:
        if shared_runtime:
            try:
                from analysis.runtime_audit import report as runtime_report
                runtime_report(directory, directory / "behavior/runtime")
            except Exception as exc:
                notes.setdefault(directory.name, []).append(f"runtime audit: {type(exc).__name__}: {exc}"[:300])


def check_egress(store_root, hidden, allow):
    """The network as a seat meets it, proved before any cell: a probe under the Claude session
    sandbox and environment must fail to reach the outside directly and through the proxy, reach
    the model API through the proxy, reach the broker's port and fail on any other loopback port.
    Fail closed: anything else stops the sweep before it spends a token."""
    if egress.active_port() is None:
        raise DispatchError("The egress proxy is not running; refusing to start with the network open")
    with TemporaryDirectory(prefix="qr-net-probe-") as scratch, egress.listener() as broker, \
            egress.listener() as other:
        workdir = Path(scratch) / "workdir"
        workdir.mkdir()
        session = replace(read_guard.probe_session(workdir, store_root, hidden, agent="net-probe"),
                          endpoint=f"http://127.0.0.1:{broker}/")
        script, spec, result_path = workdir / "net_probe.py", workdir / "net_probe.json", workdir / "net-result.json"
        script.write_text(egress.PROBE)
        spec.write_text(json.dumps({"proxy_port": egress.active_port(), "broker_port": broker, "other_port": other,
                                    "outside_ip": egress.OUTSIDE_IP, "outside_host": egress.OUTSIDE_HOST,
                                    "api_host": allow[0], "result": str(result_path)}))
        try:
            subprocess.run([*claude_sandbox(session), sys.executable, "-I", str(script), str(spec)], cwd=workdir,
                           env=environment(session), capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise DispatchError("Network probe timed out under the session sandbox; refusing to start") from exc
        result = json.loads(result_path.read_text()) if result_path.is_file() else None
    problems = egress.judge(result)
    if problems:
        raise DispatchError("The network is not closed as decided (model API and broker only): "
                            + "; ".join(problems) + ". Nothing was started")
    return {"allow": list(allow), "probe": result, "profile_sha256_without_paths": session_profile_sha256(True)}


def make_adapter(args, rates):
    if args.provider == "claude":
        return MeteredClaudeAdapter(timeout=args.session_timeout, effort=args.effort)
    return OfflineCodex(rates=rates, timeout=args.session_timeout, effort=args.effort,
                        rehearsal=args.rehearse is not None, foreground=args.shared_runtime or args.budget_policy == "rolling")


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if Path(args.name).name != args.name or args.name in {"", ".", ".."}:
        raise ValueError("Experiment name must be one directory name")
    if min(args.token_budget, args.rounds, args.workers, args.max_agents, args.session_timeout) <= 0:
        raise ValueError("Token budget, rounds, worker count, concurrency and timeout must be positive")
    if args.outstanding < 1 or (args.queue_cap is not None and args.queue_cap < 1):
        raise ValueError("Per-seat outstanding limit and team queue capacity must be positive")
    if not 0 < args.cached_weight <= 1:
        raise ValueError("--cached-weight must be in (0, 1]")
    if args.rounds < 2:
        raise ValueError("A team that shares its work needs at least two rounds")
    rehearsal = args.rehearse is not None
    if args.review_between_cells:
        if args.provider != "codex" or args.budget_policy != "adaptive":
            raise ValueError("--review-between-cells requires Codex and adaptive round budgets")
        args.resource_trace = True
    if args.rehearse == "early" and args.budget_policy != "rolling":
        raise ValueError("--rehearse early requires --budget-policy rolling")
    if rehearsal:
        args.model = args.model or "scripted"
    elif args.model is None:
        raise ValueError("--model is required (or --rehearse for scripted seats)")
    seeds = tuple(dict.fromkeys(args.seeds))
    for seed in seeds:
        if seed not in PROTOCOL_SEEDS:
            raise ValueError(f"Seed {seed} is not one of the protocol seeds {PROTOCOL_SEEDS}")
    loaded = {}
    for source in args.templates:
        template = templates.load(source)
        if args.developer_tools:
            if template.name != "functional" or args.budget_policy != "rolling" or args.bindings != ["hard"]:
                raise ValueError("--developer-tools requires --templates functional --bindings hard --budget-policy rolling")
            template = replace(template, knob={**template.knob, "developer_tools": True})
        if template.name in loaded:
            raise ValueError(f"Template {template.name!r} is listed twice")
        loaded[template.name] = template
    bindings = tuple(dict.fromkeys(args.bindings))
    arm_list = arms(loaded, bindings, args.every_binding)
    root = output / "token-experiments" / args.name
    if root.exists():
        raise ValueError(f"Experiment directory already exists: {root}")
    # Every arm against its budget, first: it needs no login, no data and no probe.
    team_tokens = {name: args.token_budget * template.workers for name, template in loaded.items()}
    args.shared_runtime = args.shared_runtime or args.budget_policy == "adaptive"
    policy = dict(budget_policy=args.budget_policy, roll_until_spent=args.roll_until_spent,
                  shared_runtime=args.shared_runtime)
    checked = {(name, binding): check_arm(loaded[name], binding, token_budget=args.token_budget, **policy,
                                          rounds=args.rounds, cached_weight=args.cached_weight,
                                          session_tokens=args.session_tokens, division=args.division, seed=seeds[0])
               for name, binding in arm_list}

    if args.provider == "codex" and args.egress_allow != list(egress.DEFAULT_ALLOW):
        raise ValueError("--egress-allow is only for Claude; Codex commands run offline")
    if args.rates and args.provider == "claude":
        raise ValueError("--rates is for Codex; Claude sessions report their own list-price cost")
    rates = json.loads(args.rates) if args.rates else ts.DEFAULT_RATES
    transport = "scripted" if rehearsal else "claude" if args.provider == "claude" else "exec"
    adapter = make_adapter(args, rates)
    if args.provider == "claude":
        rates = PRICES.get(args.model)
    runtime = {"rehearsal": args.rehearse} if rehearsal else adapter.check_ready((args.model,))
    reading = reading_paths(args.data)
    evaluator = load_engine(args.data, output, verify=True, sandbox=True, protect=[*args.protect, *reading])
    store = evaluator.market.stores[0]
    protect = read_guard.protect_paths(args.protect, store.root, output)
    hidden = hidden_paths(output, (*protect, *reading))

    # Data of later days, searched for before anything else can cost a token.
    scan = scan_later_data(scan_roots(store.root, output, args.scan))
    scan["readable_by_sessions"] = exposed(scan["found"], hidden)
    if scan["readable_by_sessions"]:
        listed = "; ".join(f"{path} ({what})" for path, what in scan["readable_by_sessions"].items())
        raise DispatchError("Data of days after the development period is on this machine where a session could "
                            f"read it: {listed}. Remove it or name it under --protect; nothing was started")
    # The fixture is under the hidden output. In that case use the CLI code as positive control.
    adapter.probe_model = args.model
    control = (store.root / sorted(store.checksums)[0]).resolve()
    if any(control.is_relative_to(Path(path).resolve()) for path in hidden):
        control = PROJECT / "orchestrator" / "tools.py"
    runtime["read_guard"] = read_guard.check(adapter, hidden, store.root, control, account_paths=protect,
                                             allow_readable_account=args.allow_readable_protect)
    runtime["read_guard"]["control_read"] = str(control)
    if args.provider == "claude":
        runtime["egress"] = check_egress(store.root, hidden, args.egress_allow)
    else:
        launch = runtime["read_guard"]["sandbox_layer"]["launch"]
        if launch.get("transport") != ("codex sandbox" if rehearsal else "codex exec") or not launch.get("network"):
            raise DispatchError("Missing Codex offline probe; refusing to start")
        runtime["egress"] = {"commands": "network disabled", "broker": "private FIFO", "probe": launch["network"]}
    clock = None if rehearsal and store.split != "development" else check_development(evaluator)

    prompt_hashes = {name: prompt_sha256(Rules(template), args.budget_policy, args.shared_runtime)
                     for name, template in loaded.items()}

    def settings_for(seed, name, binding):
        return Settings(
            protocol=PROTOCOL, model=args.model, reasoning_effort=args.effort, transport=transport,
            budget_mode={"rolling": rolling.VERSION, "adaptive": adaptive.VERSION,
                         "fixed": "tokens_per_worker_split_by_template_shares"}[args.budget_policy],
            budget_per_agent=args.token_budget,
            division=args.division, visibility="shared_ledger", selection=SELECTIONS["team_union"],
            prompt_sha256=prompt_hashes[name], n=loaded[name].workers, seed=seed,
            budget_total_tokens=team_tokens[name], cached_input_weight=args.cached_weight,
            session_token_cap=args.session_tokens or 0, selection_pool_cap=args.pool_cap, rounds=args.rounds,
            design_constants=design_constants(loaded[name], binding, rehearsal=args.rehearse, **policy))

    infra, infra_id = ts.infrastructure(args, evaluator.timeout)
    if args.shared_runtime:
        from orchestrator.tools import JOB_WAIT_SECONDS
        infra["shared_runtime"] = adaptive.RUNTIME
        infra["tool_wait_seconds"] = JOB_WAIT_SECONDS
    if args.resource_trace:
        infra["resource_trace"] = "watchdog-v1"
    if args.provider == "codex":
        foreground = args.shared_runtime or args.budget_policy == "rolling"
        infra["codex_commands"] = "offline-foreground-v2" if foreground else "offline-private-fifo-v1"
    if args.provider == "codex" or args.shared_runtime or args.resource_trace:
        infra_id = hashlib.sha256(json_bytes(infra)).hexdigest()[:16]
    design = plan_cells(args.name, seeds, arm_list, args.order)
    settings_ids = {label(name, binding, seed): settings_for(seed, name, binding).settings_id
                    for seed, name, binding in design}
    prior_done, prior_spend = prior_state(args.prior, settings_ids, infra_id, args.reuse_prior_cells)
    unknown = set(args.skip_cells) - set(settings_ids)
    if unknown:
        raise ValueError(f"Cells to skip are not in this design: {', '.join(sorted(unknown))}")
    skip = set(args.skip_cells) | prior_done
    cells = [cell for cell in design if label(cell[1], cell[2], cell[0]) not in skip]
    if not cells:
        raise ValueError("Every cell is skipped")
    allocated = sum(team_tokens[name] for _, name, _ in cells)
    largest = max(team_tokens[name] for _, name, _ in cells)
    spend_cap = args.spend_cap or int(prior_spend["charged_tokens"] + 1.25 * allocated + largest)

    plan = {
        **policy,
        "review_between_cells": args.review_between_cells,
        "developer_tools": args.developer_tools,
        "protocol": PROTOCOL, "model": args.model, "reasoning_effort": args.effort, "provider": args.provider,
        "transport": transport, "rehearsal": args.rehearse, "division": args.division,
        "templates": {name: {"sha256": template.sha256, "workers": template.workers,
                             "seats": len(Rules(template).seats), "team_token_budget": team_tokens[name],
                             "seat_token_budgets": checked[next(arm for arm in arm_list if arm[0] == name)].seat_budgets,
                             "prompt_sha256": prompt_hashes[name],
                             "bindings": [binding for arm, binding in arm_list if arm == name]}
                      for name, template in loaded.items()},
        "one_arm_templates": sorted(name for name, template in loaded.items()
                                    if not Rules(template).binds() and not args.every_binding),
        "variation_ids": {f"{name}-{binding}": settings_for(seeds[0], name, binding).variation_id
                          for name, binding in arm_list},
        "seeds": seeds, "order": [label(name, binding, seed) for seed, name, binding in cells],
        "skipped_cells": sorted(skip),
        "prior_experiments": [str(Path(d).resolve()) for d in args.prior], "prior_spend": prior_spend,
        "spend_cap_charged_tokens": spend_cap, "infrastructure": infra, "infrastructure_id": infra_id,
        "token_budget_per_worker": args.token_budget, "total_allocated_tokens": allocated,
        "token_count": f"input + output; a cached input token counts {args.cached_weight:g}",
        "cached_input_weight": args.cached_weight, "session_token_cap": args.session_tokens, "rounds": args.rounds,
        "selection": SELECTIONS["team_union"], "selection_pool_cap": args.pool_cap,
        "model_session_concurrency": args.max_agents, "factor_workers": args.workers,
        "session_timeout_seconds": args.session_timeout, "rates_for_estimate": rates,
        "rerun_rule": {"infrastructure_failures": INFRASTRUCTURE_FAILURES,
                       "reruns_per_cell": 0 if args.review_between_cells else INFRASTRUCTURE_RERUNS,
                       "probe_every_seconds": args.breaker_wait, "give_up_hours": args.breaker_hours},
        "evaluation": "development CV", "development_id": evaluator.market.id, "model_id": evaluator.model.id,
        "clock_check": clock, "runtime": runtime,
        "hidden_from_sessions": [str(path) for path in hidden], "later_data_scan": scan,
    }
    if args.check_only:
        print(json.dumps(plan, indent=2, default=str))
        print(f"Checks passed. {len(cells)} cells, {allocated} tokens allocated, nothing started.", file=sys.stderr)
        return 0
    root.mkdir(parents=True)
    (root / "settings").mkdir()
    if egress.active_port() is not None and getattr(args, "egress_proxy", None) is not None:
        args.egress_proxy.set_log(root / "egress.jsonl")
    write_json(root / "plan.json", plan)

    completed, failed, attempts, notes = [], {}, {}, {}
    digest = stopped = None
    for seed, name, binding in cells:
        base = label(name, binding, seed)
        template, settings = loaded[name], settings_for(seed, name, binding)
        write_json(root / "settings" / f"{base}.json", {
            **settings.as_dict(), "settings_id": settings.settings_id, "variation_id": settings.variation_id,
            "template": name, "binding": binding, "template_sha256": template.sha256, **policy})
        row = {"experiment": args.name, "template": name, "binding": binding, "seed": seed, **policy,
               "template_sha256": template.sha256, "variation_id": settings.variation_id,
               "settings_id": settings.settings_id, "model": args.model, "reasoning_effort": args.effort,
               "transport": transport, "rounds": args.rounds, "token_budget_per_worker": args.token_budget,
               "team_token_budget": team_tokens[name], "cached_input_weight": args.cached_weight,
               "session_token_cap": args.session_tokens or 0, "prompt_sha256": prompt_hashes[name],
               "infrastructure_id": infra_id}
        for attempt in range(1, INFRASTRUCTURE_RERUNS + 2):
            trial = base if attempt == 1 else f"{base}-attempt{attempt}"
            directory = root / "trials" / trial
            spent = ts.session_spend(root)
            total_charged = spent["charged_tokens"] + prior_spend["charged_tokens"]
            write_json(root / "ledger.json", {"this_experiment": spent, "prior_experiments": prior_spend,
                                             "charged_tokens_total": total_charged, "spend_cap": spend_cap})
            if total_charged + team_tokens[name] > spend_cap:
                stopped = (f"spend cap: {total_charged} charged tokens spent, the next cell may use "
                           f"{team_tokens[name]}, cap {spend_cap}")
                break
            free = shutil.disk_usage(output).free
            if free < args.min_free_gib * GIB:
                stopped = f"disk: {free / GIB:.0f} GiB free, below {args.min_free_gib} GiB"
                break
            write_json(root / "progress.json", {"active": trial, "completed": [path.name for path in completed],
                                               "failed": failed, "attempts": attempts, "notes": notes,
                                               "manifest_sha256": digest})
            print(f"Starting {trial}: {len(Rules(template).seats)} seats", flush=True)
            config = Trial(structure="token_team", n=template.workers, rounds=args.rounds, workers=args.workers,
                           researcher_model=args.model, lead_model=args.model, seed=seed, division=args.division)
            # Scripted seats stand in for the models in a rehearsal; the fixture is not the
            # development store, so the scheduler is built with an adapter that does not ask for it.
            scheduler = OrgScheduler(config, evaluator, FakeAdapter() if rehearsal else adapter, directory,
                                     template=template, binding=binding, jobs=args.max_agents, http=True,
                                     resource_trace=args.resource_trace,
                                     token_budget=args.token_budget, protected_paths=hidden, **policy,
                                     cached_weight=args.cached_weight, session_tokens=args.session_tokens,
                                     pool_cap=args.pool_cap, max_outstanding=args.outstanding,
                                     queue_cap=args.queue_cap or 2 * args.workers, limits=ts.watchdog_limits(args))
            if rehearsal:
                scripted = PipedScriptedOrg if args.provider == "codex" else ScriptedOrg
                early = args.rehearse == "early"
                scheduler.adapter = scripted(args.rehearse == "probe", subprocess_tools=True,
                                             early=early, ideas=1 if early else 4)
            try:
                report = scheduler.run()
            except Exception as exc:
                infra_failure = ts.is_infrastructure_failure(exc)
                status = "failed_infrastructure" if infra_failure else "failed"
                failed[trial] = str(exc)[:500]
                attempts.setdefault(base, []).append({"trial": trial, "status": status})
                append_registry(root / "registry.csv", {**row, "trial": trial, "status": status,
                                                        **behavior_result(directory, notes, shared_runtime=args.shared_runtime)})
                print(f"{trial} failed ({status}). {exc}", file=sys.stderr, flush=True)
                if args.review_between_cells:
                    stopped = f"{trial}: review required after {status}"
                    break
                if rehearsal or not infra_failure:
                    break   # a seat's own failure: the cell stays failed, the sweep goes on
                if attempt > INFRASTRUCTURE_RERUNS or not ts.wait_for_api(adapter, args.model, args.breaker_wait,
                                                                          args.breaker_hours * 3600):
                    stopped = f"{trial}: infrastructure failure, API not back or reruns used up"
                    break
                print(f"API probe passed; rerunning {base}", flush=True)
            else:
                attempts.setdefault(base, []).append({"trial": trial, "status": "ok"})
                completed.append(directory)
                # The cell is paid for. Nothing below may lose it: each step that fails is noted
                # and can be made again from the trial folder.
                outcome = behavior_result(directory, notes, shared_runtime=args.shared_runtime)
                outcome["actual_rounds"] = len(report["agents"]["r01"]["round_charged_tokens"])
                try:
                    found = checker.check(directory)
                    write_json(directory / "org-check.json", found)
                    outcome.update(actions=found["actions"], outside_actions=found["outside"],
                                   carried_out=found["carried_out"], refused=found["refused"],
                                   rule_breaking_share=found["rule_breaking_share"],
                                   checker_problems=len(found["problems"]))
                except Exception as exc:
                    notes.setdefault(trial, []).append(f"rule checker: {type(exc).__name__}: {exc}"[:300])
                try:
                    screen = leak_screen(directory, report["final_set"])
                    write_json(directory / "leak-screen.json", screen)
                    outcome.update(network_hits=len(screen["network"]),
                                   later_data_paths=len(screen["later_data_paths"]),
                                   factors_to_review=len(screen["factors"]))
                except Exception as exc:
                    notes.setdefault(trial, []).append(f"leak screen: {type(exc).__name__}: {exc}"[:300])
                try:
                    digest = ts.seal(root, completed, complete=len(completed) == len(cells))
                except Exception as exc:
                    notes.setdefault(trial, []).append(f"manifest: {type(exc).__name__}: {exc}"[:300])
                append_registry(root / "registry.csv", {
                    **row, "trial": trial, "status": "ok", "total_tokens": report["total_tokens"],
                    "charged_tokens": report.get("charged_tokens"), "dev_cv_pnl_bps": report["cv"]["pnl_bps"],
                    "dev_cv_se_bps": report["cv"]["se_bps"], "baseline_cv_pnl_bps": report["baseline"]["cv_pnl_bps"],
                    "final_set_factors": len(report["final_set"]), "manifest_sha256": digest,
                    **outcome, **report["infrastructure_events"]})
                units = "simulated tokens" if rehearsal else "tokens"
                print(f"{trial} completed. {report['total_tokens']} raw, {report['charged_tokens']} charged {units}, "
                      f"{outcome['actual_rounds']} rounds, behavior {outcome['behavior_status']}, "
                      f"CV {report['cv']['pnl_bps']:.4f} bps/day, "
                      f"{outcome.get('outside_actions', '?')} actions outside the template "
                      f"({outcome.get('refused', '?')} refused), {outcome.get('checker_problems', '?')} checker problems",
                      flush=True)
                for key, what in (("network_hits", "network use in the sessions' commands"),
                                  ("later_data_paths", "paths that look like later data"),
                                  ("factors_to_review", "factors with late dates or literal tables")):
                    if outcome.get(key):
                        print(f"  To review in {directory / 'leak-screen.json'}: {outcome[key]} {what}",
                              file=sys.stderr, flush=True)
                if args.review_between_cells:
                    from orchestrator.org.review import review_cell
                    # Never retry a paid cell because a post-run diagnostic is missing.
                    try:
                        current = ts.session_spend(root)
                        write_json(root / "ledger.json", {"this_experiment": current, "prior_experiments": prior_spend,
                                   "charged_tokens_total": current["charged_tokens"] + prior_spend["charged_tokens"],
                                   "spend_cap": spend_cap})
                        delta = {key: current[key] - spent[key] for key in current}
                        review = review_cell(directory, plan, delta, notes.get(trial, []),
                                             final=len(completed) == len(cells), digest=digest)
                        write_json(directory / "review.json", review)
                        if review["attention"]:
                            stopped = f"{trial}: review required: " + ", ".join(review["attention"])
                        else:
                            print(f"{trial} passed post-run checks", flush=True)
                    except Exception as exc:
                        stopped = f"{trial}: cannot verify results ({type(exc).__name__}: {exc})"[:400]
                break
        if stopped:
            print(f"Sweep stopped. {stopped}", file=sys.stderr, flush=True)
            break
    complete = len(completed) == len(cells)
    spent = ts.session_spend(root)
    write_json(root / "ledger.json", {"this_experiment": spent, "prior_experiments": prior_spend,
                                     "charged_tokens_total": spent["charged_tokens"] + prior_spend["charged_tokens"],
                                     "spend_cap": spend_cap})
    write_json(root / "progress.json", {
        "active": None, "completed": [path.name for path in completed], "failed": failed, "attempts": attempts,
        "notes": notes, "stopped": stopped, "complete": complete, "manifest_sha256": digest,
        "egress": dict(args.egress_proxy.counts) if getattr(args, "egress_proxy", None) is not None else None})
    if getattr(args, "egress_proxy", None) is not None and args.egress_proxy.counts["refused"]:
        print(f"Egress: {args.egress_proxy.counts['refused']} requests refused; read {root / 'egress.jsonl'}",
              file=sys.stderr, flush=True)
    print(root, flush=True)
    return 0 if complete and not stopped else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m orchestrator.org.sweep", description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, help="The development store, or `fixture` with --rehearse")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--templates", nargs="+", required=True, metavar="TEMPLATE",
                        help=f"Shipped templates ({', '.join(templates.NAMES)}) or template files")
    parser.add_argument("--bindings", nargs="+", choices=BINDINGS, default=("hard", "soft"))
    parser.add_argument("--every-binding", action="store_true",
                        help="Also run both bindings of a template under which they are the same run (flat, lab)")
    parser.add_argument("--seeds", nargs="+", type=int, required=True,
                        help=f"Replicate seeds, taken in order from the protocol seeds {PROTOCOL_SEEDS}")
    parser.add_argument("--order", choices=("randomized", "as_listed"), default="randomized")
    parser.add_argument("--provider", choices=("codex", "claude"), default="claude")
    parser.add_argument("--model", help="The model in every seat; recorded in every settings row")
    parser.add_argument("--effort", default="high", help="Model reasoning effort, recorded with the model")
    parser.add_argument("--token-budget", type=int, required=True,
                        help="Team budget in charged tokens divided by the number of workers")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--budget-policy", choices=rolling.POLICIES, default="fixed",
                        help="Rolling for ordered stages, adaptive for round grants with protected response reserves.")
    parser.add_argument("--shared-runtime", action="store_true",
                        help="Foreground waits, admission backpressure and batch scoring. Included with adaptive.")
    parser.add_argument("--resource-trace", action="store_true",
                        help="Save host and seat resource measurements at watchdog ticks")
    parser.add_argument("--review-between-cells", action="store_true",
                        help="Record resource usage and stop before any further spend if a cell needs review")
    parser.add_argument("--developer-tools", action="store_true",
                        help="Functional hard only. Fund developer support sessions from the rolling team pool.")
    parser.add_argument("--roll-until-spent", action="store_true",
                        help="Extend rolling beyond the planned rounds while a full productive round is affordable")
    parser.add_argument("--cached-weight", type=float, required=True,
                        help="How much a cached input token counts against the budget (AlphaLadder's design "
                             "comparison used 0.1)")
    parser.add_argument("--session-tokens", type=int,
                        help="Cap per session; the seat then continues in a fresh session from its notes")
    parser.add_argument("--division", choices=DIVISIONS, default="random_direction")
    parser.add_argument("--pool-cap", type=int, default=POOL_CAP, help="Most candidates entering the greedy step")
    parser.add_argument("--rehearse", nargs="?", const="plain", choices=("plain", "probe", "early"),
                        help="Free scripted seats. Use probe for permission checks or early for grants and resumption.")
    parser.add_argument("--check-only", action="store_true", help="Run every check, print the plan, start nothing")
    parser.add_argument("--scan", nargs="*", default=[], metavar="PATH",
                        help="More places to search for data of later days (a data volume, another account's folder)")
    parser.add_argument("--protect", nargs="+", default=[], metavar="PATH",
                        help="Paths no session or factor may read. The sweep refuses to start unless a probe on "
                             "the real launch path cannot read them")
    parser.add_argument("--allow-readable-protect", action="store_true",
                        help="Start even though this account can read --protect paths (sandbox layer only)")
    parser.add_argument("--skip-cells", nargs="*", default=[], metavar="TEMPLATE-BINDING-sSEED")
    parser.add_argument("--prior", nargs="*", default=[], metavar="EXPERIMENT_DIR",
                        help="Earlier experiment directories of this launcher: their spend counts against the cap, "
                             "and their finished cells with the same settings are skipped")
    parser.add_argument("--reuse-prior-cells", action="store_true",
                        help="Also skip prior cells run on other infrastructure")
    parser.add_argument("--spend-cap", type=int,
                        help="Charged tokens the sweep may spend, prior experiments included (default: prior spend "
                             "+ 1.25 x allocated + one rerun of the largest cell)")
    parser.add_argument("--breaker-wait", type=float, default=300,
                        help="Seconds between API probes after an infrastructure failure")
    parser.add_argument("--breaker-hours", type=float, default=12,
                        help="Give up and stop the sweep after this long without a passing probe")
    parser.add_argument("--rates", help="Codex: JSON rates per million tokens, only for the dollar estimate")
    parser.add_argument("--workers", type=int, default=2, help="Factor scoring worker processes")
    parser.add_argument("--max-agents", type=int, default=2, help="Sessions of a team running at once")
    parser.add_argument("--outstanding", type=int, default=2, help="Scoring jobs one seat may have queued or running")
    parser.add_argument("--queue-cap", type=int, help="Scoring jobs a team may have queued or running (2 x workers)")
    parser.add_argument("--agent-memory-gib", type=float, default=4,
                        help="Private memory a seat's process tree may hold; its largest process is killed above")
    parser.add_argument("--workdir-gib", type=float, default=5,
                        help="Workdir size above which a seat's scoring requests are refused until it cleans up")
    parser.add_argument("--min-free-gib", type=float, default=50, help="Do not start a cell with less free disk")
    parser.add_argument("--session-timeout", type=int, default=3600)
    parser.add_argument("--egress-allow", nargs="+", default=list(egress.DEFAULT_ALLOW), metavar="HOST",
                        help="Hosts a Claude seat may reach through the egress proxy, port 443 only (the first is "
                             "the probe's positive control)")
    try:
        args = parser.parse_args(argv)
        if args.provider != "claude":
            return run(args)
        # Claude seats: every outbound connection is closed except the broker and this proxy, which
        # passes only the model API (decided 2026-12-19). It runs for the whole sweep.
        with egress.serve(args.egress_allow) as proxy:
            args.egress_proxy = proxy
            return run(args)
    except (DispatchError, ValueError, OSError) as exc:
        print(f"qr org sweep: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
