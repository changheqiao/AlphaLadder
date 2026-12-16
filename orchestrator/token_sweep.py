"""Run team-scaling protocols v2.1 and v3: token-budgeted Codex or Claude teams over sizes and seeds."""
import argparse
import hashlib
from importlib.resources import files
import json
import shutil
import random
from pathlib import Path
import sys
import time

from orchestrator.adapter import ADMISSION_FAILURES, DispatchError
from orchestrator.cli import check_development, load_engine
from orchestrator import lead_team, lead_team_v2, ledger, read_guard, review_team, seats as seat_rules
from orchestrator.codex_app import MeteredCodexAdapter
# The Claude Code transport the E1 Claude runs used, now under the session sandbox.
from orchestrator.claude_exec import MeteredClaudeAdapter
from orchestrator.claude_session import PRICES
from orchestrator.codex_exec import MeteredCodexExecAdapter
from orchestrator.directions import DIVISIONS, assign as assign_directions
from orchestrator.scheduler import (
    ARCHIVE_MAX_FILE_BYTES, CONTINUE_MIN_TOKENS, LEAD_PROMPTS, MAX_TOKEN_SESSIONS, PROMPT_ADDENDA, PROMPT_BASE,
    REVIEWER_PROMPT, SELECTIONS, Scheduler, Trial,
)
from orchestrator.broker import LEAD_DESIGNS, VISIBILITIES
from orchestrator.tools import WAIT_SECONDS
from orchestrator.watchdog import HOST_PRESSURE, Limits
from analysis.pool_diagnostic import POOL_CAP
from orchestrator.settings import PROTOCOL, Settings, append_registry
from qrbase.artifacts import atomic_bytes, json_bytes, write_json
from score.manifest import make_manifest


ARMS = (1, 2, 4, 8, 16)
# Replicate seeds, drawn once at random on 2026-11-25 and fixed before any run of protocol v2.
# Use them in this order; a fourth replicate takes the fourth seed. Never skip or reorder.
PROTOCOL_SEEDS = (1605851573, 1345513058, 1571619193, 2125871766, 829773445, 1256563036)
# Only used to estimate dollars from tokens; budgets are tokens.
DEFAULT_RATES = {"input_tokens": 2, "cached_input_tokens": 0.1, "output_tokens": 10}


def prompt_sha256(visibility="isolated"):
    """The researcher prompt, TASK.md and the research helper agents import, as sent, plus the
    design's prompt addenda (none up to L2, so earlier designs keep their hash)."""
    seat = {**{name: (prompt,) for name, prompt in LEAD_PROMPTS.items()},
            "review_team": (REVIEWER_PROMPT,)}.get(visibility, ())
    names = (PROMPT_BASE.get(visibility, "token_team.md"), "TASK.md", *PROMPT_ADDENDA.get(visibility, ()), *seat)
    text = "".join((files("orchestrator") / "prompts" / name).read_text() for name in names)
    text += (files("qrbase") / "research.py").read_text()
    return hashlib.sha256(text.encode()).hexdigest()


PROJECT = Path(__file__).resolve().parents[1]


def protected_paths(output, extra=()):
    """What no agent may read or write: the run outputs, and the archived results and history of
    earlier experiments (factor code with scores in docs/experiments manifests and in .git). The
    rest of the repository stays readable: the qr- tools and qr-python import it. `extra` holds the
    --protect paths (a data lake, price files), checked by the read guard before any cell."""
    return (output, PROJECT / "docs" / "experiments", PROJECT / ".git", *extra)


PLANNING_PEAK_INPUT = 150_000   # one request's input; archived Claude runs averaged 19k to 37k


def reserve(cached_weight, peak_input=PLANNING_PEAK_INPUT):
    """The meter's reserve against an agent's total, which the last round cannot spend."""
    return 128_000 + 2 * cached_weight * peak_input


def check_sessions(budget, cap, rounds=1, cached_weight=1.0, peak_input=PLANNING_PEAK_INPUT):
    """Refuse plans an agent cannot spend. With several rounds, each round must hold the continuation
    minimum plus the reserve: the last round loses the reserve, and a session's overshoot in one
    round must not push a later round below the minimum. A capped session stops at its target
    without a reserve, so a cap of C gives C per session."""
    needed_per_round = CONTINUE_MIN_TOKENS + reserve(cached_weight, peak_input)
    if rounds > 1 and budget // rounds < needed_per_round:
        raise ValueError(f"A {budget}-token agent over {rounds} rounds gets {budget // rounds} per round; at cached "
                         f"weight {cached_weight:g} a round needs at least {needed_per_round:.0f}. Use fewer rounds, "
                         "a larger budget or a lower --cached-weight.")
    if cap is None:
        return
    if cap < CONTINUE_MIN_TOKENS:
        raise ValueError(f"--session-tokens must be at least {CONTINUE_MIN_TOKENS}")
    needed = rounds * -(-(budget // rounds) // cap)
    if needed > MAX_TOKEN_SESSIONS:
        raise ValueError(f"A {budget}-token agent would need about {needed} capped sessions, more than "
                         f"{MAX_TOKEN_SESSIONS}. Raise --session-tokens.")


def plan_cells(name, seeds, arms, order="randomized"):
    """All (seed, n) cells. Randomized order is fixed by the experiment name, so that time of day,
    quota and machine load do not line up with team size or seed."""
    cells = [(seed, n) for seed in seeds for n in arms]
    if order == "randomized":
        random.Random(f"order:{name}").shuffle(cells)
    return cells


def skip_cells(cells, skip):
    """Leave out cells, named nNN-sSEED, that an earlier experiment of the same design completed."""
    labels = {f"n{n:02d}-s{seed}" for seed, n in cells}
    unknown = set(skip) - labels
    if unknown:
        raise ValueError(f"Cells to skip are not in this design: {', '.join(sorted(unknown))}")
    return [(seed, n) for seed, n in cells if f"n{n:02d}-s{seed}" not in set(skip)]


# Circuit breaker, fixed before any run. A cell is rerun only
# when it failed for infrastructure: no model response, a rate limit, routing, or an API error such
# as the HTTP 403 of 2026-11-26. Then the sweep pauses, probes the API, and reruns that cell at most
# this many times. A cell an agent failed (a crash, a timeout at the end of its budget, an overrun)
# is never rerun. Every attempt is recorded in progress.json and registry.csv.
INFRASTRUCTURE_FAILURES = (*ADMISSION_FAILURES, "api_error", HOST_PRESSURE)
INFRASTRUCTURE_RERUNS = 2


def is_infrastructure_failure(exc):
    return any(f"({reason})" in str(exc) or reason in str(exc) for reason in INFRASTRUCTURE_FAILURES)


def wait_for_api(adapter, model, wait_seconds, give_up_seconds, sleep=time.sleep):
    """Pause, then probe the API until a probe passes. False without a probe or after giving up."""
    probe = getattr(adapter, "probe", None)
    if probe is None:
        return False
    waited = 0
    while waited < give_up_seconds:
        sleep(wait_seconds)
        waited += wait_seconds
        if probe(model):
            return True
        print(f"API probe failed after {waited:.0f} s; waiting again", file=sys.stderr, flush=True)
    return False


GIB = 1 << 30


def session_spend(root):
    """Tokens every session under an experiment directory used, read from the per-session usage logs
    on disk (each line is that session's running total), so a host restart loses nothing."""
    raw = charged = sessions = 0
    for log in Path(root).glob("trials/*/sessions/*/token-usage.jsonl"):
        last = None
        for line in log.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and "total_tokens" in entry:
                last = entry
        if last is not None:
            sessions += 1
            raw += last["total_tokens"]
            charged += last.get("charged_tokens", last["total_tokens"])
    return {"raw_tokens": raw, "charged_tokens": charged, "sessions": sessions}


def cell_label(trial):
    """`n02-random_direction-s1605851573-attempt2` -> `n02-s1605851573`."""
    parts = trial.split("-")
    seed = next(part for part in parts[1:] if part.startswith("s") and part[1:].isdigit())
    return f"{parts[0]}-{seed}"


def prior_state(directories, variation_id, infrastructure_id, reuse_other_infrastructure=False):
    """Cells completed and tokens spent by earlier experiment directories of the same design.

    Spend always counts. Completed cells are skipped only when they ran under the same
    infrastructure, or when `reuse_other_infrastructure` says they passed the equivalence check;
    otherwise they run again here. Returns (cells to skip, spend, cells rerun for other infrastructure)."""
    done, spend, rerun = set(), {"raw_tokens": 0, "charged_tokens": 0, "sessions": 0}, set()
    for directory in map(Path, directories):
        plan = json.loads((directory / "plan.json").read_text())
        if plan.get("variation_id") != variation_id:
            raise ValueError(f"{directory} has a different design (variation {plan.get('variation_id')}, "
                             f"this run {variation_id})")
        progress = json.loads((directory / "progress.json").read_text())
        cells = {cell_label(name) for name in progress.get("completed", [])}
        if plan.get("infrastructure_id") == infrastructure_id or reuse_other_infrastructure:
            done |= cells
        else:
            rerun |= cells
        for key, value in session_spend(directory).items():
            spend[key] += value
    return done, spend, rerun - done


# The lead's reading list lives next to the development data: <data>/qr-reading. Every session of
# every design is denied that path; an L5 lead reads only the copy placed in its own workdir, so
# no other seat or design can see the papers.
READING_DIRNAME = "qr-reading"
# Designs in which a seat reads the pack: the L5 leads, and every researcher of the reading control.
READING_DESIGNS = {*LEAD_DESIGNS, "shared_ledger_reading"}


# The pack each reading design reads by default: v1's L5 ran on qr-reading; L5 v2 and its reading
# control read pack v2 (full texts as plain text, notes without our data mapping).
READING_PACKS = {"lead_team": READING_DIRNAME, "lead_team_v2": READING_DIRNAME + "-v2",
                 "shared_ledger_reading": READING_DIRNAME + "-v2"}


def default_reading(data, name=READING_DIRNAME):
    """<data>/<name> (qr-reading unless given) when it exists (not for the generated fixture)."""
    if data == "fixture":
        return None
    path = Path(data).expanduser().absolute() / name
    return path if path.is_dir() else None


def reading_packs(data):
    """Every reading pack in the data folder: <data>/qr-reading and its versions (qr-reading-v2, ...).
    All of them are denied to every session; a seat that reads gets only its own copy."""
    if data == "fixture":
        return ()
    root = Path(data).expanduser().absolute()
    return tuple(sorted(path for path in root.glob(READING_DIRNAME + "*") if path.is_dir())) if root.is_dir() else ()


def reading_sha256(directory):
    """The lead's reading list, by relative path and content."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(directory)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def design_constants(visibility="isolated", reading=None, mix=None):
    """Limits that shape what agents see and how their work counts; part of the variation id.
    Designs above L2 add their own constants; earlier designs' JSON is unchanged."""
    from orchestrator import broker
    from analysis import pool_diagnostic
    extra = {}
    if visibility in broker.LEDGER_DESIGNS:
        extra["ledger"] = ledger.constants()
    if visibility == "review_team":
        extra["review_team"] = review_team.constants()
    if visibility == "lead_team":
        extra["lead_team"] = {**lead_team.constants(), "reading_sha256": reading_sha256(reading) if reading else None}
    if visibility == "lead_team_v2":
        extra["lead_team_v2"] = {**lead_team_v2.constants(),
                                 "reading_sha256": reading_sha256(reading) if reading else None}
    if visibility == "shared_ledger_reading":
        extra["reading"] = {"copy": "every researcher's workdir",
                            "reading_sha256": reading_sha256(reading) if reading else None}
    if mix:
        extra["seats"] = seat_rules.constants(mix)      # a mixed team; one-model designs keep their JSON
    return json.dumps({**extra, 
        "digest_top": broker.DIGEST_TOP, "digest_distinct": broker.DIGEST_DISTINCT,
        "digest_sources": broker.DIGEST_SOURCES, "library_cap": broker.LIBRARY_CAP,
        "digest_posts": broker.DIGEST_POSTS, "board_cap": broker.BOARD_CAP,
        "posts_per_round": broker.POSTS_PER_ROUND, "post_chars": broker.POST_CHARS,
        "my_factors_cap": broker.MY_FACTORS_CAP, "similar_shown": broker.SIMILAR_SHOWN,
        "similar_min": broker.SIMILAR_MIN, "near_copy": broker.NEAR_COPY,
        "pool_max_corr": pool_diagnostic.POOL_MAX_CORR, "continue_min_tokens": CONTINUE_MIN_TOKENS,
        "max_token_sessions": MAX_TOKEN_SESSIONS,
    }, sort_keys=True)


def infrastructure(args, cpu_seconds=10):
    """Settings that change how the machine runs a trial, not what any agent sees. Recorded with an
    id of their own, outside variation_id, so a harness change is visible without splitting designs."""
    record = {
        "active_agents_per_trial": args.max_agents, "factor_workers": args.workers,
        "outstanding_jobs_per_agent": args.outstanding, "trial_queue_cap": args.queue_cap or 2 * args.workers,
        "factor_cpu_seconds_per_day": cpu_seconds, "factor_wall_backstop_seconds": 6 * cpu_seconds,
        "tool_wait_seconds": WAIT_SECONDS,
        "limits": watchdog_limits(args).as_dict(), "workdir_archive_max_file_bytes": ARCHIVE_MAX_FILE_BYTES,
        "min_free_disk_gib": args.min_free_gib,
        "agent_writes": "own workdir only (Claude: Seatbelt deny on temp root, /tmp, home, data; Codex: "
                        ":workspace plus /tmp denied); TMPDIR is the agent's own workdir/.tmp",
    }
    return record, hashlib.sha256(json_bytes(record)).hexdigest()[:16]


def watchdog_limits(args):
    hard = int(args.agent_memory_gib * GIB)
    return Limits(agent_soft=hard // 2, agent_hard=hard, workdir_warn=int(args.workdir_gib * GIB) * 2 // 5,
                  workdir_hard=int(args.workdir_gib * GIB))


def seal(root, trials, *, complete):
    raw = json_bytes(make_manifest(trials)) + b"\n"
    name = "oos-manifest.json" if complete else "oos-manifest.partial.json"
    atomic_bytes(root / name, raw)
    digest = hashlib.sha256(raw).hexdigest()
    atomic_bytes(root / f"{name}.sha256", f"{digest}  {name}\n".encode())
    return digest


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if Path(args.name).name != args.name or args.name in {"", ".", ".."}:
        raise ValueError("Experiment name must be one directory name")
    if min(args.token_budget, args.workers, args.max_agents, args.session_timeout) <= 0 or (
        args.total_tokens is not None and args.total_tokens <= 0
    ):
        raise ValueError("Token budget, worker count, concurrency and timeout must be positive")
    budget_mode = "tokens_total_split" if args.total_tokens else "tokens_per_agent"

    def budget_for(n):
        return args.total_tokens // n if args.total_tokens else args.token_budget
    arms = tuple(sorted(set(args.arms)))
    seeds = tuple(dict.fromkeys(args.seeds))
    mix = seat_rules.parse(args.mix) if args.mix else None
    if mix:
        if args.model is not None:
            raise ValueError("Give --model or --mix, not both: a mixed team's models are the ones --mix lists")
        if args.visibility in {"review_team", *LEAD_DESIGNS}:
            raise ValueError("--mix is for teams of researchers only; a reviewer or lead seat has no model rule yet")
        if args.rates:
            raise ValueError("--rates is for a Codex team; a mixed team uses the default Codex rates for its estimate")
        for n in arms:
            seat_rules.assign(mix, n, 0)  # fails early if the kinds cannot share the seats equally
        args.model, args.provider = seat_rules.label(mix)[0], "mixed"
    elif args.model is None:
        raise ValueError("--model is required (or --mix for a mixed team)")
    for seed in seeds:
        if seed not in PROTOCOL_SEEDS:
            raise ValueError(f"Seed {seed} is not one of the protocol seeds {PROTOCOL_SEEDS}")
    for n in arms:
        assign_directions(args.division, n, seeds[0])  # fails early if a size is not supported
        check_sessions(budget_for(n), args.session_tokens, args.rounds, args.cached_weight)
    shared_reading = default_reading(args.data)
    if args.visibility in READING_DESIGNS:
        if args.visibility in LEAD_DESIGNS and min(arms) < 2:
            raise ValueError("A lead team needs at least two seats: --arms 2 or more (one lead, the rest engineers)")
        if args.reading is None:
            args.reading = default_reading(args.data, READING_PACKS[args.visibility])
        if args.reading is None or not args.reading.is_dir() or not any(p.is_file() for p in args.reading.rglob("*")):
            raise ValueError(f"This design reads its papers from <data>/{READING_PACKS[args.visibility]} (or --reading DIR): "
                             "a directory with the papers and notes")
        args.reading = args.reading.expanduser().absolute()
    elif args.reading is not None:
        raise ValueError(f"--reading is only for --visibility {', '.join(sorted(READING_DESIGNS))}")
    # Denied to every session in every design; a seat that reads gets a copy in its own workdir.
    hidden = tuple(dict.fromkeys(p for p in (shared_reading, *reading_packs(args.data), args.reading)
                                 if p is not None))
    if args.visibility in {"review_team", *LEAD_DESIGNS} and args.selection != "team_union":
        raise ValueError(f"--visibility {args.visibility} selects with team_union (vetoes and the lead's pick are "
                         "built on it); --selection nominations is not supported there")
    if args.visibility == "review_team" and min(arms) < 2:
        raise ValueError("A review team needs at least two seats: --arms 2 or more (one reviewer, the rest researchers)")
    if args.visibility != "isolated" and args.rounds < 2:
        raise ValueError("A shared design needs at least two rounds: teammates' work is shared between rounds")
    if not 0 < args.cached_weight <= 1:
        raise ValueError("--cached-weight must be in (0, 1]")
    root = output / "token-experiments" / args.name
    if root.exists():
        raise ValueError(f"Experiment directory already exists: {root}")
    if args.transport == "app-server":
        raise ValueError("The app-server transport writes no per-session usage log, so the spend ledger and cap "
                         "cannot see it; use --transport exec or claude")
    if not mix and args.transport == "claude":
        args.provider = "claude"
    elif not mix and args.provider == "claude":
        args.transport = "claude"
    rates = json.loads(args.rates) if args.rates else DEFAULT_RATES
    if mix:
        transport = seat_rules.label(mix)[1]
        by_transport = {}
        for model, kind in mix:
            if kind not in by_transport:
                by_transport[kind] = (MeteredClaudeAdapter(timeout=args.session_timeout, effort=args.effort) if kind == "claude"
                                      else MeteredCodexExecAdapter(rates=rates, timeout=args.session_timeout, effort=args.effort))
                by_transport[kind].probe_model = model      # the read guard's probe runs each transport with a model of its own
        adapter = seat_rules.SeatAdapter(by_transport)
        rates = {model: PRICES.get(model) if kind == "claude" else rates for model, kind in mix}
    elif args.provider == "claude":
        if args.rates:
            raise ValueError("--rates is for Codex; Claude sessions report their own list-price cost")
        transport = "claude"
        adapter = MeteredClaudeAdapter(timeout=args.session_timeout, effort=args.effort)
        rates = PRICES.get(args.model)
    else:
        transport = args.transport
        adapter_class = MeteredCodexExecAdapter if args.transport == "exec" else MeteredCodexAdapter
        adapter = adapter_class(rates=rates, timeout=args.session_timeout, effort=args.effort)
    runtime = adapter.check_ready(mix or (args.model,))
    evaluator = load_engine(args.data, output, verify=True, sandbox=True, protect=args.protect)
    store = evaluator.market.stores[0]
    protect = read_guard.protect_paths(args.protect, store.root, output)
    if protect:
        # Both layers checked before any cell: a probe on the real launch path must fail to read
        # every protected path and pass its controls, or nothing starts.
        def guard(one):
            return read_guard.check(one, protected_paths(output, (*protect, *hidden)), store.root,
                                    store.root / sorted(store.checksums)[0], account_paths=protect,
                                    allow_readable_account=args.allow_readable_protect)
        if mix:
            # Every transport of a mixed team has its own sandbox, so each must pass the probe.
            runtime["read_guard"] = {"by_transport": {kind: guard(one) for kind, one in adapter.adapters.items()}}
        else:
            adapter.probe_model = args.model
            runtime["read_guard"] = guard(adapter)
    clock = check_development(evaluator)

    prompt_hash = prompt_sha256(args.visibility)

    def settings_for(seed, n):
        return Settings(
            protocol=PROTOCOL, model=args.model, reasoning_effort=args.effort, transport=transport,
            budget_mode=budget_mode, budget_per_agent=budget_for(n),
            division={"lead_team": "lead_cards", "lead_team_v2": "lead_programmes"}.get(args.visibility, args.division),
            visibility=args.visibility,
            selection={"lead_team": "lead_pick", "review_team": "team_union_after_vetoes",
                       "lead_team_v2": "team_union_final_lead_pick_secondary"}.get(
                args.visibility, SELECTIONS[args.selection]),
            prompt_sha256=prompt_hash, n=n, seed=seed, budget_total_tokens=args.total_tokens or 0,
            cached_input_weight=args.cached_weight, session_token_cap=args.session_tokens or 0,
            selection_pool_cap=args.pool_cap if args.selection == "team_union" else 0, rounds=args.rounds,
            design_constants=design_constants(args.visibility, args.reading, mix),
        )

    def seats_for(seed, n):
        return seat_rules.assign(mix, n, PROTOCOL_SEEDS.index(seed)) if mix else None

    variation = settings_for(seeds[0], arms[0]).variation_id
    infra, infra_id = infrastructure(args, evaluator.timeout)
    prior_done, prior_spend, prior_rerun = prior_state(args.prior, variation, infra_id, args.reuse_prior_cells)
    design = plan_cells(args.name, seeds, arms, args.order)
    skip = set(args.skip_cells) | (prior_done & {f"n{n:02d}-s{seed}" for seed, n in design})
    cells = skip_cells(design, skip)
    if not cells:
        raise ValueError("Every cell is skipped")
    allocated = sum(budget_for(n) * n for _, n in cells)
    # Default cap: what earlier attempts spent, the allocation with a quarter's margin, and room for one
    # full rerun of the largest cell (an API failure late in a cell spends most of its budget).
    largest = max(budget_for(n) * n for _, n in cells)
    spend_cap = args.spend_cap or int(prior_spend["charged_tokens"] + 1.25 * allocated + largest)
    root.mkdir(parents=True)
    (root / "settings").mkdir()

    plan = {
        "protocol": PROTOCOL, "model": args.model, "reasoning_effort": args.effort, "division": args.division,
        "agents": arms, "seeds": seeds, "order": [f"n{n:02d}-s{seed}" for seed, n in cells],
        "provider": args.provider, "budget_mode": budget_mode, "skipped_cells": sorted(skip),
        "prior_experiments": [str(Path(d).resolve()) for d in args.prior], "prior_spend": prior_spend,
        "prior_cells_rerun_for_other_infrastructure": sorted(prior_rerun),
        "prior_cells_reused_across_infrastructure": bool(args.reuse_prior_cells and args.prior),
        "spend_cap_charged_tokens": spend_cap,
        "infrastructure": infra, "infrastructure_id": infra_id,
        "token_budget_per_agent": {n: budget_for(n) for n in arms},
        "total_allocated_tokens": allocated,
        "token_count": f"input + output; a cached input token counts {args.cached_weight:g}",
        "cached_input_weight": args.cached_weight, "session_token_cap": args.session_tokens,
        "selection": SELECTIONS[args.selection], "selection_pool_cap": args.pool_cap,
        "interrupt_headroom": "128000 plus twice peak single-request input at the cached weight, capped at the budget",
        "model_session_concurrency": args.max_agents, "factor_workers": args.workers,
        "launch_policy": "each agent starts after the previous agent's first metered response; at most "
                         "model_session_concurrency agents of a trial at once, the same for every team size",
        "session_timeout_seconds": args.session_timeout, "transport": transport,
        "rates_for_estimate": rates, "prompt_sha256": prompt_hash,
        "rerun_rule": {"infrastructure_failures": INFRASTRUCTURE_FAILURES, "reruns_per_cell": INFRASTRUCTURE_RERUNS,
                       "probe_every_seconds": args.breaker_wait, "give_up_hours": args.breaker_hours},
        "variation_id": variation,
        "evaluation": "development CV",
        "development_id": evaluator.market.id, "model_id": evaluator.model.id,
        "clock_check": clock, "runtime": runtime,
    }
    if mix:
        plan["mix"] = {**seat_rules.constants(mix),
                       "seats": {f"n{n:02d}-s{seed}": {agent: model for agent, (model, _) in seats_for(seed, n).items()}
                                 for seed, n in cells}}
    if hidden:
        plan["reading"] = {"lead_copy_from": str(args.reading) if args.visibility in LEAD_DESIGNS else None,
                           "hidden_from_sessions": [str(path) for path in hidden]}
        if args.visibility == "shared_ledger_reading":
            plan["reading"]["researcher_copy_from"] = str(args.reading)
    write_json(root / "plan.json", plan)
    completed, failed, attempts = [], {}, {}
    digest = None
    stopped = None
    for seed, n in cells:
        base = f"n{n:02d}-{args.division}-s{seed}"
        settings = settings_for(seed, n)
        seats = seats_for(seed, n)
        seat_models = {agent: model for agent, (model, _) in seats.items()} if seats else None
        write_json(root / "settings" / f"{base}.json", {**settings.as_dict(), "settings_id": settings.settings_id,
                                                        "variation_id": settings.variation_id,
                                                        **({"seat_models": seat_models} if seats else {})})
        for attempt in range(1, INFRASTRUCTURE_RERUNS + 2):
            name = base if attempt == 1 else f"{base}-attempt{attempt}"
            directory = root / "trials" / name
            spent = session_spend(root)
            total_charged = spent["charged_tokens"] + prior_spend["charged_tokens"]
            write_json(root / "ledger.json", {"this_experiment": spent, "prior_experiments": prior_spend,
                                             "charged_tokens_total": total_charged, "spend_cap": spend_cap})
            if total_charged + budget_for(n) * n > spend_cap:
                stopped = (f"spend cap: {total_charged} charged tokens spent, the next cell may use "
                           f"{budget_for(n) * n}, cap {spend_cap}")
                break
            free = shutil.disk_usage(output).free
            if free < args.min_free_gib * GIB:
                stopped = f"disk: {free / GIB:.0f} GiB free, below {args.min_free_gib} GiB"
                break
            write_json(root / "progress.json", {"active": name, "completed": [trial.name for trial in completed],
                                               "failed": failed, "attempts": attempts, "manifest_sha256": digest})
            print(f"Starting {name} with {n} model sessions", flush=True)
            config = Trial(structure="token_team", n=n, rounds=args.rounds, workers=args.workers,
                           researcher_model=args.model, lead_model=args.model, seed=seed, division=args.division)
            scheduler = Scheduler(config, evaluator, adapter.for_cell(seats) if seats else adapter, directory,
                                  jobs=min(n, args.max_agents), seat_models=seat_models,
                                  token_budget=budget_for(n), protected_paths=protected_paths(output, (*protect, *hidden)),
                                  cached_weight=args.cached_weight, session_tokens=args.session_tokens,
                                  selection=args.selection, pool_cap=args.pool_cap,
                                  max_outstanding=args.outstanding, queue_cap=args.queue_cap or 2 * args.workers,
                                  limits=watchdog_limits(args), visibility=args.visibility, reading=args.reading)
            try:
                report = scheduler.run()
            except Exception as exc:
                infra_failure = is_infrastructure_failure(exc)
                status = "failed_infrastructure" if infra_failure else "failed"
                failed[name] = str(exc)[:500]
                attempts.setdefault(base, []).append({"trial": name, "status": status})
                append_registry(root / "registry.csv", args.name, name, settings, status=status,
                                infrastructure_id=infra_id)
                print(f"{name} failed ({status}). {exc}", file=sys.stderr, flush=True)
                if not infra_failure:
                    break   # an agent's own failure: the cell stays failed, the sweep goes on
                if attempt > INFRASTRUCTURE_RERUNS or not wait_for_api(adapter, args.model, args.breaker_wait,
                                                                       args.breaker_hours * 3600):
                    stopped = f"{name}: infrastructure failure, API not back or reruns used up"
                    break
                print(f"API probe passed; rerunning {base}", flush=True)
            else:
                attempts.setdefault(base, []).append({"trial": name, "status": "ok"})
                completed.append(directory)
                digest = seal(root, completed, complete=len(completed) == len(cells))
                append_registry(
                    root / "registry.csv", args.name, name, settings, status="ok",
                    total_tokens=report["total_tokens"], charged_tokens=report.get("charged_tokens"),
                    dev_cv_pnl_bps=report["cv"]["pnl_bps"],
                    dev_cv_se_bps=report["cv"]["se_bps"], baseline_cv_pnl_bps=report["baseline"]["cv_pnl_bps"],
                    manifest_sha256=digest, infrastructure_id=infra_id, **report["infrastructure_events"],
                )
                print(f"{name} completed. {report['total_tokens']} tokens, CV {report['cv']['pnl_bps']:.4f} bps/day",
                      flush=True)
                break
        if stopped:
            print(f"Sweep stopped. {stopped}", file=sys.stderr, flush=True)
            break
    complete = len(completed) == len(cells)
    spent = session_spend(root)
    write_json(root / "ledger.json", {"this_experiment": spent, "prior_experiments": prior_spend,
                                     "charged_tokens_total": spent["charged_tokens"] + prior_spend["charged_tokens"],
                                     "spend_cap": spend_cap})
    write_json(root / "progress.json", {
        "active": None, "completed": [trial.name for trial in completed], "failed": failed,
        "attempts": attempts, "stopped": stopped, "complete": complete, "manifest_sha256": digest,
    })
    print(root, flush=True)
    return 0 if complete else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", help="Chosen at run time; recorded in every settings row")
    parser.add_argument("--mix", nargs="+", metavar="MODEL:TRANSPORT",
                        help="A mixed team in place of --model: each kind gets an equal share of the seats, for example "
                             "gpt-6.2-sol:exec claude-opus-5-5:claude (orchestrator/seats.py has the seat rule)")
    parser.add_argument("--effort", default="high", help="Model reasoning effort, recorded with the model")
    parser.add_argument("--division", choices=DIVISIONS, default="random_direction")
    parser.add_argument("--arms", nargs="+", type=int, choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=PROTOCOL_SEEDS[:3],
                        help="Replicate seeds, taken in order from PROTOCOL_SEEDS")
    parser.add_argument("--order", choices=("randomized", "as_listed"), default="randomized")
    parser.add_argument("--provider", choices=("codex", "claude"), default="codex")
    parser.add_argument("--skip-cells", nargs="*", default=[], metavar="nNN-sSEED",
                        help="Cells an earlier experiment of the same design completed; the rest run in this one")
    parser.add_argument("--token-budget", type=int, default=1_800_000, help="Tokens per agent")
    parser.add_argument("--total-tokens", type=int,
                        help="Fixed team total split equally: each agent gets total / N (overrides --token-budget)")
    parser.add_argument("--cached-weight", type=float, default=1.0,
                        help="How much a cached input token counts against the budget (1 = v2.1 counting; "
                             "about 0.1 tracks price)")
    parser.add_argument("--session-tokens", type=int,
                        help="Cap per session; the agent then continues in a fresh session from its notes")
    parser.add_argument("--selection", choices=tuple(SELECTIONS), default="team_union")
    parser.add_argument("--visibility", choices=VISIBILITIES, default="isolated",
                        help="isolated (L0), shared_library (L1: team snapshot and marginal scores), shared_board "
                             "(L2: L1 plus the research board); shared designs need --rounds above 1")
    parser.add_argument("--rounds", type=int, default=1,
                        help="Synchronized rounds: each agent's budget is split evenly, and the team library "
                             "is merged between rounds")
    parser.add_argument("--pool-cap", type=int, default=POOL_CAP,
                        help="team_union: most candidates entering the greedy step")
    parser.add_argument("--breaker-wait", type=float, default=300,
                        help="Seconds between API probes after an infrastructure failure")
    parser.add_argument("--breaker-hours", type=float, default=12,
                        help="Give up and stop the sweep after this long without a passing probe")
    parser.add_argument("--rates", help="JSON rates per million tokens, only for the dollar estimate")
    parser.add_argument("--workers", type=int, default=2, help="Factor scoring worker processes")
    parser.add_argument("--max-agents", type=int, default=2,
                        help="Agents of a trial running at once, the same for every team size; the others wait")
    parser.add_argument("--outstanding", type=int, default=2, help="Scoring jobs one agent may have queued or running")
    parser.add_argument("--queue-cap", type=int, help="Scoring jobs a trial may have queued or running (2 x workers)")
    parser.add_argument("--agent-memory-gib", type=float, default=4,
                        help="Private memory an agent's process tree may hold; its largest process is killed above")
    parser.add_argument("--workdir-gib", type=float, default=5,
                        help="Workdir size above which the agent's scoring requests are refused until it cleans up")
    parser.add_argument("--min-free-gib", type=float, default=50, help="Do not start a cell with less free disk")
    parser.add_argument("--spend-cap", type=int,
                        help="Charged tokens the sweep may spend, prior experiments included (default: prior spend "
                             "+ 1.25 x allocated + one rerun of the largest cell)")
    parser.add_argument("--prior", nargs="*", default=[], metavar="EXPERIMENT_DIR",
                        help="Earlier experiment directories of the same design: their spend counts against "
                             "the cap, and their completed cells are skipped if they ran on the same infrastructure")
    parser.add_argument("--reuse-prior-cells", action="store_true",
                        help="Also skip prior cells run on other infrastructure (only after the equivalence check)")
    parser.add_argument("--protect", nargs="+", default=[], metavar="PATH",
                        help="Paths no agent or factor may read (the data lake, other price files). The sweep "
                             "refuses to start unless a probe on the real launch path cannot read them")
    parser.add_argument("--allow-readable-protect", action="store_true",
                        help="Start even though this account can read --protect paths (sandbox layer only). "
                             "Without it the sweep must run under a trial account that cannot read them")
    parser.add_argument("--reading", type=Path,
                        help="Lead team only: directory of papers and notes copied into the lead's workdir")
    parser.add_argument("--session-timeout", type=int, default=3600)
    parser.add_argument("--transport", choices=("app-server", "exec", "claude"), default="exec",
                        help="One transport for every cell of an experiment: Codex app-server or exec, or "
                             "Claude Code (same as --provider claude)")
    try:
        return run(parser.parse_args(argv))
    except (DispatchError, ValueError, OSError) as exc:
        print(f"qr token sweep: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
