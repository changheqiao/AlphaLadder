# Team-scaling protocol v2 (v2.1 adds continuation sessions, fixed-total budgets and Claude; v3 at the end)

How every team-scaling run is set up, what each agent is told, what the seed changes, and how
each variation is recorded. It replaces the setup of the 2026-11-25 pilot,
which this protocol treats as pilot P0.

## What was wrong in the pilot

1. **Team size moved with topics.** Agent i got the i-th of eight fixed directions. N = 2 got
   trend and reversal, N = 4 added volume and sector, and so on, so a difference between sizes
   could come from the topics, not from the number of agents.
2. **N = 16 repeated N = 8.** With eight directions, the 16-agent team ran each topic twice.
3. **The brief revealed the team.** Agent IDs such as `r16` tell an agent the team has at least
   16 members.
4. **No replicates, no seed.** One run per size; the seed field was 0 and changed nothing.
5. **Mixed transports.** N = 2 ran through App Server, larger teams through `codex exec`.

## What every agent is told

All agents in all cells get the same three texts. Only four brief fields differ between them.

1. **Prompt:** [`orchestrator/prompts/token_team.md`](../../orchestrator/prompts/token_team.md),
   word for word. It does not mention team size and is the same for N = 1 and N = 16.
2. **Task:** [`orchestrator/prompts/TASK.md`](../../orchestrator/prompts/TASK.md), copied into the
   workdir with `example_factor.py` and the ten files in `baseline_factors/`.
3. **Brief:** JSON appended to the prompt, with exactly these keys:

```json
{
  "direction": "Intraday trend over several windows: open to 14:59 and the last 30, 60 and 120 minutes",
  "research_seed": 3057845562,
  "token_budget": 1800000,
  "baseline": {"factors": "baseline_factors/ (ten files)", "cv_pnl_bps": 1.2416, "cv_se_bps": 0.59, "cv_ic": 0.02}
}
```

No agent number, no team size, no replicate seed. Both the prompt and TASK.md tell agents
they are doing quantitative research on noisy data and must guard against overfitting
(reasons first, simple factors, stability across folds, counting their own tries). `prompt_sha256` in each settings row is the
hash of the prompt and TASK.md as sent, so any later wording change is a new variation.

## How work is divided (`division`)

The pool has 16 directions ([`orchestrator/directions.py`](../../orchestrator/directions.py)):
trend, reversal, range, VWAP, volume surprise, order-flow proxies, volatility, return shape,
overnight gap, multi-day returns, last-hour seasonality, sector-relative moves, market
co-movement, liquidity, size, cross-sectional transforms.

- **`random_direction`** (main): each replicate seed shuffles the pool once, and a team of N
  takes the first N. So within one seed the teams are nested (the N = 2 team is the first two
  members of the N = 4 team, and so on), and no team up to 16 repeats a direction. Across seeds
  every direction is equally likely at every size.
- **`open`** (control): no direction for anyone. Agents differ only by research seed and sampling.

## What the seed changes

A replicate is not a plain rerun. Each replicate seed changes:

1. **which directions are drawn and in what order** (for seed 1605851573 the first four are trend,
   sector, size, VWAP; for 1345513058, transforms, VWAP, sector, volume surprise; for 1571619193,
   co-movement, seasonality, volume surprise, multi-day);
2. **each agent's research seed**, which the prompt asks the agent to use for its own random
   choices;
3. the model's own sampling, which no seed controls.

The seeds were drawn once at random on 2026-11-25 and fixed in
[`orchestrator/token_sweep.py`](../../orchestrator/token_sweep.py) as `PROTOCOL_SEEDS`:
1605851573, 1345513058, 1571619193, 2125871766, 829773445, 1256563036. Replicates use them in
this order. The launcher refuses any other seed, so seeds cannot be picked after seeing results.

**Why nested teams within a seed:** comparing N = 4 with N = 8 under the same seed holds the
first four directions fixed and adds four, so the difference measures what the extra agents add.
Averaging over seeds removes the dependence on which directions came first.

## Held fixed in every cell

The development store and its validation windows (311 sessions, 2025-05-01 to 2026-07-31),
the fixed LightGBM, the ten-factor baseline, the factor sandbox, the selection rule (agent
nominations, best single factor if an agent nominates nothing, then fixed greedy CV), one
transport per experiment (`exec` by default), and the launch policy (each agent starts after
the previous one's first metered response, at most 8 at once).

## Chosen at run time and recorded

The model, its reasoning effort and the transport are chosen when a run starts, wherever there
is quota. Each is part of the settings, so a different model is a different variation, never
silently mixed into another one.

## Recording every variation

- `settings/<trial>.json`, written before each cell starts: protocol, model, reasoning effort,
  transport, budget mode and budget per agent, division, visibility, selection rule, prompt
  hash, N and seed, plus `settings_id` (exact settings) and `variation_id` (everything except N
  and seed, so all sizes and replicates of one variation share it).
- `registry.csv` in the experiment directory: one row per cell with its settings, status,
  tokens, development CV and its standard error, the baseline's CV and the manifest hash.
  When an experiment is recorded in `docs/experiments/`, its rows are appended to
  [`registry.csv`](registry.csv) here.
- `plan.json`: the whole experiment, including the cell order actually used.

**Cell order** is shuffled once by the experiment name and recorded, so time of day, quota and
machine load do not line up with team size or seed.

## Continuation sessions (v2.1)

A session ends when the model decides it is done, so a budget alone is only a cap. In v2.1, when
an agent's session ends on its own with at least 250,000 tokens left and it did some tool work,
the same agent continues in a fresh session: same workdir, the tokens left as its budget, and a
`continuation` field in the brief (session number, tokens used so far, its own factors with
scores, its current nomination). A nomination locks only the session that made it; a later
session may replace it. At most 40 sessions per agent. Realized tokens per agent are logged
(`agent_done`). This is what makes large budgets real spend, which E3 needs.

The Codex run started from `24f864a` is v2 (one session per agent). Its settings rows say
`team-scaling-v2`, and v2.1 rows say `team-scaling-v2.1`, so the two are never pooled.

## Experiments

B = 1,800,000 tokens per agent; the pilot used about 86% of what it allocated.

| Exp | Purpose | Division | N | Seeds | Budget per agent | Agents | Tokens allocated |
|---|---|---|---|---|---|---|---|
| E1 | main curve, fixed budget per agent | random_direction | 1, 2, 4, 8 | first 3 | B | 45 | 81M |
| E1+ | extend the main curve | random_direction | 16 | first 3 | B | 48 | 86M |
| E2 | does division matter? | open | 4, 8 | first 3 | B | 36 | 65M |
| E3 | fixed total = 16 agents' tokens, split over N | random_direction | 1, 2, 4, 8, 16 | first 3 | 16B / N | 93 | 86M per seed, 259M total |

E3 holds the team total at 16 × 1.8M = 28.8M tokens: one agent gets 28.8M, two get 14.4M each,
four 7.2M, eight 3.6M, sixteen 1.8M. Its N = 16 cell equals E1+'s. E1 against E3 separates "more
agents" from "more tokens": E1 adds tokens with every agent, E3 does not. Run E3 with
`--total-tokens 28800000`; the registry rows carry `budget_mode = tokens_total_split` and
`budget_total_tokens`, and all its sizes share one `variation_id`. One seed of E3 can take many
hours, because the single agent works through 28.8M tokens in a row.

## Commands

The model is chosen at run time. Codex:

```sh
git pull && make test
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e1-<model>-<date> \
  --provider codex --model <model> --effort high --arms 1 2 4 8 --transport exec
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e2-<model>-<date> \
  --provider codex --model <model> --effort high --division open --arms 4 8 --transport exec
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e3-<model>-<date> \
  --provider codex --model <model> --effort high --arms 1 2 4 8 16 --total-tokens 28800000 --transport exec
```

Claude: agents run with `HOME` set to their workdir, so they cannot use the login in your home
directory. Create a long-lived token once with `claude setup-token` and export it as
`CLAUDE_CODE_OAUTH_TOKEN` in the shell that starts the run (or set `ANTHROPIC_API_KEY` to bill
an API account). The launcher refuses to start without one.

```sh
export CLAUDE_CODE_OAUTH_TOKEN=...   # from claude setup-token
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e1-claude-sonnet-<date> \
  --transport claude --model claude-sonnet-5-5 --effort high --arms 1 2 4 8   # same as --provider claude
```

Seeds default to the first three protocol seeds; add `--seeds 1605851573` to run only the first.
A fourth replicate adds `--seeds 2125871766` in a new experiment directory. Use a separate
`--name` (and preferably `--output`) for each provider when two runs share a machine; they then
share only the CPU for factor evaluation, which changes wall time, not results.

Claude teams use `--transport claude` (Claude Code in print mode, metered from its stream with the
same token count and interrupt rule as Codex). The launcher's environment needs
`CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`; agents run with their workdir as HOME.

```sh
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e1-sonnet55-<date> \
  --model claude-sonnet-5-5 --effort high --division random_direction --arms 1 2 4 8 --transport claude
```

A sweep that stopped early continues in a new experiment directory with the same settings and
`--skip-cells` listing the cells already completed (for example `n01-s1605851573`); the other
cells keep their randomized order, and the plan records the skipped cells.

## Analysis

- Per cell: development CV PnL with its standard error, total tokens, accepted factors, the
  nominations and the greedy set.
- Per N: mean over seeds, with every seed shown. Size comparisons are paired by seed, because
  the teams of one seed are nested.
- Development CV is in-sample: agents and the greedy step both select on it. A size effect
  counts only on held-out data: November 2026 for pilots, the sealed August to October period
  once, at the end, for the final sweep.
- The noise reference (best of K random factors on the same CV) is drawn next to each cell's
  K, so the in-sample inflation from searching more is visible.

## Protocol v3: letting agents produce (2026-11-26)

The Codex v2 run (93 agents)
showed the harness, not the task, limiting output:

| Finding in v2 | Cause | v3 change |
|---|---|---|
| 94.8% of each agent's 1.56M tokens were cached re-reads; median output 18.9k tokens, a few dozen tool calls | the budget counted a cached input token like a fresh one | `--cached-weight` (cached input counts w; about 0.1 tracks price) and `--session-tokens` (short sessions, continued from `NOTES.md`) |
| 38 of 93 agents stopped on their own with budget left | "beat the baseline" and "finish with qr-select"; a nomination locked the session | the prompt asks for the best set with the whole budget, no finish line; nominations never lock and the latest counts |
| 46 of 93 never nominated; final sets held 2 to 6 factors | only nominations entered selection | `team_union` selection: every accepted factor is a candidate |
| 52% of accepted factors had \|corr\| > 0.7 with an earlier one; baseline files resubmitted | isolated agents could not see what they repeated | submit and quick results list the closest own and baseline factors and flag near-copies (\|corr\| >= 0.9) |
| about 3 to 4 scratch analyses per agent; 85% of factors used only `today()` | the only test of an idea was a full submit; reading the store meant parsing memmaps | `qr-quick` (IC, rank IC, direct PnL with standard errors, by fold, no model) and `qr-python` with `qrbase.research` (panels with the target); TASK.md names the unused data calls |

Visibility stays `isolated`: agents still cannot see each other's factors. A shared library is
the next variable to test, not part of v3.

**Counting.** `charged = input - (1 - w) x cached input + output`. The meter stops a session when
charged + headroom reaches its budget, with headroom `128,000 + 2 w x peak input`. One request that
misses the cache may overshoot by `(1 - w) x peak input` before the session counts as over budget.
With w = 1 every rule is exactly v2.1's. Raw tokens are still recorded (`total_tokens`) next to
the charged count (`charged_tokens`). At w = 0.1 a v2 agent's 1.56M raw tokens are about 0.23M
charged, so the same charged budget buys several times the real spend: pick budgets in charged
tokens with that in mind.

**Session cap.** With `--session-tokens C` each session gets at most C; when the cap stops it and
the agent has at least 250,000 tokens left, it continues in a fresh session (`continuation.previous_session_ended
= "session_cap"`). The launcher refuses a plan that would need more than 100 sessions per agent.

**Selection (`team_union`).** All accepted factors of the team; nominated ones enter first, the
rest by single-factor CV, skipping any with \|corr\| > 0.9 to one already in, up to `--pool-cap`
(48); then the fixed greedy CV, scored in parallel over the factor workers. The v2 rule
(nominations only) is still computed and saved as `nomination_greedy` in `selection.json`, so each
cell shows what the wider pool added. `--selection nominations` reproduces v2. The greedy step
searches more candidates, so its in-sample CV is more inflated; the held-out score decides.

**Recorded.** `settings` gains `cached_input_weight`, `session_token_cap` and
`selection_pool_cap`; `registry.csv` gains `charged_tokens`; `prompt_sha256` now also covers
`qrbase/research.py`. Protocol name `team-scaling-v3`, never pooled with v2 or v2.1 rows.

**Timing.** Before the first v3 run, measure on the agent host:

```sh
python3 -m analysis.bench --data /path/to/qr-scale-data --workers 6 --sandbox
```

It prints factor computation, CV fits, qr-quick and the greedy time for pool caps 24, 48 and 96.

**Example (fixed total over N = 1, 2, 4, 8):**

```sh
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name e4-<model>-<date> \
  --provider codex --model <model> --effort high --arms 1 2 4 8 \
  --total-tokens <T> --cached-weight 0.1 --session-tokens 600000 --transport exec
```

### Claude session isolation and the circuit breaker (v3)

An agent that kills processes by name can reach programs outside its own session, so v3 adds,
for both Claude adapters:

- **Session sandbox.** Each CLI session runs under `sandbox-exec` with
  `qrbase.sandbox.session_profile`: signals reach only processes in the same session, and
  `session.protected_paths` (run outputs, other agents' workdirs) cannot be read or written. The
  network stays open for the API and the broker. Paid Claude runs refuse to start without it.
  The plan records the profile hash (`runtime.session_sandbox`).
- **Deny rule.** `--disallowedTools "Bash(pkill *),Bash(killall *)"`; `kill <pid>` still works.
- **Guard hits.** Refused tool calls (`permission_denials`) and sandbox refusals ("Operation not
  permitted" in tool results) are counted per session (`session_ended.guard`, `guard_hit` events).

All three add no prompt tokens, so they do not change what an agent reads. `TaskStop`, Claude
Code's built-in sandbox and `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB` are deliberately not used.

**Rerun rule, fixed before any run.** A session ending with no model response, a rate limit, a
routing failure or an API error (`api_error`, such as the 403) is an infrastructure failure. The
sweep then pauses, probes the API with one tiny request every `--breaker-wait` seconds (300), and
reruns that cell as `<cell>-attempt2` once a probe passes, at most twice; after `--breaker-hours`
(12) without a passing probe it stops. A cell an agent failed is never rerun. Every attempt is in
`progress.json` (`attempts`) and `registry.csv` (`failed_infrastructure`, `failed`, `ok`). The
Codex adapters have no probe yet, so for them the sweep stops at an infrastructure failure, as
before.

Protected paths now also cover `docs/experiments` and `.git`: archived manifests and the history
hold earlier runs' factor code with scores. The rest of the repository stays readable, since the
qr- tools and `qr-python` import it. A timed-out session continues only if it did tool work.

**Workdir archive.** The copy of each agent's workdir kept with every session leaves out
`__pycache__` and any file above 1 MiB, and lists those in `skipped_files.json` (path and size).
Agents' data dumps had grown the Opus E1 run directory to 47 GB. Nothing reads the copy, so this
does not change the experiment; it is in place before the first v3 cell.

Not covered: agents can still reach the internet and read the CLI credential, writes outside the
protected paths are not confined, and whether Codex's own sandbox confines signals is untested.

### Running safely at any team size (phase 1, 2026-11-26)

An 8-agent fixed-total trial on the agent host lost two attempts (29.1M tokens, no score): the host
rebooted once, scoring timed out 20 and 10 times, the queue reached 103 jobs (median wait 5.3 min),
and swap reached 8 GiB. The 10-second factor limit was wall-clock time and included sending the
data, so a busier machine refused more factors, which biased large teams down. Phase 1 makes every
agent see the same machine whatever the team size, and bounds what a trial can use:

| What | Rule (default) |
|---|---|
| Agents running at once | `--max-agents 2` for every team size; the others wait. In isolated mode agents never see each other, so running them in turns does not change what a team can find |
| Scoring workers | `--workers 2` |
| Scoring admission | each agent at most `--outstanding 2` jobs queued or running, the trial at most `--queue-cap` (2 x workers); beyond that a tool answers "busy" at once, not counted as a try |
| Tool waits | `--wait` returns within 90 s with "still queued" (Claude Code gives up on a shell command at 120 s) |
| Factor time limit | 10 s of the worker's CPU time per day; data transfer and machine load do not count. Wall time is a 60 s backstop |
| Agent memory | an agent's process tree may hold `--agent-memory-gib 4` of its own memory (logged at half); above it its largest process is killed, the session goes on. Own memory is the macOS phys_footprint: pages of the read-only data mapping are shared by every reader and do not count, a copy of the data does. A process that cannot be measured counts for nothing (`memory_unmeasured`, logged once) |
| Host memory | below 15% available, or swap growing 1 GiB in 10 min: scoring pauses ("busy") and no session starts; below 7% the largest agent process is killed; resumes after 60 s above 25% |
| Workdir | above `--workdir-gib 5` the agent's scoring requests are refused until it deletes files (logged at 2 GiB); the archive copy skips files above 1 MiB |
| Disk | no cell starts with less than `--min-free-gib 50` free |
| Spend | `ledger.json` sums every session's usage log on disk, so a reboot loses nothing; no attempt starts if spend plus its allocation would pass `--spend-cap` (prior spend + 1.25 x allocated + one rerun of the largest cell) |
| Restart | `--prior DIR ...` names earlier experiment directories of the same design (same `variation_id`, checked): their spend counts against the cap, and their completed cells are skipped only if they ran on the same `infrastructure_id`; otherwise they run again, unless `--reuse-prior-cells` says they passed the equivalence check |
| Long pause | a host-memory pause longer than 30 min ends the cell as `host_pressure`, an infrastructure failure the breaker reruns. Every cell records `busy_refusals`, `guard_kills` and `pause_seconds` (summary and registry) |

These settings change how the machine runs a trial. Agents see them only as "busy" and "still
queued" answers and as killed commands, which the per-cell counts record. They are recorded
as `plan.json` `infrastructure` with its own `infrastructure_id` (also a registry column), outside
`variation_id`. Results from different infrastructure ids are pooled only after the equivalence
check in the scale-up review: identical daily CV when their factor sets are rescored, no
load-related refusals, same model, prompt and budget.

The agent host needs `psutil` (`pip install -e .` installs it).

**Check on the agent host before the first sweep.** `watchdog_started` lists the limits and
`memory_metric`, which must be `phys_footprint`; a `memory_unmeasured` guard event names processes
the agent limit could not see. Until 2026-11-26 the guard read psutil's USS, which macOS refuses
to non-root callers for every process, and fell back to RSS. RSS holds every page of the 2.1 GiB
data mapping a script has read, so two scripts reading the whole store passed 4 GiB: in its first
50 minutes the L0-L2 smoke cell (`e3-partitioned-l0-l2-20261126-smoke`) killed r01's scripts 22
times, scripts holding 0.15-0.42 GiB each of their own, with no host pause and 41% of RAM free.
Cells run before the fix have another `infrastructure_id`, so `--prior` reruns them. Sample idle `psutil.virtual_memory()` and swap on the agent host before
trusting the 15%, 7% and 25% thresholds. `analysis.bench` should be run with `--workers 2`, the new
default.

**Agent writes (isolation).** Each agent may write only its own workdir. Its `$TMPDIR` is the
workdir's `.tmp`. For Claude the session profile denies writes to the per-user temp root (where all
workdirs live), `/tmp`, the launching user's home (the harness code) and the data, then allows the own
workdir (a later Seatbelt allow overrides an earlier deny; tested). Codex's `:workspace` already
confines writes, and `/tmp` is denied. Reads of the harness code and the data stay open, since
`qr-python` imports them. Before this, all agents shared one `$TMPDIR` and `/tmp`, and Claude agents
could write the harness code. Only fake CLIs have run under these rules: the first real smoke cell
on the agent host must show that the Claude and Codex CLIs still start and work.

**Known limits.** A background process an agent detaches (reparented to launchd) leaves its
session's process tree, so the memory guard no longer sees it; `/tmp` writes are not bounded; the
Codex app-server transport writes no per-session usage log, so the launcher refuses it (use `exec`
or Claude).

Phase 1 leaves for later: sending each past day to a factor worker once instead of once per
request, merging identical scoring requests, byte-based admission, a host-wide queue across
sweep processes, and resuming an interrupted trial in place.

## Collaboration designs L0, L1, L2 (v3, four rounds)

Isolated agents only divide the work and pool the results. The collaboration designs let agents
build on each other, and keep the comparison fair by making every design run the same way: the
same four rounds, the same budget per agent split evenly over the rounds, the same directions,
seeds, final selection and held-out scoring. Only what an agent sees, and how its factors are
scored, changes.

| Design | `--visibility` | What an agent sees at a round's start | Score of a submission |
|---|---|---|---|
| L0 | `isolated` | its own work only | alone |
| L1 | `shared_library` | the team library snapshot: the team's best set, the 20 strongest and 10 most distinct factors (code for 10), `qr-library` (up to 32) | alone, plus `marginal`: what it adds to the team's best set, with the SE of the paired daily difference |
| L2 | `shared_board` | L1, plus the research board: the newest 20 posts (finding, dead end, idea) from earlier rounds | as L1 |

Every design may use `qr-submit --builds-on ID` to record which factor a new one develops. In L1
and L2 agents may evaluate, nominate and change teammates' factors.

**Rounds.** Each agent's budget is split over `--rounds`; a round's target is the agent's remaining
total over the rounds left, so anything unspent carries forward. A session stops at its target
without a reserve; only the agent's whole total keeps one, so the reserve is lost once per agent,
not once per round. A round must hold the continuation minimum (250,000) plus that reserve
(128,000 + 2 x weight x 150,000, a conservative peak request; archived Claude runs averaged 19k to
37k): at weight 1 a 450k round is refused, at weight 0.1 it passes. A session that hits the wall
clock after doing tool work ends its round validly (`timeout_with_work`).
Realized charged tokens per agent and round are in `round_budgets` events and the agent ledger.

**Why the designs stay comparable across team sizes.**

1. Everything shared comes from the snapshot taken when the round opened: the digest, the team's
   best set, `qr-library`, the IDs `qr-evaluate` and `qr-select` accept, the similarity check and
   the board. A teammate's work from the current round is invisible through every channel until
   the next round. So the order and concurrency in which agents run (two at a time) do not change
   what any agent sees; a test runs one team with 1, 2 and 3 agents active and gets identical
   digests and scores.
2. The team's best set for a round is fixed when the round opens, with the same team-union rule as
   the final selection, so every marginal score in the round is measured against the same set.
3. Authors appear only as "you" or "teammate", and every listing has a fixed maximum size, so no
   brief reveals the team size, and reading the digest costs about the same at N = 2 and N = 16.
4. At N = 1, L1 against L0 isolates the effect of marginal feedback and seeing one's own library
   between rounds. The collaboration effect is how the L1 (or L2) gain over L0 grows with N.

**What N still changes under a fixed total.** Two per-agent costs grow with N: the reserve an agent
cannot spend (once per agent, `unspent_charged_tokens` in the agent ledger), and re-reading the
digest, which is the same size for every agent but a larger share of a smaller budget. Both are
recorded, and designs are compared on realized charged tokens as well as on allocation.

**Only held-out scores compare designs.** L1 and L2 agents optimise a marginal score on the same
development CV that picks the final set, so their development CV is more inflated than L0's.
Designs are compared on November 2026 (pilots) and the sealed August to October period (final).

The limits on what agents see (digest and board sizes, the near-copy threshold and others) are
recorded in `settings.design_constants` and are part of the `variation_id`.

**Recorded per cell.** `summary.collaboration`: factors built on a teammate's factor (from
`--builds-on`), on the agent's own, accepted factors, board posts by kind. With the duplicate
rate, the diversity of the final set and held-out PnL, these say where a curve bends and why: a
gain that grows with N and with cross-agent building means collaboration works; a gain that
shrinks at large N with many near-copies of the top factors means herding.

**Cost.** One extra set CV per submission (the marginal score) and one team selection per round.

**Before the first real cell.** No real CLI has run under rounds, the shared snapshot or the new
write rules. Smoke one N = 2, two-round `shared_board` cell per provider first. Agent shells no
longer see the agent ID (`GIT_AUTHOR_NAME` is "researcher"), and the scheduler refuses workdirs
under /tmp.

**Plan (not run).** Fixed total of 16 x 1.8M = 28.8M charged tokens per cell, split over N, four
rounds, cached weight 0.1. A full grid of three designs, N = 1, 2, 4, 8, 16 and three seeds is 45
cells and about 1.3 billion charged tokens. A first pass with one seed and N = 1, 4, 16 is 9 cells,
about 260 million.

```sh
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name collab-l1-<model>-<date> \
  --provider codex --model <model> --effort high --arms 1 4 16 --seeds 1605851573 \
  --total-tokens 28800000 --rounds 4 --visibility shared_library --cached-weight 0.1 --transport exec
```

Run L0 and L2 the same way with `--visibility isolated` and `--visibility shared_board`, each in
its own experiment directory. All three share everything but `visibility`: the prompt file is the
same, and its team and board paragraphs apply only when the brief has those fields.

## Read guard for data hosts (2026-11-27)

On a machine that holds data agents must not see (a full data lake, research price files on a
laptop), run the sweep under a separate trial account and pass `--protect PATH ...`; the setup is
in [RUNNING-ON-A-DATA-HOST.md](../RUNNING-ON-A-DATA-HOST.md). Each path is denied in every session
sandbox (Claude Seatbelt, Codex deny map) and in the factor workers' sandbox, as given and
resolved. Before any cell a probe on the real launch path (Claude: the session prefix; Codex: a
real `codex exec`) must fail to read every protected path and, in the same run, read a
development file and write in its workdir; otherwise nothing starts. The sweep also refuses when
the launching account can read a protected path, unless `--allow-readable-protect`. Both layers
are recorded in `plan.json` (`runtime.read_guard`). Without `--protect` the run identity is
unchanged (pinned in `test_without_protect_the_run_identity_is_unchanged`). Not covered: the
internet, and Codex's real deny until the probe passes on a machine with Codex.

## Collaboration designs L3, L4, L5: rules in code (2026-11-27)

Each level adds one mechanism, and every rule of it is enforced by the harness, not by prompt
text. L4 and L5 branch from L3, so each differs from L3 by one thing. L0 to L2 are unchanged:
their prompt hash and design constants are pinned in tests, so existing cells keep their ids.

| Level | `--visibility` | Adds | Seats at N |
|---|---|---|---|
| L3 | `shared_ledger` | L2 plus a harness-written trial ledger and a novelty gate | N researchers |
| L4 | `review_team` | L3 plus a reviewer seat | N - 1 researchers, 1 reviewer |
| L5 | `lead_team` | L3 plus a lead who proposes cards; engineers implement them | 1 lead, N - 1 engineers |

**L3 (`orchestrator/ledger.py`).** Every submission, accepted or refused, becomes a record when
its round closes: the submitter's `--hypothesis` (required, 500 characters) and `--family` (fixed
list), the harness's scores, and a verdict by fixed rule (supported if the marginal over the
team's best set has t >= 1, or, before the team has a best set, the single-factor CV has t >= 2).
The novelty gate refuses, before scoring, a submission with |corr| > 0.7 to a factor in the
round-open library or the baseline; it counts as a try and is recorded as failed. Near-copies
submitted in the same round (which the gate cannot see) are marked at round close, in the fixed
record order. Records follow the snapshot rule, authors show as "you" or "teammate", the brief
carries a fixed-size digest, and `qr-ledger` filters them.

**L4 (`orchestrator/review_team.py`).** After each round the reviewer must give a verdict
(`ok`, `overfit_risk`, `hypothesis_mismatch`, `duplicate`) and reason for every factor in the
round's queue (accepted factors, best single-factor CV first, at most 20), and may veto up to 5
it judged not ok. Vetoed factors leave the team's best set and the final selection; the same
selection without vetoes is kept and scored on the OOS as the pool set. Reviews reach researchers
with the ledger from the next round. The reviewer cannot submit or quick-check, and sees only
closed rounds. An unreviewed queue after sessions that ended well fails the cell.

**L5 (`orchestrator/lead_team.py`).** Before each round the lead proposes 3 to 6 schema-checked
cards (hypothesis, mechanism, expectation gap, observable, prediction, success probability,
family, source from its reading list or `derived`, and `learns_from` naming earlier cards, required
once any exist). From round 2 it must first reflect on every failed card of the last round. Cards
go to engineers by a seeded rotation; an engineer may submit only against its own cards (the
card's hypothesis and family go in the ledger) and closes each with a typed outcome. A card's
result comes from the ledger. The team's best set is fixed before the lead's phase, so the lead
and engineers see the same one. After the last round the lead picks the final set; the program's
team-union set is logged and OOS-scored beside it. A lead that proposes no valid cards fails the
cell before engineers spend anything (no fallback cards: that would not be an L5 observation).
The lead's reading list (`--reading DIR`) is copied into its workdir and hashed into the design
constants.

**Seat budgets (decided 2026-11-27: seats spend their share).** The lead and the reviewer each
get one seat's budget, split evenly over their phases (L5: rounds + 1; L4: rounds), anything
unspent carrying forward. Like a researcher in its round, a seat gets fresh sessions while its
phase share and its total have at least 250k tokens left, up to 6 sessions a phase, as long as
its output is still missing or its last session did work (a proposal, reflection, review, pick or
evaluation). A later output in the same phase replaces the earlier one. A seat that stops doing
work ends its phase; what it leaves is in `unspent_charged_tokens` (`agent_ledger.json`).

**Not yet tried by a real model.** The card and review schemas, the reflection gate and the
seat phases have run only with scripted fakes. A two-round N = 4 smoke cell per transport comes
before any paid L4 or L5 cell.

## L5 v2 and the reading control: rules in code (2026-11-30)

L5 v1 spent 25 to 31% of its budget, which led to v2. v1 stays as it ran (`lead_team`, its prompts and
constants unchanged and pinned in `tests/test_lead_team_v2.py`). Two new designs:

| Level | `--visibility` | Adds | Seats at N | Reading pack (default) |
|---|---|---|---|---|
| L5 v2 | `lead_team_v2` | L3 plus a reading lead who writes research programmes; engineers work down their tests | 1 lead, N - 1 engineers | `<data>/qr-reading-v2`, lead only |
| L3R | `shared_ledger_reading` | L3 plus the reading pack in every researcher's workdir | N researchers | `<data>/qr-reading-v2`, every researcher |

**Cards (`orchestrator/lead_team_v2.py`).** Before each round the lead proposes exactly two cards
per engineer (six at N = 4), assigned by the seeded rotation. A card has a hypothesis, mechanism,
expectation gap, prediction, source (a file in the reading list, or `derived`), `claim` (the
finding taken from the source), `scope`, family, `learns_from`, and exactly five tests in the
lead's priority order, each with a description, an observable and two forecasts: `p_holds` (the
test holds alone) and `p_adds` (it adds to the team's best set).

**Work counted by code.** An engineer submits with `--card ID --test K`: only against its own
cards, at most three submissions a test, and test K only once tests 1 to K-1 of the card are closed
(`qr-close ID --test K`). After all five tests of a card are closed it may submit two extensions
(`--test extension`). A refused submission (wrong card or test, over a limit) is not admitted and
not counted; a novelty-gate refusal is admitted and counts as one of the test's three. The ledger
record carries the card and the test. Closing a test counts as work, so a session that only closes
a test does not end the engineer's round. Engineers nominate with `qr-select` as L3 researchers
do; the final set and each round's team base take nominated factors first. Whether an extension
stays inside the card's `scope` is prompt plus a hand audit.

**Five categories per test, from the ledger.** `adds` (a submission has the ledger verdict
`supported`), `holds_redundant` (none adds, but one holds alone: single-factor t >= 2),
`does_not_hold` (scored, neither), `near_copy` (only novelty-gate refusals), `unrun` (nothing
submitted, or only submissions that failed to score). The engineer's note is kept beside the
category and never sets it. A card is supported if a test or an extension adds. The ledger marks
the later of two same-round near-copies as failed; when the mark points at another submission of
the same test (variants of one test are expected to be near-copies), it is ignored and the
record's own scores decide by the ledger's rule. A near-copy of anything else stays failed. Both
forecasts are scored with Brier against a constant at the realized rate and against 0.5; `unrun`
tests are left out of both, and tests with nothing scored are left out of `p_holds`. In round 1
there is no team set, so `adds` is the standalone rule there; `p_adds` is also reported for round 1
and for later rounds apart.

**Reflection.** From round 2 the lead reflects on every failed card of the last round with a
verdict, a lesson and a `cause` (`hypothesis`, `redundant`, `implementation`, `untested`). Code
refuses `hypothesis` for a card with a test that held alone, and requires `untested` exactly when
every test of the card is `unrun` and it has no extension. The lead's brief shows every test's
category and both t-statistics, `tests_by_family` and `best_set_by_family`.

**Seat budgets.**
- Each seat starts from the equal share (total / N). A fixed 500k for the lead's pick after the
  last round is moved from the engineers to the lead before anything is split (`seat_budgets`
  event).
- A propose phase is capped at the equal share of one round (7.2M / 4 = 1.8M at 28.8M and four
  rounds) and ends as soon as a session ends with a valid reflection and valid cards on record. A
  fresh session starts only while they are missing, up to 6 sessions and the cap.
- What a phase leaves under its cap goes equally to the engineers, added whole to the round it
  opens (`lead_handover` event). A phase without valid cards hands nothing over and fails the cell,
  as in v1.
- The cell's realized total stays at or below N times the equal share.

**Final set.** The team-union set, built as in L3 (`selection.rule` is `team_union`). The lead's
pick is recorded with `qr-select`, scored on development CV in `selection.lead_pick`, and written
as the trial's pool set (`pool_diagnostic.json`), so the sealed scoring scores it beside the final
set. Without a pick the pool set is the final set.

**L3R.** The same as L3 (prompt, ledger, gate, selection, budgets) plus the pack copied into every
researcher's workdir, its file list in the brief and one prompt paragraph (`addendum_reading.md`).

**Reading packs.** Every `qr-reading*` folder in the data folder is denied to every session of
every design; a seat that reads gets only its own copy. Pack v2 is built from v1 by
`analysis/reading_pack_v2.py` (full texts as plain text, the notes' "How it maps to this task's
data" sections and the README's "Gaps in the literature found" removed, no role in the title). The scanned 1992 Campbell, Grossman
and Wang paper has no text layer and stays PDF only.

**Not yet tried by a real model.** A smoke cell comes first.

## Mixed teams: one model per seat (2026-12-03)

`--mix MODEL:TRANSPORT ...` in place of `--model` gives each researcher seat its own model and CLI
(`orchestrator/seats.py`); for example `--mix gpt-6.2-sol:exec claude-opus-5-5:claude`. Every kind gets the same
number of seats, so the team size must divide. Seats take the kinds in equal blocks in the listed order, and the row
moves one seat to the right for each position of the seed in the protocol's seed list (N = 4, two kinds: A A B B,
then B A A B, then B B A A). The seed must be one of the protocol's.

- Prompt, brief, budget per seat, rounds and selection are those of the same design with one model. No agent is
  told which models its teammates run on.
- The settings row has model `mixed:<model>+<model>` and transport `mixed:<transport>+<transport>`. The design
  constants gain `seats` (the kinds and the rule), so a mixed team has its own `variation_id`; one-model cells'
  ids are unchanged. `plan.json` lists every cell's seats under `mix`; each trial's `summary.json` has `seat_models`.
- Each transport runs its own readiness check and its own read-guard probe; `plan.json` keeps both by transport.
- Researchers only: `--mix` is refused with a reviewer or a lead, and with `--rates` (prices come from the table,
  per model).
- A mixed cell has no API probe, so an infrastructure failure stops the sweep, as for Codex cells.

**Not yet tried by a real model.** Two smoke cells come first.
