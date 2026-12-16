# Design and implementation plan

This file says how the experiment in [PROBLEM.md](PROBLEM.md) is built and run. It was
written before the first run; the collaboration designs L0 to L5 that the study ran were added later and are
defined in [PROTOCOL-v2.md](docs/experiments/PROTOCOL-v2.md). The scripts that build the data stores
(`qrbase/build_data.py`, `scripts/sync_dev.sh`) are tied to our data and are not in this repository. PROBLEM.md fixes
*what* is measured; this file fixes *how*. Values marked **(pilot)** are set by the pilot and
written into `config/sweep.toml` before the sweep. Once the `pre-sweep` tag exists, nothing
here changes.

![architecture](docs/architecture.png)

## 1. Principle

The workflow is a program, and an LLM only fills in one step at a time.
- **Program:** scheduling, rounds, budgets, shared state, factor execution, evaluation, scoring and
  logging. If every LLM call is replaced by a scripted fake agent, a trial still runs from start to
  end with the same log format (§8, test T3).
- **LLM:** proposing factors, writing factor code, assigning research directions, and picking the
  final set of 1 to 32 factors.
- **Rules are enforced by tools and by where things live, not by prompts.** The 32-factor cap,
  budgets, roles and who can write shared state are enforced by the broker. No data after 15:00 is
  enforced by `DayView` plus a perturbation check. No out-of-sample data is enforced by the machine
  boundary: it never exists on the agents' machine (§6). Prompts state the
  goal and the tools; they do not police.

## 1a. How this reads PROBLEM.md

PROBLEM.md is frozen, apart from its one dated revision (2026-11-25, before any agent run): the
score is PnL before costs, and a set holds 1 to 32 factors. Three of its words are pinned down
here, and nothing else in it changes.
- **"N agents"** means N researchers plus one lead, where the lead and its budget are identical
  for every N (§2).
- **"One agent model"** means one fixed model per role: Opus for the lead, Sonnet for the
  researchers, the same in every arm.
- **"Add N = 16 if the score is still rising at N = 8."** Out-of-sample scores are read only once,
  at the end (§7), so "still rising" cannot be checked without breaking the seal. N = 16 is
  therefore decided before the sweep, from the pilot's load test and the budget alone (§10). This
  is the stricter reading.

## 2. Roles and what N counts

| Role | Model | Count per trial | Budget |
|---|---|---|---|
| Lead | Opus 5.5 (`claude-opus-5-5`) | always 1 | `L_manage` for planning and review (lead structure only) plus `L_select` for the final pick (every structure) |
| Researcher | Sonnet 5.5 (`claude-sonnet-5-5`) | **N** | B each |

- **N counts researchers only.** Every trial has exactly one lead, so the curve isolates the effect
  of adding researchers.
- The lead's budget is the same for every N. If the lead becomes the bottleneck as N grows, that is
  a finding, measured as the lead's tokens per researcher and the share of submissions it actually
  read.
- **Compute-matched arm:** the lead structure with one researcher who has budget N×B. It has the
  same lead and the same total spend as the N-researcher team.
- Sweep runs use only these two models. During development, the adapter can run any role on Codex
  (§5).

## 3. Structures

The three structures differ only in what researchers can see and who assigns work. The final
selection step is identical in all of them: the same lead prompt, the same `L_select`, and the
same tool.

| Structure | Researchers see | Directions assigned by | Used for |
|---|---|---|---|
| `lead` | the shared library and the board | the lead, every round | **main curve** N = 1, 2, 4, 8 (16 if §10 allows); compute-matched arm; the fix |
| `independent` | only their own submissions | nobody (each researcher picks) | control at N = 4 |
| `shared` | the shared library and the board | nobody (claims on the board) | control at N = 4 |

### Trial loop, `lead` structure

```
round 0   lead.plan(task, empty library)           -> assignments.json (schema-checked)
round r   for each researcher i, in parallel:
              sessions(brief = task + assignment_i + library snapshot at round start
                               + board snapshot, round budget = B / K)
              -> submits candidate factors with qr-submit, may call qr-evaluate
              -> a fresh session starts while budget is left (see below)
          barrier: the program scores new submissions and updates the library and board
          lead.review(library, board, ledger)      -> new assignments.json
          ... repeat for K rounds (K: pilot)
final     lead.select(library, ledger)             -> final_set.json (1 to 32 factor ids)
```

- **Snapshot rule.** Within a round, every researcher sees the library as it was when the round
  started. Running researchers at the same time or one after another therefore gives the same
  inputs, so queueing on a busy machine changes wall-clock time only, never results.
- Each researcher session is a fresh `claude -p` session. A session ends when the model decides
  it is done, so a budget alone is only a cap. To make budgets real spend, a researcher keeps
  getting fresh sessions inside a round until its round budget is spent (less than
  `MIN_SESSION_USD` left), a session does no tool work, or 6 sessions have run. Realized spend
  against the cap is logged per agent and round (`research_done`) and checked in the pilot.
- Continuity comes from the brief, the library and the agent's own workdir, which stays the same
  for the whole trial. Nothing is carried in the model's context.
- Every workdir is a fresh temporary directory outside the trial directory, holding `TASK.md`
  (task, score, data interface, tools; identical in every arm), an example factor, and the ten
  baseline factors in `baseline_factors/`. The brief carries the baseline's development CV
  score, computed once by the harness at trial start, so every arm aims at the same bar. No
  relative path from it reaches the event log, the factor sources or another agent's files. A
  copy is archived with the trial after each session.
- If the lead's JSON fails the schema twice, the program assigns default directions round-robin
  from a fixed list and logs a `lead_failure` event.
- If the lead ends without a valid `qr-select`, the final set is the pool diagnostic's set
  (§7, item 2). The trial is flagged `select_failure` and reported.
- Under `independent`, the brief has no library and no assignment. Under `shared`, it has the
  library but no assignment. Claims posted on the board take effect from the next round, because
  of the snapshot rule.
- Every structure ends with the same `lead.select`.

## 4. Shared research base (`qrbase/`)

This is written first, as the 10-factor baseline. Everything except the ten factors becomes the
shared base.

### The pipeline: one code path for everything

`qrbase/pipeline.py` is a general five-step research pipeline. Everything that turns factors
into a score calls it, and nothing else does:
- the agents' `evaluate` tool;
- the four baselines;
- the pool diagnostic and the noise reference;
- the notebooks;
- the final out-of-sample scoring on the scoring host.

So the numbers an agent sees in development and the numbers in the final table come from the same
code.

```python
from qrbase import pipeline as qp

data = qp.load_data("dev", "2025-01-02", "2026-07-31")       # 1. read data
factors = qp.factors(
    baseline="ten_factors",                 # our 10 baseline factors
    library="runs/lead_N4_s0",              # factors written by agents in a trial
    ids=["f0012", "f0037"],                 # optional subset, or ids="final_set"
    extra=[my_factor],                      # a function written in the notebook
)
X = qp.compute(factors, data)                                # 2. compute factors (cached by code hash)
split = qp.split(data.days, train_end="2026-03-31")          # 3. split (or folds=5 for time-series CV)
model = qp.train(X, data.target, split)                      # 4. train the fixed LightGBM (harness/model.json)
report = qp.evaluate(model, X, data, split.test)             # 5. daily PnL, IC, rank IC, t-stat, Sharpe
report.plot()
```

| Step | Function | Notes |
|---|---|---|
| 1. Read data | `load_data(store, start, end)` | `store` is `"dev"` everywhere. `"oos"` exists only on the scoring host, and only `score_oos.py` uses it. |
| 2. Factors | `factors(...)`, `compute(factors, data)` | Any mix of baseline factors, agent library files (by trial and id, or `"final_set"`) and plain functions. Every factor goes through `runner.py` (static scan, perturbation check, worker process, cache), so agent-written code never runs inside the caller's process. The result is a `(day, ticker) × factor` matrix. |
| 3. Split | `split(days, train_end=…)` or `split(days, folds=k)` | A single train/test split, or expanding-window folds. On the agent host the "test" part is a holdout carved from the development period; the real out-of-sample period is never available there. |
| 4. Train | `train(X, y, split)` | The fixed LightGBM with `harness/model.json`, seeded and deterministic, with the target demeaned each day. |
| 5. Evaluate | `evaluate(model, X, data, days)` | The PROBLEM.md portfolio. Returns daily PnL (before costs), IC, rank IC, the t-statistic, Sharpe, break-even cost and size halves, plus `report.plot()` and `report.table()`. |

Mapped onto the pipeline:
- `qr-evaluate` is steps 2–5 with `folds`.
- A baseline is steps 1–5 with `baseline=…`.
- Sealed scoring is steps 1–5 with `load_data("oos")`, training on the whole development period
  (PROBLEM.md).

### Notebooks: the dashboard you run yourself

All three read development data only and have no out-of-sample loader. They run on the agent host, and
GitHub renders them, so they also serve as the public walkthrough.

| Notebook | What it shows |
|---|---|
| `notebooks/01_pipeline.ipynb` | The five steps above, in order, with output after each: one day's `DayView`, one factor's cross-section against the target, the train/test split, LightGBM feature importance, then daily IC, cumulative PnL and PnL by size half. Ends with the 10-factor baseline. |
| `notebooks/02_factor_lab.ipynb` | Write a `factor(day)` in a cell; see its own IC and PnL, its correlation with the 10 baseline factors and with any trial's library, and what adding it does to the baseline's score. These calls go to a separate `human` ledger, never a trial's count. |
| `notebooks/03_trial_replay.ipynb` | Pick a trial: rounds over time, spend per agent, cumulative `evaluate` calls, the library (code, rationale, scores), a correlation heatmap, the lead's final 32, and their pipeline result on the holdout. Out-of-sample results are added only after M8. |

| Module | What it does |
|---|---|
| `qrbase/build_data.py` | One-off job on the scoring host. Builds the **development store** (2025-01-02 – 2026-07-31), which is the only data copied to the agent host, and, separately, the **out-of-sample store** (2026-08-03 – 2026-10-30), which never leaves the scoring host. Both come from the raw minute data in the data lake. Each store holds minute bars as memory-mapped `.npy` arrays `[day, ticker, minute, field]`, the daily point-in-time universe, sector, shares outstanding, the target, and the early-close calendar. It writes checksums of both stores. |
| `qrbase/dayview.py` | `DayView` is the only object a factor ever receives. It offers `today()` (bars to 14:59), `minutes(lookback_days)`, `daily(lookback_days)`, `universe()`, `sector()` and `shares()`. It is built from the store and holds no data after 14:59 of day t. |
| `qrbase/runner.py` | Runs `factor(day)` for every day, in worker processes, under a 10 s/day limit. Results are cached by `sha256(code)` as `(day, ticker, value)` parquet. Lookahead and file access have three guards, none needing extra accounts. (1) **OS sandbox** (`qrbase/sandbox.py`): every factor worker runs under `sandbox-exec` with a profile that denies the network and any read or write under the market stores and the run outputs. The worker never needs them, because market data reaches it only through its pipe. Before a paid trial starts, a probe proves that the worker cannot open the store files. This is the real guard: the review found several ways for Python code to reach a file that a static scan cannot see. (2) **Perturbation check:** for each submitted factor, on 5 random days, the runner scrambles every bar after 14:59 of day t, plus every later day, and recomputes; the values must be identical. It uses the same cutoff constant as `DayView`, so it proves determinism and the window logic. (3) **Data check:** `validate-data` requires the 15:00 price behind the target to equal the close of the 14:59 bar, which anchors the cutoff in the data itself. A static scan also refuses obvious file, network and interpreter calls at submit, as a convenience. |
| `qrbase/model.py` | The fixed LightGBM. Parameters come from `harness/model.json`, with a fixed seed and `deterministic=true`. The target is demeaned across stocks each day. |
| `qrbase/cv.py` | Backs the agents' `qr-evaluate`. It calls the pipeline with expanding-window folds; the default is 5 folds of 3 months each, and agents may pass other folds. It returns per-fold PnL (bps/day, before costs), IC and rank IC, and it is deterministic. |
| `qrbase/portfolio.py` | The PROBLEM.md portfolio: `w = f - mean(f)`, scaled to `sum|w| = 1`. Daily PnL before costs, IC, rank IC and size halves. |
| `qrbase/stats.py` | Mean with 95% CI, paired daily difference tests, two-stage bootstrap (days, then replicates), minimum detectable effect. |
| `baselines/` | Zero, intraday momentum, intraday reversal, and the ten-factor LightGBM. The ten factors were chosen from the literature before any score was seen (intraday momentum, first half hour, last half hour, overnight gap, prior-day return, last-hour seasonality, sector-relative move, volatility, time-matched relative volume, size); the table with references is at the top of `baselines/factors.py`. All run through the same runner and model. |

**Compute.** CPU is the only shared resource that grows with N. All factor runs and evaluations
go through one job queue in the broker:
- a fixed number of worker processes, with the count **(pilot)**;
- the stores are memory-mapped, so every worker shares one copy;
- jobs are served round-robin across agents, so one agent cannot starve the others;
- the evaluation latency of each job is logged.

Agents wait for results; they do not spend tokens while waiting.

## 5. Orchestrator (`orchestrator/`)

| Module | What it does |
|---|---|
| `broker.py` | A long-running server on the agent host, on `127.0.0.1`, and the only writer of shared state. It owns the job queue, the factor library, the board, the trial ledger and `events.jsonl`. |
| `tools/` | CLI commands placed on each agent's `PATH`. They are thin clients of the broker and work with any agent. |
| `adapter.py` | `run(role, brief, workdir, model, budget_usd) -> SessionResult(transcript, cost_usd, tokens, status)`. Implementations: `ClaudeAdapter`, `CodexAdapter` and `FakeAdapter`. |
| `scheduler.py` | The round loop from §3 for each structure. It also enforces budgets, the barrier between rounds and the safety stop. |
| `prompts/` | `researcher.md`, `lead_plan.md`, `lead_review.md`, `lead_select.md`. Each is short: the goal, the tools, and the output schema. |
| `monitor.py` | A live run page: a static HTML file rebuilt every 30 s from the logs. It shows each trial's round, spend per agent against budget, queue depth and latency, and the library table. |

### `ClaudeAdapter`

It builds on `orchestrator/claude_session.py`:
- **Command:** `claude -p --output-format stream-json --verbose --max-budget-usd <b> --tools Bash,Read,Edit,Write,Glob,Grep --permission-mode bypassPermissions --strict-mcp-config --mcp-config '{"mcpServers":{}}' --setting-sources "" --safe-mode --no-session-persistence`. Stdin supplies the prompt and then closes.
- **Environment:** the scrubbed `child_env()`, with `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`.
- **Cost:** taken from the result event. If no result event arrives, the adapter prices the token
  usage itself, deduplicated by message id.
- **Rate limits:** every `rate_limit_info` event is logged.

### `CodexAdapter`

It runs `codex exec --json`. Codex has no budget flag, so the adapter meters tokens from the
event stream and kills the process once the budget is spent. It is used for development only.

The reusable Claude pieces (isolation flags, scrubbed environment, cost parsing with a fallback for
cut-off sessions) are already in `orchestrator/claude_session.py`. They were carried over from an
earlier harness, where they were tested on real sessions.

### Agent tools

| Tool | Effect | Logged as |
|---|---|---|
| `qr-evaluate <ids> [--folds spec]` | queued CV of a factor set; prints the fold scores | `evaluate` (this is the trial count for panel C) |
| `qr-submit <file.py> --name --why` | the runner computes the factor. The library stores code, author, round, single-factor CV PnL and IC, and the maximum absolute correlation with existing factors | `submit` |
| `qr-library [--top k]` | the library as allowed by the structure | `read` |
| `qr-post <text>` / `qr-board` | write to and read the board | `post` / `read` |
| `qr-assign <json>` | lead only; schema-checked | `assign` |
| `qr-select <ids>` | lead only; 1 to 32 ids, and only once per trial | `select` |
| `qr-budget` | this agent's remaining budget | none |

**Sessions and roles are enforced by the broker.** Each session gets a one-time token
(`QR_TOKEN`) that maps to its trial, agent, role and round, and expires when the session ends.
- The broker checks every call against that mapping: only the lead can `qr-assign` and
  `qr-select`, an `independent` researcher's `qr-library` returns only its own factors, and posts
  are signed by the token's agent, not by a name the caller gives.
- Agents run as the same OS user. Workdirs outside the trial directory keep the trial's files
  out of casual reach, and the rest is checked after the fact, not prevented. The audit scans every transcript for file access outside the agent's own workdir,
  the read-only development store and the tools, which covers other agents' workdirs and the
  broker's state. Every hit is flagged and published. The library is rebuilt by replaying
  `events.jsonl` at the end of each trial and must match the broker's copy.
- `qr-evaluate` is asynchronous. It returns a job id, and `--wait` blocks for at most 8 minutes,
  under the agent CLI's Bash timeout. After that the agent polls with `qr-evaluate --job <id>`.

Development data, including bars after 15:00 and targets, can be read by agents for exploration.
Their own scratch analyses are not `evaluate` calls. They are counted separately from transcripts
(Python runs that read the store), reported as a secondary count, and listed as a limit.

## 6. Two machines, no new accounts

| Machine | Holds | Runs | Never has |
|---|---|---|---|
| **agent host** | a copy of the development store (checksummed), the broker's state, logs, the factor cache, one workdir per agent | broker, scheduler, adapters, factor workers, agent CLIs, the monitor page | any out-of-sample data or access to the scoring host's data lake |
| **scoring host** | the data lake, the out-of-sample store, a copy of the development store | `build_data.py` once; `score_oos.py` once, at the end | agents |

- Everything on the agent host runs under one existing user account. The agent host is assumed to be a Mac, for
  `sandbox-exec`; on Linux the worker command would use `bwrap` instead.
- Each agent session gets its own workdir, with `HOME` set to it. The agent CLI authenticates
  through an environment variable (`ANTHROPIC_API_KEY`, or a `claude setup-token` token as
  `CLAUDE_CODE_OAUTH_TOKEN`), so agents never need the user's real home directory.
- Agents have full shell access as that user on the agent host, so nothing sensitive should be kept in that
  account.
- The development store reaches the agent host by `rsync` from the scoring host, one way, and its checksums are
  verified on arrival. Nothing on the agent host can reach the scoring host: no SSH key for the scoring host and no mounted share.
- At the end, the manifest and the factor code go from the agent host to the scoring host through git. Scoring runs on
  the scoring host.

## 7. Sealed scoring and what is pre-registered

**One pass.** After every sweep trial has finished:
1. Write a manifest of every `final_set.json`, every baseline and every diagnostic set
   (pool, union, brute force; C2 and C3 are built from the manifest and frozen code), and commit
   its hash.
2. The scoring host runs `score_oos.py` once. It trains on the whole development period, predicts the
   64 out-of-sample days, and writes daily PnL for every set.
3. Nothing is re-run after the first score is written.
   - If the pass crashes before writing any score, that is a harness failure: it is fixed, logged
     and run again.
   - `score_oos.py` is rehearsed beforehand on a fake out-of-sample slice cut from the development
     period (test T9).
   - Before scoring, every final-set factor is run through the static scan and the perturbation
     check again, this time on out-of-sample days.

The baselines are scored in the same pass. Not even the designers see their out-of-sample numbers
earlier.

**Pre-registered here, before any real trial:**

1. **The fix (panel D), run at N = 4 and N = 8** with the same replicate count as the main curve.
   It has two parts, both enforced by the program:
   - **Shared trial ledger.** Every brief and every library view shows the trial's total count of
     `evaluate` calls and submissions, K.
   - **Deflated scores.** The library ranks and shows each factor's CV PnL (before costs) after a multiple-testing
     haircut, `score - SE * sqrt(2 ln K)`. `qr-evaluate` reports the deflated score next to the raw
     one, and `lead.select` sees only deflated scores. Nothing else changes: same prompts, same
     budgets.
2. **Pool diagnostic.** No LLM is involved. For every trial, a fixed program selector runs greedy
   forward selection by CV PnL on the trial's library. It always takes the best single factor,
   then adds factors while the score improves, up to 32. Its set is scored in the same pass. This separates "the pool got worse" from "the
   selection got worse".
3. **Noise reference.** No LLM is involved. Random noise factors are evaluated with the same
   `evaluate`, and the best of K tries is kept for K = 1 … 2000. This gives the expected in-sample
   inflation as a function of K. It is computed on development data only and drawn on panel B
   against each run's actual K.
4. **Analysis.**
   - Per run, the score is the mean daily PnL before costs; IC and rank IC are reported with it.
   - Per N, the score is the mean over replicates. Every replicate is shown as a dot with its range.
     Two or three replicates are too few to bootstrap, so the 95% CI and the paired tests use the
     daily PnL averaged over replicates, across the 64 days.
   - The bend is `N* = argmax` of the mean out-of-sample score, with a day-bootstrap of how often
     each N is the argmax.
   - Planned comparisons, each paired on days:
     - N = 8 vs N = 4;
     - each N vs its compute-matched arm;
     - the fix vs as designed at N = 4 and N = 8;
     - `lead` vs `independent` vs `shared` at N = 4.

   No other comparison is called significant.
5. **Where is the ceiling?** This kind of signal mining has an upper limit, and the project
   measures it four ways. None costs model spend; all sets below are scored in the same sealed
   pass, and every score is also reported as a share of the oracle (C4).
   - **C1 Saturation.** Fit `P(S) = P_inf - a * S^(-b)` to out-of-sample PnL against total
     spend S across all main-curve and compute-matched runs. Report `P_inf` with a bootstrap CI
     (days, then runs): the level more agents or more budget would not pass. As a check of the
     fit, it is first fitted on N <= 4 only and its prediction for N = 8 is recorded before
     scoring.
   - **C2 Everything the agents found.** The union of every accepted factor from every sweep
     trial. Two sets: `union-32`, the 32 best by single-factor development CV after dropping any
     factor correlated above 0.9 with a better one; and `union-all`, the fixed model trained on
     the whole union. This is the empirical ceiling of the agents' search taken together.
   - **C3 Brute force without agents.** About 200 mechanical factors from a fixed grid
     (`baselines/brute_force.py`, frozen before the sweep): returns over many windows (minutes,
     open to 14:59, overnight, 1 to 20 days), volatility, volume ratios, range position, VWAP
     deviation, each raw and sector-relative. Scored as `brute-32` and `brute-all` with the
     same rules as C2. Agents that do not beat this have found nothing beyond enumeration.
   - **C4 Oracle.** The true target used as the factor: the perfect-foresight PnL of the same
     portfolio on the same days.

   The results page leads with one table: oracle, brute-32, brute-all, union-32, union-all, the
   best arm, the ten-factor baseline and zero, each in bps/day, IC and percent of oracle.
6. **Effective team size.** From the correlation between different researchers' factors in the
   same trial (mean pairwise absolute correlation, `rho`), `N_eff = N / (1 + (N - 1) * rho)`
   (the Kish design effect, as used for LLM teams in arXiv 2606.02646). It tells how many
   independent researchers N actually bought, and separates a coordination bend (N_eff stops
   growing) from an overfitting bend (N_eff grows but the development-to-sealed gap grows faster).
7. **Hypotheses.**
   - **H1:** out-of-sample PnL rises from N = 1 to N = 4 and is flat or falling at N = 8.
   - **H2:** the cross-validated PnL from the development period keeps rising with N, and the gap
     tracks the noise reference at each run's K.
   - **H3:** the fix narrows the gap at N = 8 more than at N = 4.
   - **H4:** the agents' union (C2) beats brute force (C3), but the best single arm captures most
     of the union's PnL by N = 4.

   Every result is published whichever way it comes out.

## 8. Self-tests: deliberately broken, and the tests must catch them

These run in CI (`make test`) and on the agent host before the pilot. Each one must fail when its guard is
removed. That is checked once by hand, and the check is recorded in `tests/README.md`.

| Test | Breaks | Must happen |
|---|---|---|
| T1 lookahead | (a) a factor that uses a bar after 14:59 through `DayView`; (b) a planted window bug in `DayView` that leaks the 15:00 bar; (c) obvious file, network and interpreter calls; (d) a factor that passes the static scan and reads the target file through pyarrow; (e) a store whose 15:00 price is the 15:00 bar instead of the 14:59 bar | (a), (b) refused by the perturbation check; (c) refused by the static scan; (d) refused by the sandbox; (e) caught by the data check |
| T2 oracle | a test-only factor that returns the true target | development CV PnL far above any real factor, and IC near 1. Proves the target, its sign and its date alignment |
| T3 fake trial | `FakeAdapter` agents submitting fixed factors, for `lead`, `independent` and `shared` at N = 1, 2 and 8 | completes; the log replays; spend is $0 |
| T4 determinism | `evaluate` the same set twice, cold and cached | identical numbers |
| T5 cache | a cached factor against a fresh recompute | identical values |
| T6 limits | a factor that sleeps 11 s; a 33-factor `qr-select`; a session past its budget | timeout; refused; killed, with cost recorded |
| T7 isolation | (a) with a researcher's token: call `qr-select`, or read others' factors under `independent`; use an expired token; select an empty set. (b) From every workdir, walk up to three levels for the event log or factor sources. (c) A scan of the agent host for any out-of-sample dates | (a) refused by the broker; (b) nothing found, and workdirs are outside the trial; (c) the latest date found on the agent host is 2026-07-31 |
| T10 spend | a paid-like researcher whose sessions cost $0.30: with $1 left, with an idle second session, and with a long budget | 3 sessions (budget left < minimum), 2 (idle stop), 6 (session cap) |
| T8 scorer | the baselines scored on development data with a known toy example | matches a hand calculation |
| T9 sealed rehearsal | `score_oos.py` run end to end on a fake out-of-sample slice (the last 2 development months), on the scoring host | completes; scores match `evaluate` on the same days |

## 9. Budget

Prices per million tokens: Sonnet 5.5 $2 in / $10 out; Opus 5.5 $4 / $20.

| Block | Trials per replicate | Researcher units per replicate |
|---|---|---|
| main curve N = 1, 2, 4, 8 | 4 | 15 B |
| compute-matched 2B, 4B, 8B | 3 | 14 B |
| controls `independent`, `shared` at N = 4 | 2 | 8 B |
| fix at N = 4, 8 | 2 | 12 B |

For the table above, the planning total is
`R_main × (41 B + 9 (L_manage + L_select)) + R_ctrl × (8 B + 2 L_select) + pilot ≤ $100`.
The Panel D fix shares the main curve's replicate count and seeds. The independent and
shared controls have their own replicate count and only pay for lead selection. The planner
checks the sum of the expanded manifest, including any optional arms. If the pilot shows that
one researcher cannot do useful work on that budget, these cuts are made in this order:
1. drop the 8B compute-matched arm;
2. R_ctrl = 1 for the controls;
3. R_main = 2.

The $200 hard cap from PROBLEM.md applies, and the broker refuses to start a trial that would
cross it.

## 10. Milestones (each ends when its check passes)

| # | Build | Done when |
|---|---|---|
| M0 | `build_data.py` on the scoring host; both stores and checksums; `scripts/sync_dev.sh` copies the development store to the agent host | T7 (c) passes; checksums match on the agent host; row counts and trading days match the calendar (development store and 64 out-of-sample days) |
| M1 | `qrbase/` including `pipeline.py`; the four baselines; `notebooks/01_pipeline.ipynb`; commit `harness/model.json` | T1, T2, T4, T5, T8 pass; notebook 01 runs top to bottom on the agent host; the 10-factor baseline's development CV is in `docs/baseline_dev.md` |
| M2 | broker, tools, library, board, ledger; `notebooks/02_factor_lab.ipynb` | T6 passes; a manual session can use every tool; notebook 02 scores a hand-written factor |
| M3 | adapters (Claude, Codex, Fake), prompts, scheduler with all three structures | T3 passes |
| M4 | analysis: `figure.py` (the four panels drawn from T3 output), `power.py`, `noise_reference.py`, `pool_diagnostic.py`, `ceiling.py` (C1, C2, C4, N_eff), `monitor.py`, results page template with the ceiling table; `baselines/brute_force.py` (C3); `notebooks/03_trial_replay.ipynb` | figure, pages, ceiling table and notebook 03 render from fake trials; `brute_force.py` committed before the `pre-sweep` tag |
| M5 | **pilot** (excluded from results): `lead` at N = 1 and N = 2, one replicate each; a 16-worker load test | `PILOT.md` records the measurements listed below; `config/sweep.toml` fixes B, L_manage, L_select, K rounds, R_main, R_ctrl, worker count, and whether N = 16 is run |
| M6 | freeze | `pre-sweep` tag on DESIGN.md, `sweep.toml` and all code |
| M7 | sweep | every trial in `sweep.toml` has finished; harness failures are re-run and logged, bad scores are never re-run |
| M8 | sealed scoring (§7), figure, results page, write-up | PROBLEM.md "Done" items 3–5 |

**Pilot measurements (M5).**
- Realized spend against the cap for every role and round (`research_done`, `session_ended`).
  Acceptance: researchers spend at least 80% of their round budgets. Otherwise the curve's x-axis
  is realized spend, and the compute-matched arm is matched on realized spend.
- Whether agent CLIs authenticate with `HOME` set to the workdir, and whether Codex reaches the
  broker on 127.0.0.1 from its sandbox.
- Cost per researcher session, including the fixed overhead per session. K is chosen so that B/K
  is at least 3× that overhead and at least `MIN_SESSION_USD`.
- Useful work per dollar.
- `qr-evaluate` latency at 8 and 16 concurrent agents, and how often it exceeds the `--wait` limit.
- Memory use.
- The minimum detectable paired difference, from `power.py`.

**What decides N = 16:** the M5 load test and the budget, both fixed before the sweep (§1a). If evaluation
latency at 16 agents is more than 3× that at 8, or memory runs out, N = 16 is dropped and the
reason recorded.

## 11. Repository layout

```
PROBLEM.md  DESIGN.md  PILOT.md (M5)  Makefile
config/       paths.example.toml  sweep.toml (M5)
harness/      model.json
qrbase/       pipeline.py build_data.py dayview.py runner.py model.py cv.py portfolio.py stats.py
notebooks/    01_pipeline.ipynb 02_factor_lab.ipynb 03_trial_replay.ipynb
baselines/    factors.py run.py brute_force.py (M4)
orchestrator/ broker.py scheduler.py adapter.py claude_session.py monitor.py tools/ prompts/
scripts/      sync_dev.sh                     # the scoring host -> the agent host, development store only
score/        score_oos.py manifest.py        # runs only on the scoring host
analysis/     figure.py power.py noise_reference.py pool_diagnostic.py ceiling.py (M4) results_page.py
tests/        test_t1_lookahead.py ... test_t8_scorer.py  README.md
docs/         architecture.png
```

One command to reproduce a trial: `make trial STRUCT=lead N=4 SEED=0`, and to score it:
`make score`.
