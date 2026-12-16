# Harness guide

How to run each part of the harness: factor submissions, fixed-model evaluation, trial orchestration and
sealed scoring. The task and the deployment layout are in [PROBLEM.md](../PROBLEM.md) and
[DESIGN.md](../DESIGN.md).
Team-scaling runs follow [experiments/PROTOCOL-v2.md](experiments/PROTOCOL-v2.md); every run's settings are
listed in [experiments/registry.csv](experiments/registry.csv). For a first run with no API key, start with
[the minimal example](../examples/minimal/README.md).

## Run locally

Install the Python package and development dependencies, then run a scripted two-round trial.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e '.[dev]'
make test
make trial ADAPTER=fake DATA=fixture STRUCT=lead N=2 SEED=0
```

The trial writes its event log, session transcripts, factor sources, library, final set, pool
diagnostic and development CV into the printed trial directory. Each launcher invocation has
its own directory. Add `ARGS=--http` to exercise the loopback HTTP transport as well. The
launcher adds the `qr-*` commands to each agent's PATH.

The existing data export is opened directly, using its `dev/meta.json`, CSV indices,
`SHA256SUMS` and memory-mapped arrays. Provide either the export root or its `dev` directory.

```sh
make validate-data DATA=/path/to/qr-scale-data ARGS=--verify
make trial DATA=/path/to/qr-scale-data ADAPTER=fake STRUCT=lead N=1
make baselines DATA=/path/to/qr-scale-data
```

The exact 14:59 bar is required by the experiment. The loader excludes labels with
`price_1500_lag != 0` from fitting and scoring. Factors get the day’s point-in-time membership
independently of whether a closing return is available. Early-close sessions are excluded from
scoring and can appear in later factors' historical data.

## Prepare a Claude trial

Set `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` in the launcher's shell. For a Claude
subscription, obtain the OAuth token with `claude setup-token`. Each session authenticates
with its isolated home directory.

```sh
make preflight ADAPTER=claude DATA=/path/to/qr-scale-data STRUCT=lead N=1 ARGS=--verify
```

The preflight checks the development export and the factor sandbox, then rehearses the trial
with `FakeAdapter` calling the actual `qr-*` executables over loopback HTTP. It prints the
budget and any dispatch blockers and writes `readiness.json` in the printed rehearsal directory.
The rehearsal has zero model spend. A regular `make trial` with the same adapter, data and
trial options starts the model sessions.

## Single-agent development trial

The `solo` structure starts one session with the configured researcher model and the
development task. The same agent submits candidates and selects the final set with
`qr-select`. This mode records token usage and has no model budget. The final selection and
a completed session end the run. The harness scores the locked set with the default
development CV and records the ten-factor baseline in `summary.json`.

## Token-budgeted scaling run

```sh
python3 -m orchestrator.token_sweep --data /path/to/qr-scale-data --name gpt62-sol-b1800000
```

The 2, 4, 8 and 16-agent arms use GPT-6.2 Sol. Each independent agent has a ceiling of
1,800,000 input and output tokens, including cached input. The controller monitors live
Codex usage and reserves room for an in-flight request before interrupting. Use the
per-agent ledger for realized usage and stop reasons. The harness records agent nominations
and selects a team set with fixed development CV. A validated best single-factor CV
candidate stands in when an agent has no nomination.

The experiment directory keeps the protocol transcripts, replayable event logs and
per-agent ledgers. Its hashed OOS manifest carries the factor sources and selected sets
for scoring on the separate evaluation machine.
Use `--arms 4 8 16` with a fresh `--name` to retry just those cohorts. Once all cohorts
finish, `score.manifest` can seal the completed trial directories from both launches.
Each session starts after the preceding session reports its first model usage, up to
`--max-agents` active sessions. Use `--max-agents 1` to run each cohort serially. A
routing failure before the first token report or an account rate limit stops queued
sessions and preserves their status in the ledger.
Use `--transport exec` if App Server workspace routing fails but `codex exec` can
reach the model. This transport meters the new session’s local usage log, archives
its token snapshots, and applies the same cutoff and launch order.
If `codex doctor --network-only` reports that provider HTTP is unreachable when launching
from a proxied network, set the standard `HTTP_PROXY` and `HTTPS_PROXY` variables on that
invocation. The harness forwards proxy settings to Codex itself. The launch plan records
the variable names and omits their values.

## Factor and trial interfaces

Each submission exports `factor(day) -> dict[str, float]`. `day.today()` is an OHLCV frame
indexed by `(ticker, minute)`, through 14:59 ET. `day.minutes(k)` and `day.daily(k)` cover
up to `k` completed trading sessions and use the current session's ticker labels. The
harness aligns them by stable security ID. `day.universe()`, `day.sector()` and `day.shares()`
use the same current labels. Missing factor values are recorded as NaN.

Agents use `qr-submit FILE --name NAME --why REASON`, then `qr-evaluate ID ... --wait`.
A job still pending after the wait can be queried with `qr-evaluate --job JOB`. Custom folds
are a JSON list of inclusive `train_end`, `valid_start` and `valid_end` date windows. Library
and board reads use the round-start snapshot. A researcher can evaluate their own pending
submissions. With the multiple-testing adjustment, an evaluation uses completed-round
attempts plus the actor's own current-round attempts. Selection sees the final trial ledger.

The five-step API lives in `qrbase/pipeline.py`. Call `load_data`, `factors` and `compute`,
then `split`, `train` and `evaluate`. The resulting report exposes `table()` and `plot()`.
CV wraps the same training and scoring calls for its expanding windows. This follows
design revision `986ca08` of the private development history.

The fixed model is defined in `harness/model.json`. Momentum and reversal supply signed
predictions directly to the shared portfolio code. The ten-factor baseline fits the fixed
model. Scores are before trading costs (PROBLEM.md revision 2026-11-25); the break-even cost per side is reported.

`make sweep ARGS=config/sweep.example.toml` prints the arm matrix and projected cost.
Use the pilot's finalized config for the official sweep. Add `--run` to execute the matrix.
`ADAPTER=claude` uses the existing CLI and requires development data and credentials in the
launcher environment. Codex development runs use the launcher's `codex login` and require
explicit model names and token prices for spend estimates.
The persistent budget book reserves each paid trial before it starts and debits recorded
session spend. A cutoff uses usage the provider CLI has reported. Provider-side charges for
an in-flight request can arrive after the process is stopped.

## Notebooks

After a fixture trial, launch the notebooks from the repository root. The fixture lives
under the default run directory and the replay notebook picks its latest completed trial.

```sh
python3 -m pip install -e '.[notebook]'
jupyter lab notebooks
```

For a real development-store run, set `QR_DEV_STORE` to the same root used by the trial.
Set `QR_RUNS_DIR` if you used a custom output directory and `QR_TRIAL_DIR` to choose a trial.

- `01_pipeline.ipynb` walks through the five steps and the ten-factor baseline.
- `02_factor_lab.ipynb` evaluates a hand-written factor and records its calls in
  `runs/human/events.jsonl`.
- `03_trial_replay.ipynb` shows the library, spend, factor correlations, final set and
  its development holdout report.

## Sealed scoring

Create a manifest from the completed trial directories and preserve the printed SHA-256.
Rehearse the sealed scorer with a validation window cut from the same development store.

```sh
python3 -m score.manifest /path/to/trial --output /path/to/manifest.json
python3 -m score.score_oos --manifest /path/to/manifest.json --sha256 MANIFEST_HASH \
  --development /path/to/qr-scale-data/dev --rehearse-from 2026-06-01 \
  --output /path/to/rehearsal.json
python3 -m analysis.results_page /path/to/rehearsal.json --output /path/to/report
```

On the scoring host, replace `--rehearse-from` with `--oos /path/to/oos` and provide the host's
`--worker-command` as a JSON argv array. That launcher must run
`python -m qrbase.factor_worker` with the harness runtime available, protected data
paths inaccessible and network disabled. The scorer probes file access with that
launcher before executing factor code. The scores publish atomically to the specified
output. The manifest directory keeps a receipt that blocks a second real scoring pass.
Keep the manifest, receipt, output and audit log together.

### One pass over everything

The registered unseal scores every formal cell at once, through one file that names them all (the slate).

```sh
python3 -m score.slate --data DEV --runs RUNS --cache RUNS/cache --manifests MANIFEST.json ... --output slate.json
python3 -m score.score_slate --slate slate.json --sha256 HASH --development DEV --cache CACHE --output scores.json --rehearse-from 2026-05-01
python3 -m analysis.unseal --scores scores.json --slate slate.json --sha256 HASH --output verdicts.json
```

- `score/slate.py` builds the slate on development data: every cell and its archived manifest, the sets after each round,
  the agents' union (C2), the mechanical grid of `baselines/brute_force.py` (C3), and the rule for a factor that fails.
- `score/score_slate.py` recomputes every cell's development CV before it opens the sealed store, and stops if one
  differs by more than 1e-6 bps a day. It writes one file and leaves a receipt beside the slate and beside every manifest.
- `analysis/unseal.py` holds the registered rules. The same functions judge the scores and the simulated windows that
  say how often each rule fires on noise (`--odds`).
- `analysis/verdicts.py` bounds the benefit of each common belief about agent teams (`analysis/beliefs.json`). An `unclear`
  benefit can still lean one way, which is a reason for a recommendation and not a finding. Before an arm is paid for,
  `python3 -m analysis.verdicts --plan 9 --batch 0 --pair-sd 0.84` says how often it would end in a label or a lean, with no
  effect and with +0.5 and +1.0 bps a day (`--rules 2` for E3 and later designs, whose two selection rules must agree).

The execution monitor can be built with
`python3 -m orchestrator.monitor /path/to/trial --output /path/to/monitor.html`.
Pass `--watch` to refresh every 30 seconds. The transcript audit reports observed
path accesses and scratch analyses. Host-level isolation and data placement on
the agent host and the scoring host are deployment checks.
