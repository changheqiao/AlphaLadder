# AlphaLadder

AlphaLadder measures what LLM research agents gain from more teammates, more compute, and more ways to work
together. The test problem is quantitative research with an objective score. The harness enforces every rule
in code, and each run is scored once on market data that no agent could see.

It is the code for the paper *Scaling LLM Agent Harnesses for Alpha Factor Mining: An Empirical Study*:
[blog post](https://changheqiao.github.io/alphaladder/) ·
[paper (PDF)](https://changheqiao.github.io/alphaladder/paper.pdf)

The agents only write factors. At 15:00 New York time, each factor scores every S&P 500 stock to predict its
return from 15:00 to the close. A fixed LightGBM model owned by the harness combines a team's factors into
a dollar-neutral portfolio. The score is that portfolio's daily PnL before costs, in bps. The full task,
score and data split are in [PROBLEM.md](PROBLEM.md).

The name comes from the collaboration ladder. Each rung adds one mechanism to the one below it, and the
harness enforces it in code, not in prompt text:

| Rung | `--visibility` | What an agent gets |
|---|---|---|
| L0 | `isolated` | its own work only |
| L1 | `shared_library` | the team's factor library at the start of each round: best set, strongest and most distinct factors |
| L2 | `shared_board` | L1, plus a research board of findings, dead ends and ideas from earlier rounds |
| L3 | `shared_ledger` | L2, plus a ledger of every submission, written by the harness, and a novelty gate that refuses near-copies |
| L4 | `review_team` | L3, plus a reviewer seat that can veto factors |
| L5 | `lead_team` | L3, plus a lead who reads papers and writes hypothesis cards for engineers |

Within an experiment, designs are compared with the same token budget, seeds, rounds, research directions,
final selection and held-out scoring. [PROTOCOL-v2.md](docs/experiments/PROTOCOL-v2.md) defines each design.

## What the harness enforces

- **Data cut at 14:59.** A factor sees each day's bars only up to 14:59. The harness computes every factor
  itself, one day at a time, in a sandbox with no network.
- **Budgets as tokens.** Each agent's token budget is metered from the provider's own usage reports. A
  session is stopped at its budget.
- **One logged path to the data.** Every evaluation goes through the harness and is logged. Teammates' work
  is visible only from the snapshot taken when a round opens.
- **Rules fixed in advance.** The rules that judge the results were written down, tested and committed
  before the sealed data was opened.
- **One sealed pass.** The out-of-sample data is scored once. Receipts refuse a second pass.

## Quick start (no API key, about a minute)

```sh
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -e '.[dev]'
make example
```

[`examples/minimal/run.py`](examples/minimal/run.py) runs the whole pipeline. It uses a synthetic store and
a scripted researcher in place of the model:

1. It climbs L0 to L3 with a two-agent team.
2. It seals the four trials into one manifest.
3. It scores the manifest once on sessions the trials never saw.
4. It writes the results page.

```
design               accepted refused builds on posts final set   dev CV held out
L0 isolated                 8       0         0     0         2    77.34    84.20
L1 shared_library           9       0         1     0         2    77.34    84.20
L2 shared_board             9       0         1     4         2    77.34    84.20
L3 shared_ledger            4       6         0     4         4    60.94    70.37
```

These numbers say nothing about real agents. They show what each rung adds. The synthetic store has
only one signal, so the L3 novelty gate refuses every re-discovery of it.
[examples/minimal/README.md](examples/minimal/README.md) covers the next steps: real agents, your own data,
and a real sealed pass.

`make test` runs the full suite: 312 tests, about 11 minutes. They use synthetic stores and scripted agents and make no model
calls.

## Running real agents

- **Agents.** Claude Code (`ANTHROPIC_API_KEY`, or `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`) or the
  Codex CLI (`codex login`).
- **Launcher.** `orchestrator/token_sweep.py` runs every rung, team size and seed of the experiments. The
  commands are in [PROTOCOL-v2.md](docs/experiments/PROTOCOL-v2.md).
- **Platform.** Real-agent trials need macOS. Agent sessions and factor code run under `sandbox-exec`, and
  the launcher refuses paid trials without it. The example and the tests need no sandbox. The project was
  only tested on macOS.
- **Guides.** [docs/HARNESS.md](docs/HARNESS.md) covers each command.
  [docs/RUNNING-ON-A-DATA-HOST.md](docs/RUNNING-ON-A-DATA-HOST.md) covers running agents on a machine that
  also holds data.

## The experiments

Three models ran as agents: GPT-6.2 Sol (through Codex), Claude Opus 5.5 and Claude Sonnet 5.5. Teams ranged from
1 to 16 agents, and 125 runs were scored on the sealed data.

| Experiment | What changes | What is held fixed |
|---|---|---|
| E1 | Team size, 1 to 16 independent agents, three models | Tokens per agent, so larger teams spend more |
| E3 | Team size, 1 to 4, under L0, L1 and L2 | Tokens per team |
| E4 | The design: L0, L2, L3, L4, L5, and L3 with a reading pack | Four seats, and the token budget per team |
| Model composition | Four GPT, four Opus, or two of each | L3, four seats |

- Every run's settings, token use and development score: [registry.csv](docs/experiments/registry.csv).
- How each design works: [PROTOCOL-v2.md](docs/experiments/PROTOCOL-v2.md).
- The decision rules: [analysis/unseal.py](analysis/unseal.py) and [analysis/verdicts.py](analysis/verdicts.py).

### Results on the sealed sessions

All runs were scored once, on 2026-12-12, on 64 sessions from 2026-08-03 to 2026-10-30. With 64 sessions and
about three runs per condition, these are indicative. The full output is in [oos-results](oos-results/README.md).

| Rule | Outcome |
|---|---|
| The agents' sets carry signal | support: +3.1 bps a day before costs, t 4.21 |
| They beat the ten textbook factors (4.42 bps a day) | undecided, t 0.79 |
| They beat the best 32 of a mechanical brute-force grid (5.22 bps a day) | undecided, t −0.36 |
| Four agents beat one when each agent has its own token budget (E1) | support: 13 of 18 pairs, +1.03 bps a day, t 1.85 |
| The development ranking of the 34 conditions holds | support: Spearman 0.457 |
| L3 beats L2; L3 beats L0; L5 beats L3 | undecided |

At a fixed token budget for the whole team (E3), four agents and one agent score about the same: −0.06 bps a day
over nine pairs.

### Names in the code and in the paper

| In the code and the verdicts | In the paper |
|---|---|
| `E1`, `E1r` | E1; `E1r` is its additional seeds |
| `E3`, `E3b`, `anchor`, `anchor2a` | E3; `E3b` is E3 at a low budget, the anchors are its reruns |
| `S5`, `S5c`, `S6a` | E4 |
| `S7` | The model-composition experiment |
| `L3R` | L3 + reading |

## What is in this repository, and what is not

**In:** the harness, the experiment code, the agents' prompts, the design and protocol, the registry of runs, the
verdicts of the sealed pass, the tests, and a minimal example.

**Not in:** the agents' factors, the run records (transcripts, libraries, per-factor scores), the market data, and
the lead's reading pack. Factor code, names and descriptions are not published. Some columns of the registry hold
hashes of files that are not here.

The ten baseline factors and the brute-force grid in [`baselines/`](baselines/) are textbook constructions,
included because two of the rules compare against them.

## Layout

| Path | What |
|---|---|
| [`qrbase/`](qrbase/) | Data store and `DayView` (bars to 14:59), sandboxed factor runner, fixed model, cross-validation, portfolio, the five-step pipeline |
| [`orchestrator/`](orchestrator/) | Scheduler (rounds, budgets) and broker (jobs, library, board, ledger) |
| | Adapters for Claude Code, Codex and a scripted fake |
| | Team designs, the sweep launcher, read guard, memory watchdog, prompts |
| [`baselines/`](baselines/) | Momentum, reversal, the ten-factor baseline and the brute-force grid |
| [`score/`](score/) | Manifests, the slate (every cell in one file), sealed scoring with receipts |
| [`analysis/`](analysis/) | The registered rules and verdicts, odds of each rule firing on noise, audits, results page |
| [`examples/minimal/`](examples/minimal/) | The runnable example |
| [`notebooks/`](notebooks/) | The pipeline, a factor lab and a trial replay |
| [`docs/`](docs/) | [Harness guide](docs/HARNESS.md), protocol and registry; [DESIGN.md](DESIGN.md) has the architecture |
| [`oos-results/`](oos-results/) | The one sealed pass |

## Citation

```bibtex
@misc{qiao2026scaling,
  title  = {Scaling {LLM} Agent Harnesses for Alpha Factor Mining: An Empirical Study},
  author = {Qiao, Changhe},
  year   = {2026},
  note   = {Preprint}
}
```

## License

[MIT](LICENSE).
