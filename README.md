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

## Organizations for a team of agents

A second line of work asks how a team of agents should be organized: who works on what, who reads what, and
whose word decides what the team delivers. The code for it is here; its paper is in preparation.

**Templates.** An organization is one short file in
[`orchestrator/org/templates/`](orchestrator/org/templates/). It names the seats, what each role may read and
where it may post, and who holds the four decision rights (direct, accept, allocate, select). There are nine: a
flat team and eight designs taken from human institutions (functional, divisional, pods, investment committee,
matrix, academic lab, red team, startup). A new organization is a new file.

**Three levels.** The same organization can be held in three ways.

| Level | How the organization is held | Where |
|---|---|---|
| Soft | It is described in the agents' prompt, and the program does nothing about it | `charter/`, `committee_charter/` |
| Verified | The same prompt, and a check that a seat's delivery must pass before it counts | `charter/`, `committee_charter/` |
| Hard | The program carries it out and refuses an action the template rules out | `orchestrator/org/`; pods with review seats in `review_teams/` |

A charter is the organization written as a section of the prompt, with its check: `text` and `Record` in
[`charter/rules.py`](charter/rules.py) for pods and in [`committee_charter/rules.py`](committee_charter/rules.py)
for the investment committee. A team with a charter runs on the Swarm program ([`swarm/`](swarm/)), which gives
every member the same tools and one shared budget and organizes nothing. [`pods_claude/`](pods_claude/) starts the pods team with
Claude seats at each of the three levels.

**Trying it, with no model and no tokens.**

```bash
python -m orchestrator.org.dryrun pods hard --probe      # scripted seats on the built-in fixture
python -m orchestrator.org.dryrun committee soft --probe --rounds 3 --out /tmp/committee-soft
python -m orchestrator.org.checker RUN_DIR               # recount a finished run from its log
```

With `--probe` every scripted worker also tries, once a round, each action that the flat team allows, so the
log holds actions that the template rules out: refused under hard binding, carried out and recorded under soft.

A seat's private channel to the broker is a pair of pipes made with `os.mkfifo(..., dir_fd=...)`. On a Python build
without it (`os.mkfifo in os.supports_dir_fd` is false, as on some macOS builds) the tests that open that channel
fail, 60 of 1,147; the HTTP transport, the rehearsal above and every other test run.

**Revised versions.** The nine templates are first designs. Several were revised after their first runs, and a
revision keeps its rules in a package of its own, so that a run of an earlier version can still be replayed
under the rules it ran with. A contract written from a template describes the first version only.

| Version | What changed from the template | Rules and check |
|---|---|---|
| Functional, rolling budget | Stages draw on token grants made in order; the lead's budget, the waiting on tasks and the stop on duplicates reworked | [`orchestrator/org/rolling.py`](orchestrator/org/rolling.py) |
| Functional V2 | The two code seats also build shared tools on request | [`orchestrator/org/tool_library.py`](orchestrator/org/tool_library.py) |
| Functional V3 | Each seat is given only the context of its own job | [`functional_v3/`](functional_v3/) |
| Functional V4 | A tester reports separately on the hypothesis and on what the factor adds; validators may overturn its advice | [`functional_v4/`](functional_v4/) |
| Lab V2 | The PI also comments in the middle and at the end of a round and invites one researcher to present | [`lab_v2/`](lab_v2/) |
| Lab, hands-off PI | The PI names one optional area for each seat and leaves every choice to the researcher | [`lab_autonomy/`](lab_autonomy/), [`lab_delivery/`](lab_delivery/) |
| Matrix V2 | The vote is removed and the program accepts factors; researchers report to both of their leads | [`matrix_v2/`](matrix_v2/) |
| Committee V2 | Preparing and voting are separate sessions; a run with a missing ballot fails | [`committee_v2/`](committee_v2/) |
| Swarm, recall | When every member rests, the unspent budget goes back to the member that started the team | [`swarm_recall/`](swarm_recall/) |
| Swarm, budget stated | The prompt says the team budget is there to be used | [`swarm_use/`](swarm_use/) |

Where a version has a check of its own it is `report(trial, out)` in the package's `host/audit.py`; it reads the
same two files as the rule checker.

**What a check reads.** The rule checker ([`orchestrator/org/checker.py`](orchestrator/org/checker.py)) and the
audits of the two charters read two files of a trial and nothing else: `trial.json`, which carries the template
and the level, and `events.jsonl`, the broker's log. Every `org_action` event holds the action, the target the
rule function saw, the rule and the outcome, so a rule written as a function of those can be replayed over any
run.

**The logs of 28 runs** are in [`org-run-logs/`](org-run-logs/): for each run its `trial.json` and its event log, with
what the teams found taken out. Its README lists the runs, says what was taken out and gives the commands that
replay a run.

**The results of those runs** are in [`org-results/`](org-results/): one table of every run with its tokens and
scores, the scores on the sealed days, what each run would have delivered at each checkpoint of its spending,
refusals and how sessions ended. `python org-results/figures.py` draws the study's nine result figures from them.
Six later runs, each an earlier run with a delivery rule or a rest check that the program carries out, have a
table of their own there.

## What is in this repository, and what is not

**In:** the harness, the experiment code, the agents' prompts, the design and protocol, the registry of runs, the
verdicts of the sealed pass, the tests, a minimal example, and the organization templates, the program that
carries them out, the two charters, the event logs of 28 organization runs without the factors' names,
descriptions and scores, and the result tables of those runs with the programs that draw their figures.

**Not in:** the agents' factors, the other run records (transcripts, libraries, per-factor scores), the market data, and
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
| [`orchestrator/org/`](orchestrator/org/) | Organization templates, the program that carries them out (hard level), the rule checker, a scripted rehearsal |
| [`charter/`](charter/), [`committee_charter/`](committee_charter/) | Pods and the investment committee written as charters (soft level), each with its check (verified level) |
| [`swarm/`](swarm/), [`swarm_claude/`](swarm_claude/) | A team that the program does not organize; the charters run on it |
| [`review_teams/`](review_teams/), [`pods_claude/`](pods_claude/), [`research_runtime/`](research_runtime/) | Pods and the committee with review seats carried out by the program, the pods launchers for Claude seats, and the runtime they share |
| [`functional_v3/`](functional_v3/), [`functional_v4/`](functional_v4/), [`lab_v2/`](lab_v2/), [`lab_autonomy/`](lab_autonomy/), [`lab_delivery/`](lab_delivery/), [`matrix_v2/`](matrix_v2/), [`committee_v2/`](committee_v2/), [`swarm_recall/`](swarm_recall/), [`swarm_use/`](swarm_use/) | Revised versions of the organizations, each with its own rules |
| [`baselines/`](baselines/) | Momentum, reversal, the ten-factor baseline and the brute-force grid |
| [`score/`](score/) | Manifests, the slate (every cell in one file), sealed scoring with receipts |
| [`analysis/`](analysis/) | The registered rules and verdicts, odds of each rule firing on noise, audits, results page |
| [`examples/minimal/`](examples/minimal/) | The runnable example |
| [`notebooks/`](notebooks/) | The pipeline, a factor lab and a trial replay |
| [`docs/`](docs/) | [Harness guide](docs/HARNESS.md), protocol and registry; [DESIGN.md](DESIGN.md) has the architecture |
| [`oos-results/`](oos-results/) | The one sealed pass |
| [`org-run-logs/`](org-run-logs/) | The event logs of 28 organization runs, factor content taken out; replayed by `tests/test_org_run_logs.py` |
| [`org-results/`](org-results/) | The result tables of those runs and the programs that draw the figures from them |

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
