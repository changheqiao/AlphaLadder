# Results of the 28 organization runs

The result tables of the runs whose logs are in [`org-run-logs/`](../org-run-logs/), and the two programs that draw
the study's figures from them. A run has the name of its folder there.

```bash
python org-results/figures.py      # prints the numbers and four tables, writes nine figures to org-results/build/
python org-results/org_charts.py   # writes the nine organizations as charts to org-results/build/organizations.svg
```

`figures.py` needs `matplotlib`, which the `dev` extra installs. The four tables it prints carry the numbers they
have in the study's paper, which is in preparation.

## The three scores

All three are in bps/day, for a run's final set of factors.

- **Development** (`cv_bps`, `dev_bps`): five-fold cross-validation on the 311 development days. The teams worked
  with scores on these days.
- **One fold held out** (`heldout_bps`): the set is chosen on the days of four folds and scored on the fifth, for
  each of the five folds.
- **Sealed days** (`oos_bps`): the final set is fitted once on all development days and scored on the 64 days from
  2026-08-03 to 2026-10-30. No team saw these days.

A standard error (`se_bps`) is over days, for a fixed final set. Each configuration was run once, with seed
1605851573, so an error here does not cover what another run of the same team would give. Tokens are charged
tokens: cached input counts at 0.1. A team was told it had 12,000,000 (`functional-v2`: 11,899,184).

## The tables

| File | Rows | A row is |
|---|---:|---|
| `runs.csv` | 28 | a run |
| `scores.csv` | 24 | a run with a final set, or the ten baseline factors alone (`baseline`), on the three scores |
| `curves.csv` | 163 | a run with a final set at a checkpoint of its spending |
| `held-out-no-gate.csv` | 8 | a run whose gate the template program ran, with the gate left out |
| `pairs.csv` | 253 | two runs with a final set, compared day by day on the development days |
| `repeated-work.csv` | 22 | a run with a final set (the flat run is not in it) |
| `refusals.csv` | 140 | a run, a kind of refusal, a rule and a role |
| `session-ends.csv` | 28 | a run: how its sessions ended and where its unspent budget lay |
| `runs-20261231.csv` | 6 | a later run, in the columns of `runs.csv`; see "Six later runs" |

An empty cell means the run has no such value. Five runs ended without a final set and have no score.

### `runs.csv`

- `model`: the model in every seat. `model_id`: the first 12 characters of the identity of the prediction model
  that scored the run.
- `review`: `pass`, `flagged`, `legacy` or `no_final`. After a run a program reviews it: the metering must be
  complete, every phase must have delivered its output, and the rule checker, the resource record and a leak
  screen must raise no alert. `native_review` is that program's result. `review_method` says what `review` rests
  on: `native`, the program's result; `manual`, flagged by the program and passed by a person; `checks`, the runs
  with Claude seats, which have no review between runs and whose rule check, leak screen and replay of the log
  stand in its place. `legacy` is a run that finished under an earlier set of checks, `no_final` a run without a
  final set.
- `raw`, `folded`: all tokens of the run's sessions, and its charged tokens. `probe_raw`, `probe_folded`: the same
  two counts for the launcher's probe session before the run. `manager_folded`: the charged tokens of the seats
  that are not workers. `allocated`: the tokens the launcher's plan allowed the run.
- `agent_concurrency`, `workers`: model sessions at a time, and processes that computed factors.
- `submitted`, `scored`: submissions, and submissions the program finished scoring. `rounds`: rounds closed.
- `accepted`: distinct factors that could enter the team's pool: those a gate let through, or every submitted
  factor where no seat decides. `candidate_pool`: the pool the final set is chosen from, nominated factors first,
  near copies (correlation above 0.9 in absolute value) dropped, at most 48. `selected`: factors in the final set.
  `selected_after_r1`: those of them submitted after round 1.
- `cv_bps`, `se_bps`: the development score. `baseline_bps`: the ten baseline factors alone on the same days.
  `fold_1` to `fold_5`: the score on the days of one fold. `excluding_1` to `excluding_5`: on all other days.
- `without_gate_bps`: the development score of the set the same selection gives with every reviewed candidate let
  in, for the eight runs whose program recorded it.

### `scores.csv`

`factors` is the size of the final set. `dev_`, `heldout_` and `oos_` are the three scores, each with its standard
error. `oos_days` is 64. `missing_factor_days` counts days on which a factor's code failed on the sealed days and
`factors_dropped` factors whose values could not be reproduced; both are 0 in every row.

### `curves.csv`

The final selection rule applied to the record of a run cut at a checkpoint: what the run would have delivered
had it stopped there. `checkpoint` is the end of a round (`round 1`), every 2,000,000 charged tokens of team spend
(`2M`), or `end`. `charged` is the team's spend by then and `scored` the submissions scored by then.

- `candidates`, `pool`, `selected`, `cv_bps`, `se_bps`: factors that could enter the pool, the pool, the set
  chosen and its development score. `off_by`, at `end`: this score less the one in `runs.csv`.
- `no_gate_…`: the same with the team's gate left out, for the teams with a gate.
- `independent`: factors scored by then that count as independent. In the order in which the program scored
  them, a factor counts if its own score on the large-cap half of the stocks is positive and its correlation
  with every factor counted before it is at most 0.9 in absolute value. `independent_pnl`: the same count with the
  score on all stocks.

### `held-out-no-gate.csv`

At the end of the run, the set chosen from everything the program scored. `cv_bps` and `heldout_bps` are its
development score and its score with one fold held out, `difference_bps` the first less the second, paired by day.
`heldout_1` to `heldout_5`, `cv_1` to `cv_5` and `selected_1` to `selected_5` give, fold by fold, the held-out
score, the development score on the same days and the size of the set chosen without that fold. `same_set` counts
the folds whose set is the one chosen on all days. `gate_worth_bps` is the held-out score with the gate less the
one without, paired by day.

### `pairs.csv`

For every two runs with a final set: the higher development score less the lower one, day by day over the same
311 days (`difference_bps`), its standard error over the days (`se_bps`) and the days on which `first`, the run
with the higher score, was ahead (`days_ahead`). The error holds for these two final sets.

### `repeated-work.csv`

When a seat first puts a candidate to the program, had another seat already put in the same thing? The same means
a correlation above 0.9 in absolute value. The seats could not know it.

- `candidates`, `measured`: candidates put to the program, and those whose values were at hand to compare.
- `copies`, `exact`: candidates covered by another seat's earlier one, and those with a correlation above 0.999.
  `own`: covered only by an earlier one of the same seat. `round_1`: copies made in round 1.
- `known_before`: copies whose original was in the record before the copying seat's session began.
- `to_first_checks`: tokens charged in each session up to the first check of each candidate, summed. `on_copies`:
  the part of it that went into copies. `charged`: the run's charged tokens.

### `refusals.csv`

Kind `organization` is an action the template forbids to the seat. The line with rule `all` gives the run's
number of organization actions (`actions`) and, in `can_refuse`, the rules by which its template has anything to
refuse. Kind `other` is every other rejected command, sorted by the reason the program gave. `count` is the
number of refusals.

### `session-ends.csv`

- `final`, `cv_bps`: whether the run has a final set, and its development score. `budget`, `charged`, `used`,
  `unspent`: what the team was told it had, what it was charged, the share, and the rest.
- `research_sessions`, `other_sessions`: sessions of research work, and all others. `seat_steps`: the number of
  steps, a step being a seat's work in one round or one work period. `sessions_a_step`, `median_tokens_a_session`,
  `median_share_of_target`: sessions for a step, charged tokens of a session, and the share of its token target
  a step used. `never_started`:
  workers without a research session. `whole_budget_prompt`: research sessions whose prompt told the seat to use
  its whole budget.
- `last_…`: how the last session of each step ended. `used_up`: it had reached its token target. `rest`: a member
  of the Swarm went to rest. `report`: a lab seat ended once its report was accepted. `itself`: the model ended
  the session otherwise. `timeout`, `failed`, and `open`, no end in the log.
- `again_by_…`: what gave a seat another session in the same round: the scheduler, a message or a recall (Swarm),
  or the lab's second work period (`window`).
- The unspent budget in parts that add up to `unspent`. `own_choice`: what seats could still have spent in their
  last round when they stopped by themselves. `work_done`: the same where the seat's stage had no work left.
  `timeout`: the same after a timeout. `reserve`: the response reserve of each worker's last session, which no
  seat may spend on work. `not_released`: credited to seats after their last round's targets had been fixed, or
  never credited. `pool_closed`: a stage team's pool when the program found no further round worth opening.
  `no_final`: everything a run had left when it stopped without a final set.

## What the logs confirm

The tables were computed from the full records of the runs. What the published logs hold can be counted again
from them, and it agrees: submissions and scored submissions in all 28 runs, organization actions and refusals in
all 28 (11,849 and 22), and both token counts in 27. The run `pods-first-run` stopped with its sessions open, so
its log has no closed session; its tokens are the usage metered up to then. `tests/test_org_results.py` does the
count.

## Six later runs

`runs-20261231.csv` holds six runs of 2026-12-31 and 2027-01-01 in the columns of `runs.csv`. Each of them is an
earlier run with one or two rules added that the program carries out. The organization, the budgets, the model
and the seed are the earlier run's.

| Run | The earlier run | Rules added |
|---|---|---|
| `committee-v1-delivery` | `committee-v1` | reserve, return session |
| `matrix-v1-delivery` | `matrix-v1` | reserve, return session |
| `committee-v2-first-run-delivery` | `committee-v2-first-run` | return session |
| `lab-v2-first-run-delivery` | `lab-v2-first-run` | return session |
| `committee-verified-rest-opus` | `committee-soft-opus` | the charter's checks, rest check |
| `committee-verified-rest-haiku` | `committee-verified-haiku` | rest check |

- **Reserve.** A seat that still owes a delivery and has fewer than 30,000 tokens of its grant for the phase left
  can only deliver and read its budget. A delivery is a member's votes on the round's candidates, a review or a
  talk.
- **Return session.** A seat whose sessions of a phase ended with a delivery still owed gets one more session of
  30,000 tokens, in which it can only deliver and read its budget. At most once a phase.
- **Rest check.** A researcher of the committee team can go to rest once it has used 90% of its allocation for
  the round, 624,375 of 693,750 tokens. An earlier request is refused, with the count so far.

How to read the rows:

- The scores are development scores. The sealed days were not used for these runs, and the other tables do not
  hold them.
- `committee-v2-first-run-delivery` has no final set. One member's ballot was still missing after its return
  session in round 1, and a run of this version stops there, as the first run did in round 2.
- `matrix-v1-delivery` was flagged by the review program, because phases closed without their delivery, and
  passed by a person (`review_method` is `manual`). `matrix-v1` was flagged for the same reason.
- In the four runs with GPT seats, a session's first reply was charged about 10,000 tokens more than in the
  earlier runs: the list of paths closed to the seat was longer, and the start of the context met the cache less
  often. This weighs on a session of 30,000 tokens.
- Each run was made once, so a difference between a run and its earlier run carries the chance of a single run.

The logs of these runs are not published yet.

## What is not here

The scores day by day, the score of any single factor, and the factors themselves. The programs that computed
the tables read the full records and are not in this repository.
