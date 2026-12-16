# Problem statement (frozen 2026-11-24)

This file defines the task, the score and when the project ends. Once committed it does not
change. Anything learned later goes into a new version of the project, not into this file.

**Revision 2026-11-25 (the only one; before any agent run).** This was made a research
project scored before trading costs. The original score charged 2 bps per side, a flat 4 bps a
day for every non-empty set. On the development data that flat charge exceeded the gross PnL of
every baseline, so an empty set would have won, and the cost added no information to comparisons
between arms. Changes: the primary score is PnL before costs, IC and rank IC are reported next to
it, and a submitted set holds 1 to 32 factors. The original text is in git history (`922874b`).

## Question

> Measure how performance scales with the number of agents on a hard problem, and explain
> where the curve bends and why.

The hard problem is quantitative research with no right answer: find predictive factors in
intraday stock data. The agents only find factors; a fixed LightGBM model owned by the harness
combines them into a strategy. Performance is that strategy's PnL, before costs, on out-of-sample
data that no agent can see.

## Task given to the agents

Find factors that, at 15:00 New York time, predict each stock's return from 15:00 to the official
close.

- **Universe:** S&P 500 constituents as of each day (point-in-time membership, maintained daily).
- **Inputs:** one-minute OHLCV bars, plus each stock's sector and shares outstanding. On day *t*
  a factor may use all bars of earlier days and the bars of day *t* up to 15:00. The harness
  computes every factor and supplies only this data, so nothing later can be read.
- **Target:** `close_t / price_15:00,t - 1`, where `price_15:00` is the close of the 14:59 bar
  and `close_t` is the official closing price. Early-close days are excluded.
- **Deliverable:** a set of **1 to 32 factors**. Each factor is a Python function
  `factor(day) -> {ticker: float}` (standard library plus numpy/pandas), run by the harness one
  day at a time, at most 10 s per day. Choosing which factors go into the set is part of the task.
- **Evaluation tool:** agents may call `evaluate(factor_set)` at any time. It trains the fixed
  model with time-series cross-validation inside the development period and returns the fold
  scores. Every call is logged.

## Fixed model (owned by the harness, same for every arm)

- LightGBM regression. Its hyperparameters are written in `harness/model.json` and committed
  before any agent run.
- The target is the 15:00-to-close return, demeaned across stocks each day. The inputs are the
  submitted factors only.
- The final model is trained once on the whole development period, then predicts every
  out-of-sample day.

## Data split

| Part | Dates | Who sees what |
|---|---|---|
| Development | 2025-01-02 – 2026-07-31 | agents read all of it and split it into training and validation however they like |
| Out-of-sample | 2026-08-03 – 2026-10-30 (August, September, October) | no agent sees anything; scored once at the end |

## Score

The model's daily prediction `f` becomes a portfolio built the same way for every submission:
- weights `w_i = f_i - mean(f)` across the universe, scaled so `sum |w_i| = 1`;
- dollar-neutral, opened at 15:00 and closed at the close;
- no trading costs are charged. The daily score is `PnL_t = sum_i w_i r_i` in bps, which weights
  each stock's return by the size of its predicted deviation, so large moves called right count
  more than small ones.

**Primary score:** mean daily PnL in bps over the out-of-sample days, with a 95% confidence
interval from resampling days. Two arms are compared on their paired daily PnL differences over
the same days (bootstrap CI and sign-flip test).
**Secondary:** the daily cross-sectional IC and rank IC; the t-statistic and annualized Sharpe of
daily PnL; the break-even cost per side (mean daily PnL / 2, since the portfolio trades its gross
twice a day); and scores on sub-blocks (each month; large-cap and small-cap halves).

## What is compared

- **Agent arms:** N = 1, 2, 4, 8 agents, each with the same budget B, with R replicates per N.
  B and R are fixed after the pilot so that the whole sweep fits the budget below. If the score is
  still rising at N = 8 and the budget allows, add N = 16. The multi-agent design itself is
  specified separately in DESIGN.md.
- **Compute-matched arm:** one agent with budget N × B, for N = 2, 4, 8.
- **Baselines** (written by us, frozen, scored the same way):
  1. zero (no trade);
  2. intraday momentum: the return from the open to 15:00;
  3. intraday reversal: minus that return;
  4. the fixed LightGBM model on ten standard factors (returns over several windows, volatility,
     volume, size), so this baseline differs from the agent arms only in the factors.

## Explaining the bend

For each arm, as a function of N, we record:
- the final strategy's score on the development period (cross-validated, as the agents saw it)
  and on out-of-sample;
- the exact number of `evaluate` calls and of distinct factors tried, from the harness log;
- how much the agents' factors duplicate each other (correlation between factors).

The bend is explained only with these measurements.

## Deliverables

1. **One results figure, four panels.**
   - A: out-of-sample PnL vs N, with each run as a dot, the compute-matched single-agent line,
     and the four baselines.
   - B: in-sample vs out-of-sample PnL vs N; the gap between them is the overfitting.
   - C: `evaluate` calls and distinct factors tried vs N.
   - D: the proposed fix vs the original design at the bend.
2. **A results page** showing the figure, a table of every run (N, spend, in-sample and out-of-sample
   PnL, Sharpe), a factor table (each submitted factor's own out-of-sample IC and PnL and its
   contribution to the model), and the audit (no access to out-of-sample data, spend per run).
3. **A short write-up** in paper form: question, setup, result, why the curve bends, the fix, limits.
4. **The repo**, where one command reproduces a trial and its score.

## Done

The project is finished when all of the following hold:

1. This file, the harness, the fixed model, the scorer and the baselines are committed before
   any real agent run.
2. A pilot has fixed B, and the value is committed before the sweep.
3. Every arm has run with all of its replicates.
4. The results show all four panels of the results figure, including one proposed fix tested
   once at the bend.
5. A write-up and results page are published, and one command reproduces a trial.

**Budget.** Everything, pilot included, is designed to cost **$100** in model spend. **$200** is a
hard cap: if spend reaches it, the project stops and the write-up reports what was run. No
extensions; further ideas go in a "next version" list.

## Known limits

- Shares outstanding may not be point-in-time. Every agent and baseline sees the same data, so
  this does not bias the comparison between arms, but absolute PnL may be slightly optimistic.
- One task, one out-of-sample period (64 trading days), one agent model, one combining
  model.
