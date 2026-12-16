# Task

Find factors that, at 15:00 New York time, predict each S&P 500 member's return from 15:00 to
the official close.

## How factors are judged

- A fixed LightGBM model, owned by the harness, combines a set of 1 to 32 factors into one
  prediction per stock per day. You do not train or tune the model.
- The prediction becomes a dollar-neutral portfolio: weights `w = f - mean(f)` across that
  day's stocks, scaled so `sum |w| = 1`, opened at 15:00 and closed at the close.
- The score is the portfolio's mean daily PnL in basis points, before costs. Large moves
  predicted right add more than small ones.
- The final score is computed once, on later days that nobody in this experiment can see.
  `qr-evaluate` shows time-series cross-validation inside the development period
  (2025-01-02 to 2026-07-31).

## This is quantitative research: guard against overfitting

Intraday returns are mostly noise, and a good factor here has a daily correlation with the
target of a few percent. Try enough ideas against the same data and some will look good by luck;
those fail on the unseen days that decide the score. Work the way a careful quant researcher does:

- Start from an economic or behavioural reason for why a factor should predict the last hour,
  and write it in `--why`.
- Prefer simple factors with few parameters. Do not tune windows or thresholds to the CV score.
- Trust a result only if it holds in most CV folds and in sub-periods, not just on average.
- Keep count of how many variants you tried; the more you tried, the higher the bar.
- A small set of distinct, well-founded factors beats a large set of near-copies.

## The baseline to beat

`baseline_factors/` holds ten standard factors (intraday momentum, the first half hour, the half
hour before 15:00, overnight gap, prior-day return, last-hour seasonality, sector-relative move, volatility,
relative volume, size). The brief gives their cross-validated score as one set
(`baseline.cv_pnl_bps`). The aim is a set that beats it by as much as the evidence allows. You
may reuse, change or combine these files. Submitting one unchanged adds nothing new: results
show how close a factor is to each baseline factor.

## Writing a factor

A factor is one Python file that defines `factor(day)` and returns `{ticker: float}`.
`example_factor.py` in this directory is a working example. You may import only the standard
math modules, `numpy` and `pandas`. The harness runs `factor(day)` once per day, with at most
10 seconds per day, and refuses code that touches files, the network or the interpreter.

`day` gives data up to 14:59 of that day and nothing later:

| call | returns |
|---|---|
| `day.date` | `"YYYY-MM-DD"` |
| `day.today()` | DataFrame indexed by `(ticker, minute)`, minutes `"09:30"` … `"14:59"`, columns `open high low close volume` |
| `day.minutes(k)` | the previous `k` full sessions, indexed by `(date, ticker, minute)`, minutes `"09:30"` … `"15:59"` |
| `day.daily(k)` | the previous `k` sessions' daily OHLCV, indexed by `(date, ticker)` |
| `day.universe()` | today's tickers (point-in-time S&P 500 membership) |
| `day.sector()` | Series of sector names indexed by ticker |
| `day.shares()` | Series of shares outstanding indexed by ticker |

Factors often use only `today()`. The other calls open many more ideas:

- `day.minutes(k)`: the same minute of past days (time-of-day volume and volatility profiles,
  each stock's usual last hour), or yesterday's afternoon and close.
- `day.daily(k)`: multi-day returns, distance from highs and lows, past volatility, turnover.
- `day.shares()` with prices: market value and turnover; `day.sector()`: peer groups and
  sector-neutral versions of any signal.

## Exploring the data yourself

Run your own scripts with `qr-python script.py`. It has numpy, pandas and `qrbase.research`, which
reads the development data (`QR_DEV_STORE`):

```python
from qrbase import research as R
days = R.sample_days(60, seed=123)       # use your research seed
panel = R.panel("my_factor.py", days)    # (date, ticker): value, target, size, sector
print(R.score(panel))                    # daily IC, rank IC, direct PnL, by CV fold
day = R.dayview(days[0])                 # the `day` object factor(day) receives
```

`R.panel` also takes a function, so you can compute several candidate features in one script and
compare them before writing factor files. The target is the scored label; use it to test a
reason, not to tune windows and thresholds.

## Tools

| command | what it does |
|---|---|
| `qr-python SCRIPT` | run your own analysis script with numpy, pandas and `qrbase.research` |
| `qr-quick FILE [--days K]` | screen a factor without the model: daily IC, rank IC and direct PnL with standard errors, by CV fold, and its closest earlier factors. All days by default (their values are then reused if you submit the same file); `--days 60` is faster and noisier |
| `qr-submit FILE --name NAME --why REASON [--builds-on ID ...]` | submit a factor; it is computed and scored alone, and the result lists its closest earlier factors. `--builds-on` names the factors it develops |
| `qr-evaluate ID [ID ...] --wait` | cross-validated score of a set of 1 to 32 factors |
| `qr-evaluate --job JOB` | result of an evaluation that was still running |
| `qr-library` | factors you are allowed to see, with their scores |
| `qr-board` / `qr-post TEXT [--kind finding\|dead_end\|idea]` | read or write the shared board, where the design has one |
| `qr-budget` | budget left in this session |

The brief says who you are, any assignment, the round and the budget when one is set. Trials
with multiple sessions reuse your working directory. Keep your notes in `NOTES.md` there and
update them as you go. Work without asking questions.
