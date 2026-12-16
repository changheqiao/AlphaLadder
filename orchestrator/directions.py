"""How a team's work is divided, and what the replicate seed changes.

The 2026-11-25 pilot gave agent i the i-th of eight fixed directions. Team size and topic
coverage then moved together (N = 2 got the first two topics, N = 4 the first four), and N = 16
repeated N = 8's topics twice. This module fixes both:

- one pool of 16 directions, so no team up to 16 repeats a direction;
- `random_direction`: each seed shuffles the pool once, and a team of N takes the first N.
  Teams of one seed are nested (N = 2 is inside N = 4 is inside N = 8), which pairs the
  comparison between sizes. Across seeds every direction is equally likely at every size, so a
  size is never tied to particular topics;
- `open`: no direction for anyone; agents differ only by their research seed and sampling.

Every agent also gets its own research seed, derived from the replicate seed, for any random
choice it makes (which days to inspect first, which tickers to sample).
"""
import hashlib
import random

POOL = (
    ("trend", "Intraday trend over several windows: open to 14:59 and the last 30, 60 and 120 minutes"),
    ("reversal", "Short-term reversal inside the day: overextended moves in the last 5 to 30 minutes"),
    ("range", "Where the 14:59 price sits in the day's range; new intraday highs and lows"),
    ("vwap", "Price against the day's volume-weighted average price and its changes"),
    ("volume_surprise", "Volume against what is usual for the same time of day; volume surprises"),
    ("flow", "Order-flow proxies from bars: volume on up minutes against down minutes, bar imbalance"),
    ("volatility", "Volatility level and change: realized volatility, morning against afternoon"),
    ("shape", "Shape of the day's returns: skewness, jumps, the largest one-minute moves"),
    ("gap", "The overnight gap and how the day treated it: gap fill against continuation"),
    ("multi_day", "Multi-day returns and reversal: 1 to 20 day returns, distance from recent highs"),
    ("seasonality", "Last-hour seasonality: how each stock moved from 15:00 to the close on past days"),
    ("sector", "Sector and peer relative moves: the stock against its sector, sector momentum"),
    ("beta", "Market co-movement: intraday beta and correlation with the cross-sectional average"),
    ("liquidity", "Liquidity and price impact: Amihud-type ratios, high-low spread proxies"),
    ("size", "Size, price level and turnover, and their interactions"),
    ("transform", "Cross-sectional transforms and interactions: ranks, normalization, conditioning one "
                  "signal on another"),
)
DIVISIONS = ("random_direction", "open")


def assign(division, n, seed):
    """Directions for agents 1..n, as (key, text) pairs, or None under `open`."""
    if division not in DIVISIONS:
        raise ValueError(f"Unknown division {division!r}; choose from {DIVISIONS}")
    if type(n) is not int or n < 1:
        raise ValueError("A team has at least one agent")
    if division == "open":
        return [None] * n
    if n > len(POOL):
        raise ValueError(f"random_direction supports at most {len(POOL)} agents without repeats")
    order = list(range(len(POOL)))
    random.Random(f"directions:{seed}").shuffle(order)
    return [POOL[i] for i in order[:n]]


def research_seed(seed, agent):
    """A per-agent seed for the agent's own random choices, stable across team sizes."""
    return int(hashlib.sha256(f"research:{seed}:{agent}".encode()).hexdigest()[:8], 16)
