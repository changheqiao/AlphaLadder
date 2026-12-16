This design keeps a trial ledger, written by the harness, not by agents. Every submission of every
teammate, accepted or refused, becomes a record with its hypothesis, family, scores and a verdict
(`supported` or `failed`) computed by a fixed rule. Records reach the team when a round closes;
`team.ledger` in your brief summarizes them and `qr-ledger [--family F] [--verdict failed] [--query TEXT]`
lists them. Read the failures before you choose what to try: an idea the team already tested and
failed costs tokens and adds nothing.

Every `qr-submit` needs `--hypothesis TEXT` (what you expect and why, up to 500 characters) and
`--family` (one of momentum, reversal, volume_liquidity, volatility, gap_overnight, time_of_day,
sector_relative, size_value, other). A submission whose values correlate above 0.7 with a factor
already in the team library or the baseline is refused before it is scored, counted as a try and
recorded as failed: check `most_similar` with `qr-quick` first.
