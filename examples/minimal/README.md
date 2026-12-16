# Minimal example

```sh
make example                       # or: python examples/minimal/run.py --output runs/minimal
```

The example runs the whole pipeline in about a minute, with no model and no API key:

1. **Synthetic store.** It writes 30 made-up tickers with one-minute bars over 16 sessions
   ([`qrbase/fixture.py`](../../qrbase/fixture.py)). A signal is planted in the 15:00-to-close return.
2. **The ladder, L0 to L3.** It runs the same two-agent team through each design: two rounds, one seed and
   one token budget. A scripted researcher, [`ScriptedResearcher`](run.py), stands in for the model. Each
   round it does three things:
   - It submits a known idea (one of the ten baseline factors) and an idea of its own.
   - From L1 up, it submits a rescaled copy of a factor from the team's library that builds on it.
   - From L2 up, it posts a finding to the board.
3. **Seal.** `score.manifest` bundles the four trials' factor code and final sets into one hashed manifest.
4. **Score once.** `score.score_oos --rehearse-from` holds out the last four sessions. It trains the fixed model
   on the rest and scores every final set on the held-out sessions. It writes a lock and an audit log next
   to the output.
5. **Results page.** `analysis.results_page` writes `report/index.html`.

```
design               accepted refused builds on posts final set   dev CV held out
L0 isolated                 8       0         0     0         2    77.34    84.20
L1 shared_library           9       0         1     0         2    77.34    84.20
L2 shared_board             9       0         1     4         2    77.34    84.20
L3 shared_ledger            4       6         0     4         4    60.94    70.37
```

The table's columns, all in bps a day before costs where they are scores:

| Column | Meaning |
|---|---|
| accepted | factors in the team's library |
| refused | near-copies turned away by the L3 novelty gate (\|corr\| > 0.7 with the baseline or the library) |
| builds on | submissions that develop a teammate's factor (`qr-submit --builds-on`) |
| posts | board posts |
| final set | factors in the team's final set |
| dev CV | the final set's development cross-validation |
| held out | the final set's score on the held-out sessions |

The store has a single signal, which the baseline's momentum already carries. So the L3 gate refuses every
re-discovery of it, and L3 keeps only the scripted researcher's noisier idea. With real agents and real
data, these differences are what the experiments measure.

Everything is written under the output folder:
- the store;
- each trial's event log, session transcripts, library, ledger and summary;
- the manifest, the scores and the report.

[notebooks/03_trial_replay.ipynb](../../notebooks/03_trial_replay.ipynb) replays a trial.

## Next steps

**L4 and L5.** These rungs need agents for the reviewer, lead and engineer roles. The tests script them:
[`tests/test_review_team.py`](../../tests/test_review_team.py) and
[`tests/test_lead_team_v2.py`](../../tests/test_lead_team_v2.py).

**Real agents on the synthetic store.** This is a cheap end-to-end check of your setup.
1. Install Claude Code or the Codex CLI.
2. Set its credentials in the shell.
3. Run the launcher with `--data fixture`:

```sh
python -m orchestrator.token_sweep --data fixture --output runs --name try-l2 \
  --provider claude --transport claude --model claude-sonnet-5-5 --effort high \
  --arms 2 --seeds 1605851573 --total-tokens 2000000 --rounds 2 --cached-weight 0.1 \
  --visibility shared_board
```

Before any session starts, the launcher refuses settings it cannot honour. One example is a round budget too
small for a session's reserve. L5 also needs a reading pack: a folder of papers and notes, passed with
`--reading DIR`. Real-agent runs need macOS, because sessions and factor code run under `sandbox-exec`.
`python -m orchestrator.token_sweep --help` lists every option.
[`docs/experiments/PROTOCOL-v2.md`](../../docs/experiments/PROTOCOL-v2.md) has the commands for each design.

**Your own data.** [`qrbase/data.py`](../../qrbase/data.py) reads two layouts:
- **The synthetic layout** (`store.json`). It holds five arrays:
  - `bars`: days × tickers × 390 minutes × OHLCV;
  - `member`;
  - `sector`;
  - `shares`;
  - `target`.
  `seal_store()` writes this layout.
- **The export layout** of the real study. It adds `daily`, `price_1500`, the CSV indices and `SHA256SUMS`.
  [`tests/native.py`](../../tests/native.py) builds a small store in this layout, with the awkward cases of
  real data: halts, an early close, a renamed ticker.

The study's dates and its 14:59 cutoff are constants at the top of `qrbase/data.py`.

**A real sealed pass.** The sealed store sits on a machine no agent can reach. Follow these steps:
1. Seal each trial (`score.manifest`).
2. Build one slate of every cell (`score.slate`).
3. Rehearse on development data (`score.score_slate --rehearse-from`).
4. Run `score.score_slate --oos` once. It leaves receipts beside the slate and every manifest that refuse
   a second pass.

[`docs/HARNESS.md`](../../docs/HARNESS.md#one-pass-over-everything) has the commands.
