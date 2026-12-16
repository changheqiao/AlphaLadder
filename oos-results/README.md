# The sealed pass

The 125 runs were scored once on 64 sealed sessions, 2026-08-03 to 2026-10-30, on 2026-12-12. The model was
trained on the 392 development sessions. The sealed sessions were kept on a separate machine while the agents
ran, and were copied to the agent host for this pass after all search had ended.

| File | What it is |
|---|---|
| [verdicts.md](verdicts.md) | The registered rules and the verdict on each belief about agent teams |
| [verdicts.json](verdicts.json) | The same with every number behind it, by condition |

Both were written by `analysis/unseal.py`. Its input scores every agent factor by name, so it is not in this
repository.

Before the sealed sessions were opened, the scorer recomputed the development score of all 128 sets; the
largest difference was 0.0 bps a day. No factor failed on any sealed session.

**Names.** These files use the labels of the code. Their names in the paper are in the
[main README](../README.md#names-in-the-code-and-in-the-paper). "Step 5's settings" are those of E4.
