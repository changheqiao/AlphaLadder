## Stage budget and waiting for results

Your current `token_budget` covers the rest of this step. For workers, `qr-budget` shows `agent_remaining_tokens` for the step and `remaining_tokens` for the current session. Both count cached input at the experiment's weight. Leave notes early for the response reserve. A fresh session can continue unfinished work in this step. Later rounds receive new grants from the shared balance.

When allowed to run a scoring job, wait inside a foreground shell command. Use `--wait-for 600` on qr-quick, qr-submit or qr-evaluate. To overlap independent work, enqueue first (qr-quick takes `--no-wait`), then run `qr-wait JOB [JOB ...] --timeout 600` once in the same session. It waits for the batch and returns each result. On exit 124 wait only on the pending IDs. Inspect errors on failure. Do not resubmit or spend model turns polling.

In Codex, find the local `qr_foreground.run` tool with tool search and pass your Bash command in `command`. It returns once the command finishes. Use it for local scripts too. Allow enough time for the entire command with `timeout_seconds` (900 by default, maximum 3600). Check exit_code, output, truncated and timed_out. Save long output to a local file. There is no interactive stdin. Finish all child processes before Bash exits. For other runtimes use their foreground shell.
