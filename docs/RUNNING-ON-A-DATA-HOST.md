# Running trials on a machine that holds data agents must not see

A machine that holds only the development copy has nothing to hide. A data host holds the whole data
lake, out-of-sample months included, and a laptop may hold price files from other research
(daily prices covering the out-of-sample months are enough). An agent that reads them can write the answers
into a factor, and the sealed score is void.

Your own Claude Code permission settings do not protect anything here: the harness starts Claude
with `--setting-sources ""` and `--permission-mode bypassPermissions`, and Codex with
`--ignore-user-config` and `approval_policy="never"`. The agents' only limits are the harness's.

There are two layers, and a data host needs both:

| Layer | What it does | Covers copies nobody listed |
|---|---|---|
| Trial account | The sweep runs as a separate macOS user that the operating system refuses read access to your home and the lake | yes |
| `--protect PATH` | Each path is denied in every agent session's sandbox and in the factor workers' sandbox | no |

Before any cell, the sweep runs a probe through the real launch path (Claude: the session's
Seatbelt prefix; Codex: a real `codex exec` with the session's permission options, a few thousand
tokens). It must fail to read every protected path, and in the same run read a development file
and write in its workdir. If anything protected is readable, the probe leaves no result or a
control fails, nothing starts. If the account itself can read a protected path, the sweep refuses
unless you pass `--allow-readable-protect`. The result is in `plan.json` under
`runtime.read_guard`, both layers separately. Without `--protect` nothing changes: the run
identity (`variation_id`, `infrastructure_id`) is the same as before, so `--prior` still works.

## One-time setup (you run these; they need your admin password or your logins)

1. **Create the trial account**, a Standard user (not admin), for example `qrtrial`: System
   Settings, Users & Groups, Add User. Or:

   ```bash
   sudo sysadminctl -addUser qrtrial -fullName "QR trial" -password -
   ```

2. **Close your home directory.** Its default mode is `drwxr-x---` with group `staff`, and every
   new user is in `staff`, so the trial account could read `~/Code` and everything else in it.

   ```bash
   chmod 700 ~
   ```

   `~/Library` (iCloud included), `~/.ssh` and `~/.claude` are already owner-only.

3. **Close the lake if it is outside your home** (an external volume, `/opt`, `/Users/Shared`):

   ```bash
   chmod -R go-rwx /path/to/lake
   ```

4. **Put the development copy where the trial account can read it, outside the lake.** The sweep
   refuses a `--protect` path that overlaps the development store.

   ```bash
   sudo mkdir -p /Users/Shared/qr-dev && sudo chown "$USER" /Users/Shared/qr-dev
   cp -R /path/to/qr-scale-data-dev/. /Users/Shared/qr-dev/
   ```

5. **As the trial account** (log in, or `su - qrtrial`): clone the repository, `make install` or
   `pip install -e .` in a virtual environment, then log the CLIs in under that account:
   `codex login`, and for Claude `claude setup-token` and `export CLAUDE_CODE_OAUTH_TOKEN=...`.
   The credentials stay yours to enter.

## Check before the first run (as the trial account)

```bash
ls /Users/<your-user>
```

```bash
ls /path/to/lake
```

Both must print "Permission denied". Then list the services listening on this machine and stop
any that serve market data (a database, Jupyter, a data panel, a broker gateway) while trials run: the
network is open to agents, and a local service bypasses every file permission.

```bash
lsof -nP -iTCP -sTCP:LISTEN
```

## Running

```bash
python -m orchestrator.token_sweep --data /Users/Shared/qr-dev --protect /path/to/lake /Users/<your-user> ...
```

Protecting your home as well puts the research copies (iCloud, `~/Code`) behind the sandbox layer
too. This works only under the trial account, whose checkout and Python are not in your home: the
sweep refuses a `--protect` path that holds the harness code or the Python that runs it. Scoring the sealed OOS stays a separate step under your own account: the trial account's run
directories are readable to you (group `staff`), not the other way round.

## Splitting work across machines

Split by seed, never by team size: every team size of one seed runs on the same machine.
Otherwise machine speed (factor CPU limit, scoring queue) is confounded with the team-size effect.

## Not covered

- **The internet.** Agents can reach it, and the OOS months are public history.
- **Codex's read deny is verified only by the start probe.** The tests here use a stand-in CLI
  that enforces the deny map it receives; the first real check is the probe on a machine with Codex.
