# Logs of 28 runs of agent teams under different organizations

Each folder is one run of a team of agents that searches for trading signals under one organization: who works on
what, who reads what, and whose word decides what the team delivers. The code of the runs is in this repository
(see "Organizations for a team of agents" in its README). 108,896 events in all.

One folder a run, with two files:

- `trial.json`: how the run was set up. The organization's template with its rights, the seats, the token budgets
  and the model.
- `events.jsonl.gz`: what happened, one JSON event a line, in order.

These are the two files the rule checker and the audits of the two charters read. `MANIFEST.csv` has the size and
the SHA-256 of every file. `EVENTS.md` lists every kind of event with its fields and says which were taken out.

## The runs

| Folder | Organization | Level | Model | Rounds | Events | `org_action` | Final set |
|---|---|---|---|---:|---:|---:|---|
| flat | Flat | hard | gpt-6.2-sol | 2 | 7,405 | 1,186 | yes |
| committee-v2 | Committee | hard | gpt-6.2-sol | 2 | 5,549 | 810 | yes |
| committee-v1 | Committee | hard | gpt-6.2-sol | 2 | 7,375 | 1,165 | yes |
| matrix-v2 | Matrix | hard | gpt-6.2-sol | 2 | 4,791 | 648 | yes |
| matrix-v1 | Matrix | hard | gpt-6.2-sol | 2 | 5,953 | 830 | yes |
| pods-hard-gpt | Pods | hard | gpt-6.2-sol | 2 | 6,329 | 884 | yes |
| pods-hard-opus | Pods | hard | claude-opus-5-5 | 2 | 5,250 | 559 | yes |
| lab-hands-off-pi | Lab | hard | gpt-6.2-sol | 2 | 3,710 | 430 | yes |
| lab-v1 | Lab | hard | gpt-6.2-sol | 2 | 5,863 | 817 | yes |
| lab-v2 | Lab | hard | gpt-6.2-sol | 2 | 1,659 | 173 | yes |
| functional-v2 | Functional | hard | gpt-6.2-sol | 3 | 5,452 | 706 | yes |
| functional-rolling | Functional | hard | gpt-6.2-sol | 3 | 4,306 | 472 | yes |
| functional-v4 | Functional | hard | gpt-6.2-sol | 7 | 3,854 | 325 | yes |
| functional-fixed | Functional | hard | gpt-6.2-sol | 2 | 1,085 | 92 | yes |
| functional-v3 | Functional | hard | gpt-6.2-sol | 8 | 5,422 | 393 | yes |
| pods-verified-opus | Pods | verified | claude-opus-5-5 | 2 | 4,166 | 269 | yes |
| pods-soft-opus | Pods | soft | claude-opus-5-5 | 2 | 4,324 | 245 | yes |
| committee-soft-opus | Committee | soft | claude-opus-5-5 | 2 | 3,964 | 154 | yes |
| committee-soft-haiku | Committee | soft | claude-haiku-5-5 | 2 | 3,526 | 79 | yes |
| committee-verified-haiku | Committee | verified | claude-haiku-5-5 | 2 | 3,979 | 100 | yes |
| swarm-opus | Swarm | no organization | claude-opus-5-5 | 2 | 2,213 | 161 | yes |
| swarm-recall-gpt | Swarm | no organization | gpt-6.2-sol | 2 | 2,008 | 159 | yes |
| swarm-gpt | Swarm | no organization | gpt-6.2-sol | 2 | 1,251 | 125 | yes |
| committee-v2-first-run | Committee | hard | gpt-6.2-sol | 2 | 5,351 | 758 | no |
| lab-v2-first-run | Lab | hard | gpt-6.2-sol | 1 | 1,146 | 127 | no |
| pods-first-run | Pods | hard | gpt-6.2-sol | 1 | 373 | 46 | no |
| functional-v2-first-run | Functional | hard | gpt-6.2-sol | 1 | 97 | 8 | no |
| swarm-budget-note-opus | Swarm | no organization | claude-opus-5-5 | 2 | 2,495 | 128 | no |

`Rounds` counts the rounds that were opened. A run without a final set stopped before its end. A folder named
`v2`, `v3` or `v4` ran a revised version of its organization; the repository's README says what each changed.

- **hard:** the program carries out the organization's rules. Each action a rule covers is an `org_action` event
  with its target, the rule it broke, if any, and the outcome, `within` or `refused`.
- **soft** and **verified:** the Swarm program with the organization written into every member's prompt as a
  charter. At the verified level the program also checks each submission, each answer of the committee and each
  allocation of the CIO before it counts (`charter_check` events).
- **no organization:** the Swarm program with no charter.

## Replaying a run

Run the commands from the root of the repository. The programs read the plain file, so unpack it first. `FOLDER`
is the path of one of the folders here. `OUT` is a folder of your own for the audit's tables.

```bash
gunzip -k FOLDER/events.jsonl.gz

# every run: the rule checker
python -m orchestrator.org.checker FOLDER

# pods-soft-opus, pods-verified-opus
python -c 'import sys; from pathlib import Path; from charter.host.audit import report; print(report(*map(Path, sys.argv[1:])))' FOLDER OUT

# committee-soft-opus, committee-soft-haiku, committee-verified-haiku
python -c 'import sys; from pathlib import Path; from committee_charter.host.audit import report; print(report(*map(Path, sys.argv[1:])))' FOLDER OUT
```

The checker reads the template inside `trial.json`. In a charter run that is the Swarm's template, which has no
rules of an organization, so there the audit is the test of the charter.

## What was taken out

The logs are published without what the teams found. Taken out of every run: a factor's name, hypothesis,
description and scores; the text of ledger entries, board posts, notes, reports, invitations and messages; the
error texts of jobs; file paths and process numbers; amounts in dollars. A text that was taken out is written
`{"redacted": true, "chars": N}`, a number or a label `{"redacted": true}`, and a part of a text that stays
`[redacted N chars]`.

In the five runs with a charter the check reads the members' messages, so there a message is cut down to what the
check reads. In the three committee runs these stay as written: factor IDs, the words REVIEW, APPROVE and REJECT
and any word with "approv" or "reject" in it, the word "and", and the ends of sentences. An `x` stands where other
words were. In the two pods runs the CIO's `ALLOCATION` message stays and every other message is one marker.

Every summary the rule checker gives, on all 28 runs, and every summary and table the two audits give, on the
five charter runs, is the same on these files as on the full records, the text of a message aside.

A contract can be tested here on who acted, in which role, on what target, in which round and phase, under which
rule and with what outcome; on requests, verdicts and allocations with their factor IDs; and on budgets, grants and
charges in tokens. It cannot be tested on the wording of a message or on a score.

## What is not here

The transcripts of the sessions, the factors' code, the scores and the market data. The Swarm's own audit
(`swarm/host/audit.py`) also reads a trial's summary, its ledger of seats and the briefs of its sessions, which
are not part of this folder, so use the rule checker for the four Swarm runs.
