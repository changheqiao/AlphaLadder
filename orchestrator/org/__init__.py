"""Organization templates: one file per organization, run under soft or hard binding.

A template names the seats of a team, what each role may read and where it may post, and who holds
the four decision rights (direct, accept, allocate, select). `template.load` reads and checks the
file, `rules.Rules` turns it into the seat list and the one rule function `breach`, `prompts`
writes each seat's role section, `broker.OrgBroker` and `scheduler.OrgScheduler` run the team, and
`checker.check` replays the rule function over a finished run's event log.

Both bindings give every seat the same prompt and run the same machinery (the gate's votes, the
directions, the allocator's moves). Under hard binding the broker refuses an action the rule
function names; under soft binding it carries the action out and records it.

All nine templates in `templates/` run: flat, divisional, pods, committee, red_team, lab, startup,
functional and matrix. A template that needs machinery the harness lacks loads and refuses to start
(`Rules.unbuilt`). Functional adds stages: work passes from stage to stage inside a round
(`broker.Pipeline`). Matrix adds a lead for every group and two leads over every worker, whose
directions each take a share of the worker's submissions in a round.

    python -m orchestrator.org.dryrun pods hard --probe     # scripted seats, fixture data, no model
    python -m orchestrator.org.checker RUN_DIR              # recount a run from its log

Nothing here changes a run without a template: the designs of AlphaLadder (L0 to L5) keep their
code paths, prompts and events.
"""
