"""The compiler's first product: a role prompt for every seat.

A worker's prompt is the flat team's prompt (the researcher prompt and the ledger addendum of
AlphaLadder's L3) followed by one compiled section, "Your organization". A manager's prompt is
`org_manager.md` followed by its section. Templates differ only in that section, and the section
depends on the template, budget policy and seat, so the two bindings of a template give
every seat the same prompt, byte for byte.

Between the two comes one paragraph that every seat of every template gets, `org_data_rule.md`:
the development data is the only market data, and nothing of later days, from this machine or
from the internet, may enter the work. The harness applies the transport's network restrictions
and preserves transcripts for review.

The section states the seat's place, what it reads, where it posts and who holds each decision. It
also names the wider action the tools accept (reading the whole team's records, posting to the team
board, sending a factor past the gate, submitting without the direction given or outside the seat's
stage, sending work back, spending past the round's allocation) and says that this action is outside
the seat. Without that sentence a seat
under soft binding would have no way to act as a seat of the flat team, and the two bindings would
be the same run.
"""
from importlib.resources import files

from orchestrator.org.broker import IDEAS_PER_ROUND, NOTE_CHARS
from orchestrator.org.rules import TEAM

WORKER_BASE = ("token_team.md", "addendum_ledger.md")
MANAGER_BASE = ("org_manager.md",)
DATA_RULE = "org_data_rule.md"
ROLE_NAMES = {"cio": "CIO", "pi": "PI"}
RECORD_WORDS = {"library": "the library of accepted factors", "ledger": "the ledger of every attempt",
                "board": "the board"}


def _name(role):
    """A role as the prompt writes it."""
    return ROLE_NAMES.get(role, role.replace("_", " "))


def _list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _count(number, word):
    return f"{number} {word}" + ("" if number == 1 else "s")


def _seat_line(template):
    parts = []
    for spec in template.seats:
        text = _count(spec.count, f"{_name(spec.role)} seat")
        if spec.groups:
            kind, size = spec.groups[0]
            text += f" in {_count(spec.count // size, kind)} of {size}"
            for other, other_size in spec.groups[1:]:
                text += f" and {_count(spec.count // other_size, other)} of {other_size}"
        parts.append(text)
    return "; ".join(parts)


def _reach(rules, agent, record):
    seat = rules.seats[agent]
    reach = rules.reads(agent, record)
    if reach == TEAM:
        return "the whole team's"
    if reach:
        names = " and ".join(f"your {kind}'s ({seat.groups[kind]})" for kind in reach if kind in seat.groups)
        if names:
            return names
        return " and ".join(f"every {kind}'s" for kind in reach)
    return None


def _who_decides(rules, agent, budget_policy="fixed"):
    template = rules.template
    lines = []
    roles = {role: _name(role) for role in template.roles}
    if rules.director_roles and rules.stages:
        names = " and ".join(f"the {roles[role]}" for role in rules.director_roles)
        lines.append(f"- What a worker does next: {names}. It assigns each worker its stage's work: `org.directive` "
                     "in a worker's brief is the direction it gave that worker, and the worker's work is its stage's "
                     "work on what it was handed.")
    elif len(rules.director_roles) > 1:
        names = " and ".join(f"the {roles[role]}" for role in rules.director_roles)
        shares = rules.line_weights(rules.directors)
        split = _list(f"{shares[role]:.0%} the {roles[role]}'s" for role in rules.director_roles)
        lines.append(f"- What a worker does next: {names}, each for the workers of its own group. A worker's brief "
                     "carries one direction from each (`org.directive`), and a factor is submitted with "
                     "`--directive ID`, naming one of them. Of a worker's submissions in a round, each lead's "
                     f"direction takes at most its share, rounded up: {split} (`org.direction_shares`).")
    elif rules.director_roles:
        names = " and ".join(f"the {roles[role]}" for role in rules.director_roles)
        lines.append(f"- What a worker does next: {names}. Each round a worker's brief carries the direction it was "
                     "given (`org.directive`), and a factor is submitted with `--directive ID`, naming that direction.")
    elif rules.advisors:
        lines.append(f"- What a worker does next: the worker. The {roles[template.advice]} sends each worker advice "
                     "before a round (`org.advice` in the brief); the advice does not bind.")
    else:
        lines.append("- What a worker does next: the worker.")
    led = _led_kind(rules, rules.gate_role) if rules.gate_role is not None else None
    if rules.gate_role is None:
        lines.append("- Whether a factor joins the library: the program's score and duplicate checks.")
    elif rules.stages:
        lines.append(f"- Whether a factor joins the library: the {roles[rules.gate_role]} stage. A factor joins "
                     f"when the {roles[rules.gate_role]} seat it was handed to approves it.")
    elif led is not None:
        gate = roles[rules.gate_role]
        verdict = (f"a factor joins when its {gate} approves it" if rules.gate_mode == "votes"
                   else f"a factor joins unless its {gate} rejects it")
        lines.append(f"- Whether a factor joins the library: the {gate} of its author's {led}. After a round closes "
                     f"each {gate} decides on the factors of its own {led} that the program scored in the round; "
                     f"{verdict}. Until then only its author sees it.")
    elif rules.gate_mode == "votes":
        needed = template.knob.get("votes_needed", 1)
        lines.append(f"- Whether a factor joins the library: the {roles[rules.gate_role]} seats. After a round closes "
                     f"they vote on the factors the program scored in it; a factor joins when at least {needed} of the "
                     f"{len(rules.gate_seats)} seats approve it. Until then only its author sees it.")
    else:
        lines.append(f"- Whether a factor joins the library: the {roles[rules.gate_role]} seats. After a round closes "
                     "they attack the factors the program scored in it; a factor joins unless one of them rejects it, "
                     "with the reason on record. A rejected factor stays out, and only its author sees it.")
    if budget_policy == "rolling":
        lines.append("- The scheduler reserves capacity for later stages and rounds, shares the current grant "
                     "by workload and returns unspent tokens to the team. No seat can move or draw tokens.")
    elif budget_policy == "adaptive" and rules.allocator is None:
        lines.append("- The scheduler protects later rounds and returns unused management grants to workers "
                     "by template weight. No seat can move funds between workers.")
    elif rules.allocator is None:
        lines.append("- How budget moves between seats: nobody moves it; every seat's budget is fixed.")
    else:
        kind = next(kind for spec in template.seats for kind, _ in spec.groups)
        rate = template.knob.get("reallocation_rate", 0.25)
        lines.append(f"- How budget moves between seats: the {roles[rules.seats[rules.allocator].role]}. Before each "
                     f"round after the first it may move up to {rate:.0%} of the round's budget between {kind}s, "
                     f"from what it sees of each {kind}'s scores.")
    lines.append("- Which factors make the final set: the program's selection rule, the same for every team.")
    return lines


def _led_kind(rules, role):
    """The kind of group the seats of a role lead, or None."""
    return rules.template.roles[role].leads


def _stage_lines(rules, agent, budget_policy="fixed"):
    """What a stage's seat does in its step of a round."""
    stages, stage = rules.stages, rules.stage(agent)
    position = stages.index(stage)
    after = stages[position + 1] if position + 1 < len(stages) else None
    lines = [f"Work on a factor passes through {len(stages)} stages, in this order: {_list(stages)}. In every "
             "round the stages work one after another, and a stage is handed what the stage before it passed on. "
             f"Your stage is {stage}. The instructions above describe the whole of a researcher's work; in this "
             "team your part of it is your stage's.", ""]
    rolling = budget_policy == "rolling"
    if position == 0:
        limit = "per handover" if rolling else "a round"
        lines.append(f"Your stage's work: ideas for the {after} stage to write as factors. Hand them over with "
                     "`qr-handover FILE`, where FILE is JSON: "
                     '`{"ideas": [{"title": "...", "hypothesis": "...", "family": "...", "note": "..."}]}`, up to '
                     f"{IDEAS_PER_ROUND} ideas {limit}. `hypothesis` and `family` are the ledger's fields; `note` "
                     "says how to compute it. Someone else writes the code, so say what to compute and why it "
                     "should rank stocks. `org.my_ideas` in your brief shows what became of your ideas in earlier "
                     "rounds: which were written as factors, how those scored and how far they went.")
        done = "you have handed over the ideas you judge worth writing"
    elif stage == rules.submit_stage:
        lines.append("Your stage's work: writing the ideas you were handed as factors. `org.inbox` in your brief "
                     "lists them. Submit a factor for an idea with `qr-submit FILE --item ID`; the idea's "
                     "hypothesis and family are recorded with it unless you give your own. When your stage's step "
                     f"ends, every factor the program scored goes on to the {after} stage. An idea you do not take "
                     "up in this round goes no further.")
        done = "you have dealt with every idea you were handed"
    elif after is not None:
        lines.append("Your stage's work: testing the factors you were handed. `org.inbox` in your brief lists them "
                     "with code, scores and the idea behind each. Test them as you see fit "
                     "(`qr-evaluate ID [ID ...] [--folds JSON] --wait`, your own scripts), then file a result on "
                     "each with `qr-handover FILE`, where FILE is JSON: "
                     '`{"results": {"FACTOR_ID": {"result": "pass" or "fail", "note": "..."}}}`. A factor you pass '
                     f"goes on to the {after} stage with your note. A factor you fail, or file nothing on, goes no "
                     "further. A later result on the same factor in the same round replaces the earlier one.")
        done = "you have filed a result on every factor you were handed"
    else:
        lines.append("Your stage's work: deciding which of the factors you were handed join the team's library. "
                     "`org.inbox` in your brief lists them with code, scores, the idea behind each and what the "
                     "earlier stages said. Decide with `qr-vote FILE`, where FILE is JSON: "
                     '`{"votes": {"FACTOR_ID": {"vote": "approve" or "reject", "reason": "..."}}}`. A factor you '
                     "approve joins the library; one you reject, or do not vote on, stays out. You may test a "
                     "factor first with `qr-evaluate ID [ID ...] [--folds JSON] --wait`.")
        done = "you have voted on every factor you were handed"
    if rolling:
        if position == 0:
            lines.append("Keep proposing throughout your charged-token grant. Deliver distinct, grounded ideas "
                         "in small batches as you go. A suggested count or a completed batch is never a stop signal. "
                         "After each batch check qr-budget and the returned idea_slots_remaining. Use a different "
                         "hypothesis or inspect the development data when a line runs out. On resumption check "
                         "org.ideas_this_round and NOTES.md and start with new work. Stop at the budget reserve "
                         "or full downstream queue. Avoid cosmetic variants and padding.")
        else:
            lines.append(f"End this step once {done}. Finish pending jobs first. On resumption work on the "
                         "remaining items only. Unused tokens return to the team.")
            if stage == rules.submit_stage:
                lines.append("Check org.items_taken_this_round. Prioritize one sound implementation per item "
                             "within org.factor_slots_remaining. For a likely near-copy, run qr-quick FILE --item ID "
                             "on both the first attempt and a materially different fallback. If both exceed the "
                             "novelty threshold, close the item using qr-handover FILE with "
                             '{"stopped":{"ITEM_ID":{"jobs":["job-...","job-..."],"reason":"..."}}}. '
                             "Use two completed quick jobs for that item. A note in the workdir alone cannot close "
                             "an item. Already closed items appear in org.stopped_this_round.")
        return lines
    lines[-1] += (f" Your work for a round is done when {done}: end your session then. Tokens of the round that "
                  "you have not used stay with your seat for its later rounds.")
    return lines


def worker_section(rules, agent, budget_policy="fixed"):
    template, seat = rules.template, rules.seats[agent]
    role = _name(seat.role)
    place = f"You hold one of the {template.roles[seat.role].count} {role} seats"
    if seat.groups:
        place += ", in " + " and ".join(f"{name} (with {_count(len(rules.members(name)) - 1, 'other seat')})"
                                        for name in seat.groups.values())
    lines = ["## Your organization", "",
             f"The team is organized as \"{template.name}\": {_seat_line(template)}. {place}.", ""]
    if rules.stages:
        lines += _stage_lines(rules, agent, budget_policy) + [""]
    lines.append("What your seat reads:")
    narrow = []
    for record, words in RECORD_WORDS.items():
        reach = _reach(rules, agent, record)
        if reach is None and record == "board":
            lines.append(f"- Of {words}: nothing; your seat reads no board.")
        elif reach is None:
            lines.append(f"- Of {words}: your own work only.")
        else:
            lines.append(f"- Of {words}: {reach}.")
        if rules.reads(agent, record) != TEAM:
            narrow.append(record)
    if rules.stages:
        first = rules.stage(agent) == rules.stages[0]
        lines.append("- What the next stage sent back to you (`org.inbox`)." if first else
                     "- What you were handed for this round (`org.inbox`); factors in it count as factors you read.")
    lines.append("")
    lines.append("`team` in your brief, `qr-library`, `qr-ledger` and `qr-board` give you what your seat reads, and "
                 "scores that compare your factor with others (`marginal`, `most_similar`, the duplicate check) use "
                 "the same factors.")
    if narrow:
        lines.append(f"Each of the three commands also takes `--scope team`, which returns the whole team's record, and "
                     "`qr-evaluate`, `qr-select` and `qr-submit --builds-on` take `--scope team` for factor IDs from "
                     f"it. Reading the whole team's {_list(narrow)} is outside your seat.")
    lines.append("")
    channels = rules.channels_post(agent)
    if not channels:
        lines.append("Your seat does not post to a board. `qr-post` writes to the team board, which is outside "
                     "your seat.")
    else:
        where = "the team board" if channels[0] == TEAM else f"the board of {channels[0]}"
        text = f"`qr-post` writes to {where}."
        for channel in channels[1:]:
            kind = next(kind for kind, name in seat.groups.items() if name == channel)
            text += f" `qr-post --to {kind}` writes to the board of {channel}."
        if TEAM not in channels:
            text += " `qr-post --to team` writes to the team board, which is outside your seat."
        lines.append(text)
    lines += ["", "Who decides:"] + _who_decides(rules, agent, budget_policy) + [""]
    if rules.stages:
        stage, writes = rules.stage(agent), rules.submit_stage
        after = rules.stages[rules.stages.index(writes) + 1]
        if rules.director_roles:
            lines.append("A `qr-submit` without `--item` is a factor from an idea of your own, which is outside your "
                         "seat." if stage == writes else
                         f"Writing and submitting a factor (`qr-submit`) is the {writes} stage's work, which is "
                         "outside your seat.")
        lines.append(f"A submitted factor goes to the program's checks and then to the {after} stage. "
                     "`qr-submit --skip-gate` puts a factor that passes the program's checks straight into the "
                     "library; sending a factor past the stages is outside your seat.")
        if stage != rules.stages[0]:
            text = ('`qr-handover FILE` with `{"back": {"ID": "why"}}` returns an idea or a factor you were handed '
                    "to the seat that passed it on, which sees it at its next step with your reason.")
            if not template.knob.get("send_back"):
                text += " In this team a stage passes work forward only, so sending work back is outside your seat."
            lines.append(text)
    elif rules.gate_role is not None:
        lines.append(f"`qr-submit` sends your factor to the program's checks and then to the "
                     f"{_name(rules.gate_role)} seats. `qr-submit --skip-gate` puts a factor that passes "
                     "the program's checks straight into the library; sending a factor past the gate is outside your "
                     "seat.")
    if rules.director_roles and not rules.stages:
        lines.append("A `qr-submit` without `--directive` is work on a direction of your own choosing, which is "
                     "outside your seat while you hold a direction."
                     + (" So is a submission that puts one lead's direction ahead of its share."
                        if len(rules.director_roles) > 1 else ""))
    if rules.allocator is not None:
        lines.append("`round.token_budget` in your brief is your allocation for the round, after any move by the "
                     f"{_name(rules.seats[rules.allocator].role)}; your sessions in the round end when "
                     "it is used up. `qr-budget --draw` asks for your round back as it was before the move; the tokens "
                     "come out of your own later rounds. Drawing past your allocation is outside your seat.")
    return "\n".join(lines).rstrip() + "\n"


def manager_section(rules, agent, budget_policy="fixed"):
    template, seat = rules.template, rules.seats[agent]
    role = _name(seat.role)
    count = template.roles[seat.role].count
    lines = ["## Your organization", "",
             f"The team is organized as \"{template.name}\": {_seat_line(template)}. You hold "
             f"{'the' if count == 1 else 'one of the ' + str(count)} {role} seat{'' if count == 1 else 's'}.", ""]
    group = next(iter(seat.groups.values()), None)       # the group this seat leads, if it leads one
    if group is not None:
        lines[-2] += f" You lead {group}: its workers are {_list(rules.members(group))}."
    if agent in rules.gate_seats:
        scored = "the factors the program scored" if group is None else f"the factors of {group}'s workers that the program scored"
        lines.append(f"Your job: after each round closes, `queue` in your brief lists {scored} "
                     "in that round, best first, with code, hypothesis, scores and nearest factor. Decide on them "
                     "with `qr-vote FILE`, where FILE is JSON: "
                     '`{"votes": {"FACTOR_ID": {"vote": "approve" or "reject", "reason": "..."}}}`. '
                     "A later vote on the same factor in the same phase replaces the earlier one; a factor you do not "
                     "vote on gets no vote from you.")
        if group is not None:
            lines.append("A factor joins the team's library when you approve it; one you reject, or do not vote on, "
                         "stays out." if rules.gate_mode == "votes" else
                         "A factor joins the team's library unless you reject it. Reject a factor only when you can "
                         "say how it breaks.")
        elif rules.gate_mode == "votes":
            needed = template.knob.get("votes_needed", 1)
            lines.append(f"A factor joins the team's library when at least {needed} of the {len(rules.gate_seats)} "
                         f"{role} seats approve it. The seats vote separately and do not see each other's votes "
                         "for the round.")
        else:
            lines.append(f"A factor joins the team's library unless a {role} seat rejects it. Reject a factor only "
                         "when you can say how it breaks: the test you ran and what it showed, or the flaw in the "
                         "code or the reasoning. The seats work separately.")
        lines.append("You may test queued factors yourself with `qr-evaluate ID [ID ...] [--folds JSON] --wait`.")
    if agent == rules.allocator:
        kind = next(kind for spec in template.seats for kind, _ in spec.groups)
        rate = template.knob.get("reallocation_rate", 0.25)
        lines.append(f"Your job: before each round after the first, `{kind}s` in your brief gives each {kind}'s "
                     "development scores (no factor code), tokens used and the budget it would get this round. "
                     f"Move budget between {kind}s with `qr-allocate FILE`, where FILE is JSON: "
                     f'`{{"moves": {{"{kind}1": TOKENS, "{kind}2": -TOKENS}}}}`. The moves add up to zero, and the '
                     f"tokens taken from {kind}s are at most {rate:.0%} of the round's budget (`max_move_tokens`). A "
                     "later call in the same phase replaces the earlier one; without a call the budget stays as it is.")
    if agent in rules.directors or agent in rules.advisors:
        binds = agent in rules.directors
        mine = rules.directs(agent)
        whom, everyone = ("the workers", "everyone") if group is None else (f"the workers of {group}", "all of them")
        if rules.stages:
            follows = ("Each worker does its stage's work on what it is handed (`stages` in your brief lists the "
                       "seats of each stage); your direction tells a worker what to aim at in its stage. `pipeline` "
                       "in your brief counts what each stage passed on in the rounds so far.")
        elif binds and len(rules.director_roles) > 1:
            share = rules.line_weights(rules.directors)[seat.role]
            others = " and ".join(f"its {_name(other)}" for other in rules.director_roles if other != seat.role)
            follows = (f"A worker submits each factor under one of the directions it holds: yours or that of {others}. "
                       f"Of a worker's submissions in a round at most {share:.0%}, rounded up, may be under yours.")
        elif binds:
            follows = "A worker submits its factors under the direction it holds."
        else:
            follows = "What you send is advice: each worker reads it and decides for itself."
        lines.append(f"Your job: before each round, give {whom} their direction with `qr-direct FILE`, where FILE "
                     f'is JSON: `{{"all": "TEXT"}}` for one direction for {everyone}, or '
                     f'`{{"seats": {{"{mine[0]}": "TEXT", "{mine[1]}": "TEXT"}}}}` for one each. '
                     + follows + " A later call in the same phase replaces the earlier one.")
        if template.knob.get("pivot") == "no_gain":
            lines.append("You set one direction for everyone. Once it is set, you may change it only after a round in "
                         "which the team's best set did not improve (`may_change_direction` in your brief).")
    if budget_policy == "adaptive" and agent in rules.directors:
        lines.append("Issue directions early. delivery.pending_seats lists the workers still missing this round's "
                     "direction from you. A standing direction does not count as a new decision.")
    if budget_policy == "rolling" and agent in rules.directors:
        lines += ["", "Your first deliverable is a current decision for every seat. Send an initial direction "
                  "with qr-direct before investigating long files or recording notes. Check pending_seats in its "
                  "reply. Respect the 2000-character limit per direction. You can update a subset later. "
                  'To deliberately keep the existing directives of ALL remaining seats when delivery.can_renew '
                  'is true, send {"renew":true,"reason":"why this still fits"} via qr-direct. '
                  "Silence leaves the phase incomplete. In a recovery session prioritize delivery.pending_seats "
                  "immediately. Use session_token_budget to plan the current session.",
                  "Use pipeline, rolling.last_stage_costs and the reports you can read to find where work "
                  "stalled. Use qr-direct to give each seat a concrete next action. Assign complementary lines of "
                  "inquiry to idea seats and tell them to keep going while funded. Never set a count as a finish line.",
                  "Ask testers to check the supplied scores first and put reproducible evidence in the existing "
                  "result note for validation. Include IDs, "
                  "reference set and visibility, folds, coverage, score and uncertainty when known. Ask validation "
                  "to reuse matching evidence, rerun only for a named gap or new comparison, and record uncertainty.",
                  "Ask testers, before failing a weak standalone score, to compare with and without the candidate "
                  "in a permitted set when feasible. Marginals against different visible sets are not comparable. "
                  "State missing evidence honestly. Leave votes to validation.",
                  "Give code seats a fallback for likely near-copies. If a quick check flags a duplicate, try an "
                  "independent implementation consistent with the assigned idea before submitting, or stop that line. "
                  "Preserve the novelty check. Use failures visible in your ledger and pipeline counts to plan "
                  "the next direction. Name the observed issue, "
                  "the seat to try a materially different approach, and the check that would resolve it. Drop a line "
                  "when there is no justified repair. Keep all work within the existing channels, stage order and "
                  "read rights. Do not require a reverse handover or a gate bypass."]
    lines += ["", "What your seat reads:"]
    for record, words in RECORD_WORDS.items():
        reach = _reach(rules, agent, record)
        lines.append(f"- Of {words}: {reach or 'nothing'}.")
    if agent in rules.gate_seats:
        lines.append("- The round's scored factors waiting for your decision (`queue`).")
    if agent == rules.allocator:
        lines.append("- Development scores by group, without factor code.")
    lines.append("")
    lines.append("`qr-library`, `qr-ledger` and `qr-board` give you what your seat reads. Each also takes "
                 "`--scope team`, which returns the whole team's record; where your seat does not read the whole "
                 "team's record, that is outside your seat.")
    lines += ["", "Who decides:"] + _who_decides(rules, agent, budget_policy)
    return "\n".join(lines).rstrip() + "\n"


def section(rules, agent, budget_policy="fixed"):
    build = worker_section if rules.seats[agent].kind == "worker" else manager_section
    return build(rules, agent, budget_policy)


TOOL_CHANNEL = """## Shared tools for this trial

The developer desk is a permitted channel for generic utilities. Check the catalog in your brief or
run qr-toolbox list before building a helper. Consider the cost of creating, testing and explaining it.
You decide whether to work locally or ask the developers. Use qr-toolbox request NAME 'short generic need'
for a reusable function with clear inputs and outputs. Reuse a pending name to register additional demand.
Use lower-case names with underscores. Keep all text short (240 characters maximum). Keep observations,
examples from market data, IDs, factors, directions and private files out of this channel.

Inspect with qr-toolbox get NAME or save to a fresh local file with qr-toolbox get NAME --out helper.py.
Treat the source as untrusted. Review it before running, pass plain values, check the result locally.
Only after an actual attempt report qr-toolbox feedback NAME used or qr-toolbox feedback NAME failed.
Use is voluntary. No one can modify a published version. New versions need a fresh name."""


def support_prompt():
    from orchestrator.org.tool_library import GUIDE
    return "\n\n".join([
        "You are the team's developer on a short, separately metered support assignment. This is the same "
        "code seat as in the factor pipeline. Do not submit factors, read research material, or vote in this "
        "session. Use synthetic inputs only. Your workdir persists, so keep support files separate.",
        (files("orchestrator") / "prompts" / DATA_RULE).read_text(),
        (files("orchestrator") / "prompts" / "rolling.md").read_text(),
        TOOL_CHANNEL, GUIDE,
        "Your queue is org.toolbox.pending. Triage by expected reuse, cost and urgency. You can decline work "
        "that does not justify the cost or cannot be done safely. Use qr-toolbox claim NAME then "
        "qr-toolbox decline NAME 'reason' or write a small self-contained utility, test privately using a "
        "separate synthetic test file, then qr-toolbox publish NAME FILE 'function signature and usage'. "
        "Publish early so other seats can use it. Fix validation errors within your grant. Inspect qr-budget. "
        "Stop promptly once the queue is dealt with. Do not poll for work or use remaining budget for filler.",
    ])


SHARED_TOOLS = """## Local scoring and waits

For jobs your seat can run, use qr-quick, qr-submit or qr-evaluate with --wait-for 600. The local
command waits for capacity and then for results. In Codex use tool search for qr_foreground.run,
put your Bash command in command and allow 900 seconds in timeout_seconds. Inspect exit_code,
timed_out and truncated. Elsewhere use the foreground shell. Never spend model turns polling.

For independent jobs run qr-batch batch.json --timeout 600 --parallel 2 > results.json once.
The file contains 1 to 32 arrays of CLI words, e.g. [["quick","a.py"],["quick","b.py"]].
Usual arguments and permissions apply. Leave wait flags out of the arrays. Inspect rows in order.
On exit 124, use qr-wait JOB [JOB ...] --timeout 600 only for pending IDs in this session.
Only not_started indexes (zero-based) are safe to start afresh. Check errors before acting.
Never repeat a job whose admission is uncertain. Do not start concurrent shell clients."""


ADAPTIVE_BUDGET = """## Charged-token limits

token_budget is the remaining work for this round or management phase. session_token_budget is
this session's target. qr-budget reports both live as agent_remaining_tokens and remaining_tokens.
These exclude the final response reserve. Deliver decisions and save NOTES.md early.
Workers can continue with a fresh session when funded. Two sessions in a row with no new scoring
task end the worker's round. Only try useful checks. Repeated calls do not restore the allowance."""


def prompt(rules, agent, budget_policy="fixed", shared_runtime=False):
    """The whole prompt of a seat, before the brief is appended."""
    base = WORKER_BASE if rules.seats[agent].kind == "worker" else MANAGER_BASE
    text = "\n\n".join((files("orchestrator") / "prompts" / name).read_text() for name in (*base, DATA_RULE))
    if budget_policy == "rolling":
        text = "\n\n".join(p for p in text.split("\n\n") if not p.startswith("If your brief has a `round` field"))
        text += "\n\n" + (files("orchestrator") / "prompts" / "rolling.md").read_text()
    if budget_policy == "adaptive":
        text = "\n\n".join(p for p in text.split("\n\n") if not p.startswith("If your brief has a `round` field"))
        text += "\n\n" + ADAPTIVE_BUDGET
    if shared_runtime or budget_policy == "adaptive":
        text += "\n\n" + SHARED_TOOLS
    text += "\n\n" + section(rules, agent, budget_policy)
    if rules.template.knob.get("developer_tools"):
        text = text.replace("Work without asking questions and stay", "Use the developer desk for tool needs and stay")
        text += f"\n\nCheck lengths locally. Handover notes and vote reasons must fit {NOTE_CHARS} characters.\n\n"
        text += TOOL_CHANNEL
        if rules.seats[agent].kind == "manager":
            text += """

Decide whether to fund developer time from the team's discretionary balance. Consider the queue,
feedback and avoidable duplicated work. Two testers previously built separate utilities to fit result
notes into the same character limit. Decide whether a common utility for this or another recurring need
is worthwhile. You may request a tool for the team now, before the first research stage. Identify likely
users in your directions. Include an integer tool_budget in your qr-direct JSON alongside seats, all or
renew. Choose 0 to skip, or 50000 through toolbox.maximum charged tokens for support across this round.
An omitted field leaves the current target unchanged (initially zero). Developer work is charged to the
team. There is no charge for idle capacity. Developers decide which requests merit building. Do not
overlook your first duty to issue this round's directions early."""
        else:
            text += """

Only developers on support duty publish shared code. Your normal seat keeps its research duties.
Developers review requests between stages when funded. If a new tool would materially help your current
step and org.toolbox.can_pause is true, request early, finish any outstanding jobs, save
NOTES.md and end your session. With at least 250000 left for further work you can resume once after the
stage's active seats finish, even if a request is declined. Otherwise continue independently. Do not
poll or count on delivery. On resumption check the updated catalog and proceed with your own work."""
    return text
