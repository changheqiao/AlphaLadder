"""Keep pod metadata, reference sets and budget guidance within the existing rights."""
from analysis.pool_diagnostic import select_pool, team_pool
from orchestrator.org.rules import TEAM
from orchestrator.scheduler import CONTINUE_MIN_TOKENS
from research_runtime.host.progress import ResearchBroker


def _project(entry, authors):
    # Identical source has one score but may have different names, hypotheses,
    # prior work and submission rounds. Never copy the global first author's fields.
    local = [row for row in entry["submissions"] if row["agent"] in authors]
    return {**local[0], "submissions": local, "max_abs_corr": None,
            **{k: entry[k] for k in ("pnl_bps", "se_bps", "ic")}}


class PodBroker(ResearchBroker):
    def _scoped(self, library, agent, scope="template"):
        seen = super()._scoped(library, agent, scope)
        if self.rules.template.name != "pods" or scope == TEAM:
            # Explicit full-team calls are already refused by hard binding.
            return seen
        authors = self.rules.authors(agent, "library")
        return {key: _project(entry, authors) for key, entry in seen.items()}

    def own_accepted(self, agent):
        entries = super().own_accepted(agent)
        if self.rules.template.name != "pods":
            return entries
        # Continuation briefs are built from the agent's own earlier submissions.
        return [_project(entry, {agent}) for entry in entries]

    def scope_library(self, agent):
        if self.rules.template.name != "pods":
            return super().scope_library(agent)
        return self._scoped(self.library, agent)


def open_round(scheduler, broker, number):
    """Use the original pool and selection rules, with nominations local to each pod."""
    for pod in scheduler.rules.groups("pod"):
        members = scheduler.rules.members(pod)
        library = broker.scope_library(members[0])
        if not library:
            broker.set_scope_base(pod, [], None, number)
            continue
        nominated = {key for a in members for key in broker.nominations.get(a, ()) if key in library}
        sources = {key: broker.sources[key] for key in library}
        pool, _ = team_pool(scheduler.evaluator, library, sources, nominated, cap=scheduler.pool_cap)
        ids = select_pool(scheduler.evaluator, {key: sources[key] for key in pool},
                          evaluate_many=broker.compute.evaluate_many)
        score = scheduler.evaluator.evaluate([sources[key] for key in ids]) if ids else None
        broker.set_scope_base(pod, ids, score, number)


def _cut_limit(first, second, max_move):
    """Largest cut keeping both seats at or above the next-session minimum."""
    floor = CONTINUE_MIN_TOKENS
    if min(first, second) < floor:
        return None
    total = first + second
    # OrgBroker.seat_moves assigns the odd rounding token to the first seat.
    # For a cut c the charges are ceil(c * first / total), floor(c * second / total).
    return min(max_move, (first - floor) * total // first, ((second - floor + 1) * total - 1) // second)


def add_limits(brief, rules, base):
    """Add only pod-level hints to the CIO's copy. Leave actual transfer rights intact."""
    brief["minimum_session_tokens"] = CONTINUE_MIN_TOKENS
    for pod, row in brief["pods"].items():
        first, second = (base[agent] for agent in rules.members(pod))
        if first + second != row["round_budget"]:
            raise ValueError("CIO brief and planned pod budget disagree")
        row["max_cut_preserving_sessions"] = _cut_limit(first, second, brief["max_move_tokens"])


def guidance(rules, agent):
    if rules.template.name != "pods" or agent != rules.allocator:
        return ""
    return """

Record a decision with qr-allocate FILE even when keeping all budgets unchanged.
For no transfer use {"moves": {}}. An absent decision fails the post-run review.
Each pod's max_cut_preserving_sessions is advisory. A larger cut can put a worker
below minimum_session_tokens, skipping their next round. A null limit means a
seat already falls short. The overall max_move_tokens still applies to all cuts
combined. Weigh uncertainty and the cost of lost research capacity before moving funds."""
