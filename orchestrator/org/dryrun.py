"""A dry run of one organization template: every seat is a script, the data is the built-in
fixture, and no model is called, so it costs no tokens. It shows a template running end to end
under a binding and prints what the rule checker finds.

    python -m orchestrator.org.dryrun pods hard
    python -m orchestrator.org.dryrun committee soft --probe --rounds 3 --out /tmp/committee-soft

With `--probe` every worker also tries, once a round, each action that is open to a seat of the
flat team (see `orchestrator/org/scripted.py`). The scores mean nothing: the factors are made up.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from orchestrator.adapter import FakeAdapter
from orchestrator.org import checker, template as templates
from orchestrator.org.rules import BINDINGS, Rules
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS


def resized(source, workers):
    """A template with `workers` worker seats in place of its own number, for dry runs and tests.
    Only for a template with one worker role, whose groups divide the new number and still have
    one lead each where seats lead groups. A team with stages runs at its own size."""
    template = templates.load(source)
    if workers == template.workers:
        return template
    data = template.as_dict()
    roles = [seat for seat in data["seats"] if seat["kind"] == "worker"]
    sizes = dict(roles[0]["groups"]) if len(roles) == 1 else {}
    if len(roles) != 1 or any(workers % size for size in sizes.values()) or any(
            seat["count"] != workers // sizes[seat["leads"]] for seat in data["seats"] if seat.get("leads")):
        raise ValueError(f"Template {template.name!r} cannot be resized to {workers} workers")
    roles[0]["count"] = data["workers"] = workers
    data["sha256"] = hashlib.sha256(json.dumps({**data, "sha256": None}, sort_keys=True).encode()).hexdigest()
    return templates.from_dict(data)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m orchestrator.org.dryrun", description=__doc__.split("\n\n")[0])
    parser.add_argument("template", help=f"One of {', '.join(templates.NAMES)}, or the path of a template file")
    parser.add_argument("binding", choices=BINDINGS)
    parser.add_argument("--probe", action="store_true", help="Workers also try every action outside their seats")
    parser.add_argument("--workers", type=int, help="Worker seats (default: the template's own, eight)")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--round-tokens", type=int, default=2_000_000, help="Tokens per worker and round")
    parser.add_argument("--seed", type=int, default=PROTOCOL_SEEDS[0])
    parser.add_argument("--out", type=Path, help="Directory for the run (default: a new temporary one)")
    args = parser.parse_args(argv)
    try:
        template = templates.load(args.template)
        template = resized(args.template, args.workers or template.workers)
        missing = Rules(template).unbuilt()
        if missing:
            raise ValueError(f"Template {template.name!r} cannot run yet. Not built: " + "; ".join(missing))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # Imported here so that a refused template costs nothing.
    from qrbase import pipeline
    from qrbase.cv import Evaluator
    from qrbase.fixture import create_fixture
    from qrbase.model import FixedModel

    out = args.out or Path(mkdtemp(prefix=f"org-dryrun-{template.name}-"))
    out.mkdir(parents=True, exist_ok=True)
    data = pipeline.load_data("dev", root=create_fixture(out / "fixture"), verify=True)
    engine = Evaluator(data, FixedModel(), out / "cache")
    scheduler = OrgScheduler(Trial(structure="token_team", n=template.workers, rounds=args.rounds, seed=args.seed),
                             engine, FakeAdapter(), out / "trial", token_budget=args.rounds * args.round_tokens,
                             template=template, binding=args.binding)
    scheduler.adapter = ScriptedOrg(args.probe)
    result = scheduler.run()
    report = checker.check(out / "trial")
    print(json.dumps({
        "template": template.name, "binding": args.binding, "seats": len(scheduler.rules.seats),
        "rounds": args.rounds, "team_token_budget": scheduler.team_tokens, "charged_tokens": result["charged_tokens"],
        "seat_budgets": scheduler.seat_budgets, "final_set_factors": len(result["final_set"]),
        "organization": result["collaboration"]["org"],
        "checker": {key: report[key] for key in ("actions", "outside", "rule_breaking_share", "carried_out",
                                                 "refused", "by_rule", "problems")},
        "run": str(out / "trial"),
    }, indent=2))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
