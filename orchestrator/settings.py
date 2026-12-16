"""Every run records its full settings, so each variation can be named, grouped and compared.

`settings_id` identifies one trial's settings exactly. `variation_id` leaves out the team size
and the seed, so all sizes and replicates of one variation share it. Each trial writes
`settings.json`; each experiment appends one row per trial to `registry.csv`.
"""
import csv
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path

PROTOCOL = "team-scaling-v3"


@dataclass(frozen=True)
class Settings:
    protocol: str
    model: str
    reasoning_effort: str
    transport: str
    budget_mode: str          # "tokens_per_agent" (same budget each) or "tokens_total_split" (total / N)
    budget_per_agent: int
    division: str             # see orchestrator/directions.py
    visibility: str           # "isolated": agents cannot see each other's work
    selection: str
    prompt_sha256: str        # researcher prompt template and TASK.md, as sent
    n: int
    seed: int
    budget_total_tokens: int = 0   # the team total under "tokens_total_split"
    # v3. Defaults reproduce v2.1 counting: every input token, cached or not, counts 1.
    cached_input_weight: float = 1.0
    session_token_cap: int = 0     # 0: a session may use all the agent's remaining tokens
    selection_pool_cap: int = 0    # team_union selection: most candidates entering the greedy step
    rounds: int = 1                # rounds of synchronized snapshots; each agent's budget split evenly
    design_constants: str = ""     # JSON of digest, board and similarity limits (token_sweep.design_constants)

    def as_dict(self):
        return asdict(self)

    @property
    def settings_id(self):
        return _digest(self.as_dict())

    @property
    def variation_id(self):
        skip = {"n", "seed"}
        if self.budget_mode == "tokens_total_split":
            skip.add("budget_per_agent")  # it is total / N, so it changes with N by design
        return _digest({k: v for k, v in self.as_dict().items() if k not in skip})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


REGISTRY_FIELDS = [
    "experiment", "trial", "variation_id", "settings_id",
    *[f.name for f in fields(Settings)],
    "status", "total_tokens", "charged_tokens", "dev_cv_pnl_bps", "dev_cv_se_bps", "baseline_cv_pnl_bps", "manifest_sha256",
    "infrastructure_id", "busy_refusals", "guard_kills", "pause_seconds",
]


def append_registry(path, experiment, trial, settings, **outcome):
    path = Path(path)
    new = not path.exists()
    row = {"experiment": experiment, "trial": trial, "variation_id": settings.variation_id,
           "settings_id": settings.settings_id, **settings.as_dict(), **outcome}
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REGISTRY_FIELDS, extrasaction="raise")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in REGISTRY_FIELDS})
