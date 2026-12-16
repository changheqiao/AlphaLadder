"""The trial ledger (L3 and above): every submission, accepted or refused, recorded by the harness.

Agents do not write it and cannot leave anything out. Each record holds the submitter's stated
hypothesis and family, the harness's scores, and a verdict computed by fixed rules, so a failed
idea is on record whether or not anyone chooses to report it. Like the library, the ledger follows
the snapshot rule: records of a round become visible when the round closes, and authors appear
only as "you" or "teammate".
"""
from qrbase.runner import FactorError

# Factor families an agent must tag a submission with (a fixed list, so counts have a fixed size).
FAMILIES = ("momentum", "reversal", "volume_liquidity", "volatility", "gap_overnight", "time_of_day",
            "sector_relative", "size_value", "other")
HYPOTHESIS_CHARS = 500
# Novelty gate: a submission whose values correlate above this with any factor in the round-open
# library or the baseline is refused before scoring (QuantaAlpha's pool-admission threshold).
GATE_CORR = 0.7
# Verdict: supported when it adds to the team's best set with t >= SUPPORT_MARGINAL_T, or, before
# the team has a best set, when its single-factor CV has t >= SUPPORT_SINGLE_T. Otherwise failed.
SUPPORT_MARGINAL_T, SUPPORT_SINGLE_T = 1.0, 2.0
DIGEST_FAILED, DIGEST_SUPPORTED, LEDGER_CAP = 10, 5, 40
VERDICTS = ("supported", "failed")
NEAR_COPY_PREFIX = "Refused by the novelty gate"


class NearCopy(FactorError):
    """A submission refused by the novelty gate; it counts as a try and is recorded as failed."""


def constants():
    return {"families": list(FAMILIES), "hypothesis_chars": HYPOTHESIS_CHARS, "gate_corr": GATE_CORR,
            "support_marginal_t": SUPPORT_MARGINAL_T, "support_single_t": SUPPORT_SINGLE_T,
            "digest_failed": DIGEST_FAILED, "digest_supported": DIGEST_SUPPORTED, "ledger_cap": LEDGER_CAP}


def check_fields(data):
    """The ledger fields a submission must carry; returns (hypothesis, family)."""
    hypothesis, family = data.get("hypothesis"), data.get("family")
    if not isinstance(hypothesis, str) or not 0 < len(hypothesis.strip()) <= HYPOTHESIS_CHARS:
        raise ValueError(f"This design records every submission: give --hypothesis (up to {HYPOTHESIS_CHARS} "
                         "characters, what you expect and why)")
    if family not in FAMILIES:
        raise ValueError(f"Give --family, one of {', '.join(FAMILIES)}")
    return hypothesis.strip(), family


def verdict(score):
    """Fixed rule on the harness's scores, never the agent's opinion."""
    if score is None:
        return "failed"
    marginal = score.get("marginal") or {}
    if "marginal_bps" in marginal:
        t = marginal.get("t")
        return "supported" if t is not None and t >= SUPPORT_MARGINAL_T else "failed"
    se = score.get("se_bps")
    t = score["pnl_bps"] / se if se else None
    return "supported" if t is not None and t >= SUPPORT_SINGLE_T else "failed"


def record(info, score=None, error=None):
    """One ledger record for a closed submission. `score` for an accepted one, `error` otherwise."""
    entry = {"id": info["id"], "round": info["round"], "agent": info["agent"], "name": info["name"],
             "family": info.get("family"), "hypothesis": info.get("hypothesis"),
             "builds_on": info.get("builds_on", [])}
    if info.get("card") is not None:
        entry["card"] = info["card"]
    if info.get("test") is not None:
        entry["test"] = info["test"]
    if error is not None:
        text = str(error)
        entry.update(status="refused_near_copy" if text.startswith(NEAR_COPY_PREFIX) else "refused",
                     reason=text[:300], verdict="failed")
        return entry
    marginal = score.get("marginal") or {}
    entry.update(status="accepted", verdict=verdict(score),
                 **{key: score.get(key) for key in ("pnl_bps", "se_bps", "ic", "max_abs_corr_seen")},
                 marginal_bps=marginal.get("marginal_bps"), marginal_se_bps=marginal.get("marginal_se_bps"))
    similar = score.get("most_similar") or []
    if similar:
        entry["nearest"] = {key: similar[0][key] for key in ("name", "kind", "corr")}
    return entry



def public(entry, viewer):
    """A record as an agent sees it: the author only as "you" or "teammate"."""
    shown = {key: value for key, value in entry.items() if key != "agent"}
    shown["by"] = "you" if entry["agent"] == viewer else "teammate"
    return shown


def digest(records, viewer):
    """Fixed-size summary for the brief: counts by family and verdict, the newest failures and
    the newest supported ideas. Its size does not depend on team size."""
    counts = {family: {verdict_name: 0 for verdict_name in VERDICTS} for family in FAMILIES}
    for entry in records:
        counts[entry["family"] if entry["family"] in counts else "other"][entry["verdict"]] += 1
    newest = sorted(records, key=lambda entry: (-entry["round"], entry["id"], entry["agent"]))

    def short(entry):
        shown = public(entry, viewer)
        shown["hypothesis"] = (shown.get("hypothesis") or "")[:200]
        return shown
    return {"counts": counts,
            "recent_failed": [short(e) for e in newest if e["verdict"] == "failed"][:DIGEST_FAILED],
            "recent_supported": [short(e) for e in newest if e["verdict"] == "supported"][:DIGEST_SUPPORTED],
            "records": len(records)}


def query(records, viewer, *, family=None, verdict_name=None, text=None, card=None, top=None):
    """qr-ledger: filter the snapshot's records, newest first, capped at LEDGER_CAP."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"--family must be one of {', '.join(FAMILIES)}")
    if verdict_name is not None and verdict_name not in VERDICTS:
        raise ValueError(f"--verdict must be one of {', '.join(VERDICTS)}")
    if top is not None and (type(top) is not int or top < 1):
        raise ValueError("--top must be a positive integer")
    needle = text.lower() if isinstance(text, str) and text.strip() else None
    found = [entry for entry in records
             if (family is None or entry["family"] == family)
             and (verdict_name is None or entry["verdict"] == verdict_name)
             and (card is None or entry.get("card") == card)
             and (needle is None or needle in f"{entry['name']} {entry.get('hypothesis') or ''}".lower())]
    found.sort(key=lambda entry: (-entry["round"], entry["id"], entry["agent"]))
    return [public(entry, viewer) for entry in found[:min(top or LEDGER_CAP, LEDGER_CAP)]]
