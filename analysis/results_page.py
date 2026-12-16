"""A static results page built only from sealed scorer outputs."""
import argparse
from html import escape
import json
from pathlib import Path

from analysis.figure import figure
from analysis.trial_stats import analyze
from qrbase.artifacts import atomic_bytes, write_json


def table(columns, rows):
    head = "".join(f"<th>{escape(title)}</th>" for title in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def number(value, precision=2):
    return "—" if value is None else f"{value:.{precision}f}"


def render(result, output, noise=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stats = analyze(result["runs"])
    figure(result, output / "results.png", noise)
    write_json(output / "comparisons.json", stats)
    runs = []
    factors = []
    audits = []
    for name, run in sorted(result["runs"].items()):
        score = run["score"]
        runs.append((name, run["structure"], run["matched_n"] or run["n"], run["seed"],
                     number(run["spent_usd"], 4), number(run["cv"]["pnl_bps"]), number(score["pnl_bps"]),
                     number(score["sharpe"]), number(run["pool_score"]["pnl_bps"]),
                     number(score["ci"]["low"]) + " to " + number(score["ci"]["high"])))
        for key in run["accepted"]:
            factor = result["factors"][key]
            factors.append((name, run["factors"][key]["name"], key[:12], number(factor["ic"], 3),
                            number(factor["pnl_bps"]), number(score["model_gain"].get(key), 3)))
        audits.append((name, run["evaluate_calls"], run["submissions"], run["distinct_factors"],
                       run["lead_tokens"], f"{run['lead_reads']}/{len(run['accepted'])}",
                       run["scratch_analyses"], run["audit_flags"]))
    contrasts = [(name, number(metrics["mean"]), number(metrics["low"]), number(metrics["high"]),
                  number(metrics["p_value"], 3)) for name, metrics in stats["paired"].items()]
    label = "Scoring rehearsal" if result["rehearsal"] else "Agent scaling experiment"
    template = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{label}</title>
<style>
body {{ margin: 3rem auto; max-width: 76rem; padding: 0 1rem; font: 15px system-ui; color: #252936 }}
img {{ width: 100%; height: auto }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem }}
th, td {{ padding: .55rem; border-bottom: 1px solid #dce3ea; text-align: left }}
th {{ background: #edf2f6 }}
code {{ overflow-wrap: anywhere }}
</style>
<h1>{label}</h1>
<img src="results.png" alt="Four panels showing PnL, search volume and the adjustment">
<h2>Trials</h2>{table(["Trial", "Structure", "N", "Seed", "USD", "CV bps", "Sealed bps", "Sharpe",
"Pool bps", "95% CI"], runs)}
<h2>Paired daily differences</h2>{table(["Comparison", "Mean bps", "95% low", "95% high", "p"], contrasts)}
<h2>Submitted factors</h2>{table(["Trial", "Factor", "Code", "IC", "PnL bps", "Model gain share"], factors)}
<h2>Execution audit</h2>{table(["Trial", "Evaluate", "Submissions", "Distinct", "Lead tokens",
"Factors read", "Scratch analyses", "Transcript flags"], audits)}
<p>Manifest SHA-256 <code>{escape(result["manifest_sha256"])}</code></p></html>
"""
    atomic_bytes(output / "index.html", template.encode())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-report")
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise", type=Path)
    args = parser.parse_args(argv)
    noise = json.loads(args.noise.read_text()) if args.noise else None
    render(json.loads(args.scores.read_text()), args.output, noise)


if __name__ == "__main__":
    main()
