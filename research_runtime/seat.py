"""Entry point inside the original foreground OS sandbox (-I -S -B)."""
from pathlib import Path
import sys

# Allow imports from the read-only checkout only, never from a seat's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator import foreground, local_broker
from research_runtime.private_reuse import private_hint, scan_work


def enhanced(run):
    enabled = None
    seen = set()

    def call(command, timeout, work, env, connected):
        nonlocal enabled

        def post(action):
            return local_broker.post(env["QR_BROKER_URL"], env["QR_TOKEN"], action, {})

        if enabled is None:
            # Also used by the isolation probe. Its only authorized read is budget.
            enabled = bool(post("budget").get("research_runtime"))
        result = run(command, timeout, work, {**env, "QR_REPORT_STATS": "1"} if enabled else env, connected)
        if not enabled or not connected():
            return result
        try:
            info = post("research_check")
            if info.get("reminder"):
                result["research_checkpoint"] = info["reminder"]
            if info.get("scan") and len(seen) < 2:
                summary = scan_work(work)
                fresh = [d for d in summary["duplicates"] if d["name"] not in seen]
                if fresh:
                    summary["duplicates"] = fresh
                    result["private_reuse"] = private_hint(summary)
                    seen.update(d["name"] for d in fresh[:2])
        except (OSError, ValueError, EOFError, RecursionError, OverflowError):
            # A lost hint is recoverable. Never lose a scoring job receipt or replay the command.
            result["research_notice_unavailable"] = True
        return result
    return call


if __name__ == "__main__":
    foreground.run = enhanced(foreground.run)
    foreground.main()
