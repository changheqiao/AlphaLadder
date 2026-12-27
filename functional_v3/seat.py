"""Use shared foreground diagnostics without asking proposers to write new helpers."""
from pathlib import Path
import sys


def route_hint(text):
    return text.replace("Consider extracting a private module.",
                        "Reuse a checked helper or request a generic one from developer support.")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from orchestrator import foreground
    from research_runtime import seat
    from research_runtime.private_reuse import private_hint

    seat.private_hint = lambda summary: route_hint(private_hint(summary))
    foreground.run = seat.enhanced(foreground.run)
    foreground.main()
