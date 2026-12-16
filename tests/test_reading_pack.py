"""Reading pack v2 is built from v1 by fixed edits: the notes lose our data mapping, the README
loses our gaps section, and the manifest records both packs' digests."""
import json

import pytest

from analysis import reading_pack_v2 as rp
from orchestrator import token_sweep as ts

NOTE = """# A paper

- **Authors:** A, B

## Mechanism
Flows at the close.

## Reported finding
Losers rebound.

## How it maps to this task's data
Use the return to 15:00.

## Relevance to the 15:00-to-close cross-section
high
"""


def pack(root):
    (root / "notes").mkdir(parents=True)
    (root / "papers").mkdir()
    (root / "notes" / "01-a.md").write_text(NOTE)
    (root / "README.md").write_text("\n".join([
        "# Reading list for the research lead", "", "Papers.", rp.OLD_LINE, rp.OLD_CITE, "",
        "## flows", "- `notes/01-a.md`", "", rp.GAPS, "- our idea", "", "## Full texts",
        "Seven papers have their full text in `papers/` (working papers).", ""]))
    (root / "manifest.json").write_text(json.dumps({"cutoff": "2026-07-31", "papers": [], "files": [{"path": "x"}]}))
    return root


def test_the_pack_is_rebuilt_by_fixed_edits(tmp_path):
    source = pack(tmp_path / "qr-reading")
    result = rp.build(source, tmp_path / "qr-reading-v2")
    out = tmp_path / "qr-reading-v2"
    note = (out / "notes" / "01-a.md").read_text()
    assert "How it maps" not in note and "Use the return" not in note
    assert "## Reported finding\nLosers rebound." in note and "## Relevance" in note
    readme = (out / "README.md").read_text()
    assert rp.GAPS not in readme and "our idea" not in readme and "## Full texts" in readme
    assert readme.startswith("# Reading list\n") and rp.NEW_LINE in readme and rp.NEW_CITE in readme
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["version"] == 2 and manifest["derived_from"]["reading_sha256"] == ts.reading_sha256(source)
    assert result["reading_sha256"] == ts.reading_sha256(out) != result["v1_reading_sha256"]
    assert {entry["path"] for entry in manifest["files"]} == {"README.md", "notes/01-a.md"}
    with pytest.raises(ValueError, match="exists"):
        rp.build(source, out)
