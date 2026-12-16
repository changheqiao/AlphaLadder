"""Build reading pack v2 from pack v1.

- Full texts as plain text: every `papers/*.pdf` is converted with `pdftotext -layout` to
  `papers/*.txt`, so a lead can read it with ordinary shell tools. The PDFs stay beside them. A
  scanned PDF without a text layer gets no `.txt` (no OCR); the manifest and README name it.
- Notes without our data mapping: the section "How it maps to this task's data" is removed from
  every note, so the lead maps a paper to the data itself.
- README without our "Gaps in the literature found" section, and with the notes described as they
  now are.
- A new manifest: every file with its SHA-256, the pack's `reading_sha256` (the same digest the
  launcher records in the design constants) and the v1 pack's.

    python -m analysis.reading_pack_v2 --source <data>/qr-reading --output <data>/qr-reading-v2

The pack itself stays outside the repository. The output folder must not exist.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

MAPPING = "## How it maps to this task's data"
GAPS = "## Gaps in the literature found"
OLD_LINE = ("Each note gives the mechanism, the reported finding, how it maps to the data you have (minute and "
            "daily prices and volume, sector, shares outstanding) and its relevance.")
NEW_LINE = ("Each note gives the mechanism, the reported finding and its relevance. The notes do not say how a "
            "paper maps to the data you have (minute and daily prices and volume, sector, shares outstanding): "
            "that is the reader's work.")
OLD_CITE = "Cite a note as a card's `source` by its path, for example `reading/notes/01-end-of-day-reversal.md`."
NEW_CITE = ("Cite the file you draw on as a card's `source` by its path, for example "
            "`reading/notes/01-end-of-day-reversal.md` or `reading/papers/02-heston-korajczyk-sadka-arxiv1005.3535v1.txt`.")


def pack_sha256(directory):
    """Same digest as orchestrator.token_sweep.reading_sha256: relative path and content of every file."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(directory)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def drop_section(text, heading):
    """Remove one level-2 section (its heading up to the next level-2 heading or the end)."""
    if text.count(heading) != 1:
        raise ValueError(f"Expected one {heading!r} section")
    start = text.index(heading)
    following = re.search(r"^## ", text[start + len(heading):], flags=re.M)
    end = start + len(heading) + following.start() if following else len(text)
    return text[:start].rstrip("\n") + "\n\n" + text[end:].lstrip("\n") if following else text[:start].rstrip("\n") + "\n"


def build(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError(f"{output} exists; the pack is built into a new folder")
    if shutil.which("pdftotext") is None:
        raise ValueError("pdftotext (poppler) is needed to extract the full texts")
    shutil.copytree(source, output)
    for note in sorted((output / "notes").glob("*.md")):
        text = note.read_text()
        if MAPPING in text:
            note.write_text(drop_section(text, MAPPING))
    readme = output / "README.md"
    text = drop_section(readme.read_text(), GAPS)
    # The same pack serves the L5 v2 lead and the reading control's researchers: no role in the title.
    for old, new in ((OLD_LINE, NEW_LINE), (OLD_CITE, NEW_CITE),
                     ("# Reading list for the research lead", "# Reading list")):
        if text.count(old) != 1:
            raise ValueError(f"README line not found: {old[:40]}")
        text = text.replace(old, new)
    scanned = []
    for pdf in sorted((output / "papers").glob("*.pdf")):
        txt = pdf.with_suffix(".txt")
        subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(txt)], check=True)
        if len(txt.read_text(errors="replace").split()) < 200:
            txt.unlink()                     # a scan without a text layer: PDF only
            scanned.append(pdf.name)
    texts = len(list((output / "papers").glob("*.txt")))
    text = text.replace("Seven papers have their full text in `papers/`",
                        f"Seven papers have their full text in `papers/` as PDF, and {texts} of them also as plain "
                        "text (`.txt`, read these)")
    if scanned:
        text = text.rstrip("\n") + "\n" + "".join(
            f"- `papers/{name}` is a scan without a text layer: PDF only.\n" for name in scanned)
    readme.write_text(text)
    v1 = json.loads((source / "manifest.json").read_text())
    (output / "manifest.json").unlink()
    files = [{"path": str(path.relative_to(output)), "bytes": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
             for path in sorted(p for p in output.rglob("*") if p.is_file())]
    manifest = {"version": 2, "cutoff": v1["cutoff"], "papers": v1["papers"],
                "derived_from": {"reading_sha256": pack_sha256(source), "files": len(v1["files"])},
                "scanned_without_text": scanned,
                "changes": ["papers/*.txt extracted with pdftotext -layout", f"notes: {MAPPING!r} removed",
                            f"README: {GAPS!r} removed; note and citation lines updated"],
                "files": files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {"output": str(output), "files": len(files) + 1, "reading_sha256": pack_sha256(output),
            "v1_reading_sha256": manifest["derived_from"]["reading_sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="reading-pack-v2")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output), indent=1))


if __name__ == "__main__":
    main()
