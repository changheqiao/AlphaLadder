"""Static, seat-private evidence of reuse. Never import or run the observed files.

An edge is a distinct (importing file, local module) pair. A copy is a distinct
(path, function AST) pair, including nested helpers. An equal AST need not have
the same behavior (e.g. different closures). Source text and fingerprints stay
inside the scanner. Counts have no execution or token-saving interpretation.
"""
import ast
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import stat
import warnings


MAX_FILE_BYTES = 128 * 1024
MAX_BYTES = 2 * 1024 * 1024
MAX_FILES = 256
MAX_ENTRIES = 4096
MAX_DEPTH = 6
_SAFE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,79}")
_IGNORE = {"__pycache__", "baseline_factors", "reading", "example_factor.py"}
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_KINDS = {
    "residual": {"resid", "residual", "residualize", "residualise"},
    "rank": {"rank", "rk", "rank_pct", "rankdata"},
    "weighted_mean": {"weighted_mean", "weighted_avg", "wavg", "wmean"},
    "rolling": {"roll", "rolling", "rolling_mean", "trailing_mean"},
}


@dataclass
class History:
    """Use one per seat for cumulative session snapshots. Omit for live use."""
    imports: set = field(default_factory=set)
    definitions: dict = field(default_factory=lambda: defaultdict(set))
    files: set = field(default_factory=set)


def _kind(name):
    return next((k for k, names in _KINDS.items() if name.lower().strip("_") in names), "other")


def _sources(work, report):
    """Bound discovery as well as parsing. Never follow entries in a mutable tree."""
    entries = files = size = 0

    def visit(directory, prefix, depth):
        nonlocal entries, files, size
        with os.scandir(directory) as it:
            names = []
            for entry in it:
                entries += 1
                if entries > MAX_ENTRIES:
                    report["truncated"] = True
                    return
                if entry.name not in _IGNORE and not entry.name.startswith("."):
                    names.append(entry.name)
        for name in sorted(names):
            if entries > MAX_ENTRIES or files >= MAX_FILES or size >= MAX_BYTES:
                report["truncated"] = True
                return
            path = prefix + name
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if not _SAFE.fullmatch(name) or stat.S_ISLNK(info.st_mode):
                    report["skipped"] += 1
                elif stat.S_ISDIR(info.st_mode):
                    if depth >= MAX_DEPTH:
                        report["truncated"] = True
                        continue
                    child = os.open(name, _DIRECTORY, dir_fd=directory)
                    try:
                        yield from visit(child, path + "/", depth + 1)
                    finally:
                        os.close(child)
                elif name.endswith(".py") and stat.S_ISREG(info.st_mode):
                    files += 1
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                    with os.fdopen(fd, "rb") as stream:
                        info = os.fstat(fd)
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or info.st_size > MAX_FILE_BYTES):
                            report["skipped"] += 1
                            continue
                        if info.st_size > MAX_BYTES - size:
                            report["truncated"] = True
                            continue
                        raw = stream.read(info.st_size)
                        size += len(raw)
                    yield path, raw
            except OSError:
                report["skipped"] += 1

    try:
        root = os.open(work, _DIRECTORY)
        try:
            yield from visit(root, "", 0)
        finally:
            os.close(root)
    except OSError:
        report["truncated"] = True


def _targets(path, node):
    """Candidate local import paths, including sibling scripts and package imports."""
    directory = path.split("/")[:-1]
    # Bound expansion of "from <long prefix> import <many aliases>".
    if len(node.names) > 512 or (isinstance(node, ast.ImportFrom) and len(node.module or "") > 560):
        raise ValueError("Oversized import")
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif node.level:
        if node.level > len(directory):
            return
        base = directory[:len(directory) + 1 - node.level]
        if node.module:
            base += node.module.split(".")
        yield "/".join(base)
        for alias in node.names:
            yield "/".join([*base, alias.name])
        return
    else:
        names = [node.module, *(node.module + "." + a.name for a in node.names)]
    for name in names:
        target = name.replace(".", "/")
        yield target
        if directory:
            yield "/".join([*directory, target])


def _parse(path, raw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(raw.decode("utf-8"))
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    # Submittable factors must be standalone. Their embedded helpers may be
    # mechanically bundled or received copies, not private research rewrites.
    factor = any(isinstance(n, functions) and n.name == "factor" for n in tree.body)
    lines = [0, *(m.end() for m in re.finditer(rb"\r\n?|\n", raw))]
    imports, helpers = set(), {}
    helper_bytes = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(_targets(path, node))
            if len(imports) > 1024:
                raise ValueError("Too many imports")
        elif not factor and isinstance(node, functions) and _SAFE.fullmatch(node.name):
            start = lines[node.lineno - 1] + node.col_offset
            end = lines[node.end_lineno - 1] + node.end_col_offset
            helper_bytes += end - start
            if helper_bytes > 4 * len(raw):
                raise ValueError("Excessive nested function size")
            key = node.name, hashlib.sha256(ast.dump(node).encode()).digest()
            helpers.setdefault(key, (start, end, len(raw[start:end].decode())))
    return factor, imports, helpers


def scan_work(work: Path, *, seen: History | None = None) -> dict:
    """Summarize current work, or just newly observed edges/copies given history."""
    history = seen if seen is not None else History()
    report = dict(files=0, new_paths=0, skipped=0, truncated=False, factor_files=0,
                  imports=[], duplicates=[], repeated_chars=0)
    candidates, definitions = {}, defaultdict(list)
    for path, raw in _sources(work, report):
        try:
            factor, imports, helpers = _parse(path, raw.removeprefix(b"\xef\xbb\xbf"))
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            report["skipped"] += 1
            continue
        report["files"] += 1
        report["factor_files"] += int(factor)
        report["new_paths"] += int(path not in history.files)
        history.files.add(path)
        candidates[path] = imports
        for key, span in helpers.items():
            if path not in history.definitions[key]:
                definitions[key].append((path, span))

    edges = defaultdict(set)
    for source, names in candidates.items():
        for name in names:
            for module in (name + ".py", name + "/__init__.py"):
                edge = source, module
                if module in candidates and module != source and edge not in history.imports:
                    history.imports.add(edge)
                    edges[module].add(source)
    for target, paths in edges.items():
        name = target[:-3].removesuffix("/__init__").replace("/", ".")
        report["imports"].append(dict(module=name, path=target, count=len(paths), examples=sorted(paths)[:2]))
    report["imports"].sort(key=lambda x: (-x["count"], x["path"]))

    spans = defaultdict(list)
    for key, occurrences in definitions.items():
        name = key[0]
        prior = history.definitions[key]
        copies = occurrences if prior else occurrences[1:]
        prior.update(p for p, _ in occurrences)
        if copies:
            report["duplicates"].append(dict(
                name=name, kind=_kind(name), count=len(prior), new_copies=len(copies),
                repeated_chars=sum(span[2] for _, span in copies), examples=sorted(prior)[:2]))
            for path, span in copies:
                spans[path].append(span)
    report["duplicates"].sort(key=lambda x: (-x["repeated_chars"], x["name"]))
    # Each group measures its own body. The total counts a nested span only once.
    for ranges in spans.values():
        end = 0
        for start, stop, length in sorted(ranges):
            if start >= end:
                report["repeated_chars"] += length
                end = stop
    return report


def private_hint(summary: dict) -> str:
    """For this seat only. Do not send identifiers or paths to other seats."""
    parts = []
    repeated = {}
    for group in summary["duplicates"][:2]:
        repeated.setdefault(group["name"], group["count"])
    if repeated:
        names = ", ".join(f"`{name}` ({count} files)" for name, count in repeated.items())
        parts.append(f"Repeated helper definitions include {names}. Consider extracting a private module.")
        kinds = {_kind(name) for name in repeated} - {"other"}
        if kinds:
            options = ", ".join("trailing_mean" if k == "rolling" else k for k in sorted(kinds))
            parts.append(f"Possible name matches in research_runtime.stats include {options}.")
    modules = summary["imports"][:2]
    if modules:
        paths = [m["path"] for m in modules]
        names = ", ".join(f"`{path}`" if len(path) <= 96 else f"`...{path[-93:]}`" for path in paths)
        parts.append(f"Consider reusing local modules {names}.")
    if not parts:
        return ""
    parts.append("Check dependencies, side effects and equivalent outputs first. Keep submitted factors standalone.")
    return " ".join(parts)
