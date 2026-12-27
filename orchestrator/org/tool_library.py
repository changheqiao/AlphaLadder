"""Per-trial, broker-owned catalog. Artifacts are text, never imported by the broker.

The Python subset is a publication filter, not an interpreter or sandbox. A user
must fetch explicitly, review the code and run it inside their normal seat sandbox.
"""
import ast
from copy import deepcopy
from hashlib import sha256
import math
import re
from threading import RLock

from orchestrator.tools import TOOL_SOURCE_BYTES


MAX_TICKETS = 24
TEXT_LIMIT = 240
GUIDE = """Use the catalog only for generic helpers. Never include research results, factor code,
IDs, secrets, files or data. Names use lower-case letters, digits and underscores, start with
a letter and have at most 40 characters. Short plain text up to 240 characters. Reuse the
existing name for the same need. A developer claims an open request before publishing or
declining it. Describe the callable and arguments in the usage text. Published names are
immutable. Inspect fetched source before use and pass only plain JSON values. Report used
or failed after actually trying it.

Publish only Python functions up to 16 KiB. Use plain def, no module statements, imports,
decorators, annotations, I/O, environment, reflection, factor definitions or external names.
Use literal defaults, for loops, comprehensions, slices, f-strings, pure built-ins like len,
range, round, zip, sorted, sum and basic list, dict or string methods. Keep all file reads,
command execution and experiment-specific decisions in your own private caller."""

_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
_PRIVATE = re.compile(
    r"(?i)(?:\b[0-9a-f]{8,}\b|\bi\d+-r\d+-\d+\b|\bjob-\d+\b|\b\d{4}-\d\d-\d\d\b|"
    r"\bQR_(?:TOKEN|DEV_STORE|BROKER_URL)\b|://|(?:/Users|/Volumes|/private|/tmp|/etc)/|"
    r"\b(?:sk-|bearer\s+)\S{8,}|\b(?:api[_-]?key|password|authorization)\b)"
)
_BUILTINS = set("""abs all any bool dict enumerate float int isinstance len list max min range
                   reversed round set sorted str sum tuple zip ValueError""".split())
_METHODS = set("""append extend add get items keys values setdefault copy count index
                 split rsplit splitlines strip rstrip lstrip join lower upper replace
                 startswith endswith isdigit isalpha""".split())
_NODES = (
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.Expr, ast.If, ast.IfExp, ast.For, ast.Break, ast.Continue, ast.Raise, ast.Assert,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Slice, ast.Subscript, ast.Name, ast.Load, ast.Store,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.Call, ast.keyword, ast.Attribute, ast.Constant, ast.JoinedStr, ast.FormattedValue,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.UnaryOp,
    ast.Not, ast.UAdd, ast.USub, ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.Eq,
    ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)


def _validate_source(source):
    if not isinstance(source, str) or len(source.encode()) > TOOL_SOURCE_BYTES:
        raise ValueError("Tool source must be Python text of at most 16 KiB")
    if (_PRIVATE.search(source) or re.search(r"coding[:=]", "\n".join(source.splitlines()[:2]))
            or any(not c.isprintable() and c not in "\r\n\t" for c in source)):
        raise ValueError("Publish generic source without private identifiers, paths or encoding directives")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid tool syntax") from exc
    if not tree.body or any(not isinstance(node, ast.FunctionDef) for node in tree.body):
        raise ValueError("Provide only top-level def statements")
    functions = {fn.name for fn in tree.body}
    if len(functions) != len(tree.body) or functions & (_BUILTINS | {"factor"}):
        raise ValueError("Use unique helper names, not factor or built-in names")
    for fn in tree.body:
        defaults = fn.args.defaults + [d for d in fn.args.kw_defaults if d is not None]
        if (fn.name.startswith("__") or fn.decorator_list or fn.returns or getattr(fn, "type_params", ())
                or any(not isinstance(d, ast.Constant) for d in defaults)):
            raise ValueError("Use plain functions with literal defaults, no decorators or annotations")
        nodes = list(ast.walk(fn))
        local = {n.arg for n in nodes if isinstance(n, ast.arg)}
        local.update(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        if local & (_BUILTINS | functions):
            raise ValueError("Do not shadow functions or built-ins")
        callable_names = _BUILTINS | functions
        known = local | callable_names
        methods = {n.func for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for n in nodes:
            if not isinstance(n, _NODES) or (isinstance(n, ast.FunctionDef) and n is not fn):
                raise ValueError(f"Unsupported tool syntax: {type(n).__name__}")
            if isinstance(n, ast.arg) and n.annotation:
                raise ValueError("Omit annotations")
            if isinstance(n, ast.Name) and (n.id.startswith("__") or n.id not in known):
                raise ValueError(f"Unsupported external name: {n.id}")
            if isinstance(n, ast.Attribute) and (n not in methods or n.attr not in _METHODS):
                raise ValueError(f"Unsupported tool attribute: {n.attr}")
            if isinstance(n, ast.Call) and n.func not in methods:
                if not isinstance(n.func, ast.Name) or n.func.id not in callable_names:
                    raise ValueError("Call only supported built-ins, helpers or JSON value methods")
            if isinstance(n, ast.Constant):
                if isinstance(n.value, str) and (len(n.value) > TEXT_LIMIT or _PRIVATE.search(n.value)):
                    raise ValueError("Keep literals short and generic")
                if (isinstance(n.value, (bytes, complex)) or n.value is Ellipsis
                        or isinstance(n.value, float) and not math.isfinite(n.value)):
                    raise ValueError("Use only plain JSON literals")
    # ast.parse alone accepts duplicate argument names and break outside a loop.
    # Compile the checked tree for syntax only. Never load or call a helper here.
    try:
        compile(tree, "<shared tool>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid tool syntax") from exc


def _text(value):
    if (not isinstance(value, str) or not value.strip() or len(value) > TEXT_LIMIT
            or not value.isprintable() or _PRIVATE.search(value)
            or re.search(r"[`{};]|\b(?:import|exec|eval|def|class|open|__import__)(?:\s|\()|\$\(", value)):
        raise ValueError("Provide short generic plain text, 1 to 240 characters, with no code or identifiers")
    return value.strip()


class ToolLibrary:
    """One request per slug, one owner at a time and one immutable publication."""

    def __init__(self):
        self._tickets = {}
        self._tools = {}
        self._lock = RLock()

    def brief(self, agent):
        with self._lock:
            pending = [t for t in self._tickets.values() if t["status"] == "pending"]
            declined = [dict(name=t["name"], text=t["decision"], author=t["author"])
                        for t in self._tickets.values() if t["status"] == "declined"]
            tools = [dict(name=t["name"], author=t["author"], text=t["text"], version=t["version"],
                          sha256=t["sha256"], fetched_by_you=agent in t["fetches"],
                          users=list(t["feedback"].values()).count("used"),
                          failures=list(t["feedback"].values()).count("failed"))
                     for t in self._tools.values()]
            return dict(pending=deepcopy(pending), tools=tools, declined=declined)

    def export(self):
        with self._lock:
            return deepcopy(dict(tickets=self._tickets, tools=self._tools))

    def release(self, agent):
        with self._lock:
            released = []
            for t in self._tickets.values():
                if t["claimed_by"] == agent:
                    t.update(claimed_by=None, claim_round=None)
                    released.append(t["name"])
            return sorted(released)

    def call(self, agent, role, round_number, data):
        if not isinstance(data, dict) or not isinstance(data.get("op"), str):
            raise ValueError("Expected a toolbox operation")
        op = data["op"]
        if op == "list" and set(data) == {"op"}:
            return self.brief(agent)
        if op not in {"request", "claim", "get", "publish", "decline", "feedback"}:
            raise ValueError("Unknown toolbox operation or unexpected fields")
        if op in {"claim", "publish", "decline"} and role != "code":
            raise ValueError("Only code seats can claim, publish or decline a request")
        name = data.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name) or _PRIVATE.search(name):
            raise ValueError("Expected a generic name matching [a-z][a-z0-9_]{0,39}")
        keys = {"op", "name"}
        if op in {"request", "publish", "decline", "feedback"}:
            keys.add("text")
        if op == "publish":
            keys.add("source")
        if set(data) != keys:
            raise ValueError(f"Expected fields: {', '.join(sorted(keys))}")
        text = _text(data["text"]) if "text" in keys else None
        with self._lock:
            if op == "request":
                if name not in self._tickets:
                    if len(self._tickets) >= MAX_TICKETS:
                        raise ValueError("Trial tool request limit reached")
                    self._tickets[name] = dict(name=name, text=text, round=round_number, requesters=[],
                                               claimed_by=None, claim_round=None, status="pending")
                ticket = self._tickets[name]
                if agent not in ticket["requesters"]:
                    ticket["requesters"].append(agent)
                return deepcopy(ticket)
            if op in {"get", "feedback"}:
                if name not in self._tools:
                    raise ValueError("Tool has not been published")
                tool = self._tools[name]
                receipt = {k: tool[k] for k in ("name", "author", "version", "sha256")}
                if op == "get":
                    tool["fetches"][agent] = tool["fetches"].get(agent, 0) + 1
                    return dict(receipt, source=tool["source"], text=tool["text"])
                if agent not in tool["fetches"] or text not in {"used", "failed"}:
                    raise ValueError("Fetch the tool first, then report used or failed")
                tool["feedback"][agent] = text
                return dict(receipt, feedback=text)
            ticket = self._tickets.get(name)
            if not ticket or ticket["status"] != "pending":
                raise ValueError("Expected a pending request")
            if op == "claim":
                if ticket["claimed_by"] not in (None, agent) and ticket["claim_round"] >= round_number:
                    raise ValueError("Request already claimed by another developer")
                ticket.update(claimed_by=agent, claim_round=round_number)
                return deepcopy(ticket)
            if ticket["claimed_by"] != agent or ticket["claim_round"] != round_number:
                raise ValueError("Claim this request first")
            decision = dict(name=name, author=agent, round=round_number, text=text)
            if op == "publish":
                source = data["source"]
                _validate_source(source)
                decision.update(version=1, sha256=sha256(source.encode()).hexdigest())
                self._tools[name] = dict(decision, source=source, fetches={}, feedback={})
            status = "published" if op == "publish" else "declined"
            ticket.update(status=status, decision=text, author=agent, decision_round=round_number,
                          claimed_by=None, claim_round=None)
            return dict(decision, status=status)
