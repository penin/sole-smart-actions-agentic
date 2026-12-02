"""Provider-independent handling of what a model returns, before anything reaches the customer.

Some models (observed: Llama 4 Maverick via MIT Parley) sometimes write a tool call as TEXT, e.g.
``respond({"response_type": ...})``, instead of using native tool calling. This module:

* classifies each model output: native tool call / textual tool call / raw JSON / fenced JSON / plain text /
  malformed structured / empty;
* safely parses textual and JSON tool calls into ToolCall objects: ``json.loads`` and an AST walk that accepts only
  literal values (no ``eval``, nothing executed); only registered tool names are accepted;
* resolves a customer's contact choice deterministically from the pending candidates (no guessing);
* checks and cleans customer-facing text: no raw JSON, tool syntax, tool names or internal identifiers.

Recovered calls are still validated by the tool registry and the orchestrator's final-response checks exactly like
native ones: recovery never bypasses security or financial validation.
"""

from __future__ import annotations

import ast
import json
import re

from .providers.base import ToolCall

NATIVE, TEXTUAL, RAW_JSON, FENCED_JSON, PLAIN, MALFORMED, EMPTY = (
    "native_tool_call", "textual_tool_call", "raw_json", "fenced_json_tool_call", "plain_text",
    "malformed_structured", "empty")

FENCE = re.compile(r"^\s*```(?:json|python|tool_code|text)?\s*(.*?)\s*```\s*$", re.S | re.I)
SPECIAL = re.compile(r"<\|[a-z_]+\|>")                     # e.g. <|python_start|> ... <|python_end|>
CALL_START = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(", re.I)
ID_PATTERNS = {
    "contact_id": re.compile(r"\bCON-\d+\b"),
    "draft_id": re.compile(r"\bDRF-[A-Z0-9]+\b"),
    "bill_id": re.compile(r"\bBILL-[A-Z0-9-]+\b"),
    "customer_id": re.compile(r"\bCUST-\d+\b"),
    "conversation_id": re.compile(r"\bCONV-[a-f0-9]+\b"),
}
STRUCTURE_HINTS = re.compile(r'response_type|\{\s*"|\b[a-z_]+\(\s*\{|tool_calls?|"parameters"\s*:', re.I)


class NormalizationError(ValueError):
    pass


def _strip(text: str) -> tuple[str, bool]:
    t = SPECIAL.sub("", text or "").strip()
    m = FENCE.match(t)
    if m:
        return m.group(1).strip(), True
    return t, False


def _literal(node):
    """Value of a literal AST node; anything else (names, calls, attributes, operators) is rejected."""
    return ast.literal_eval(node)


def _parse_python_calls(text: str, allowed: set[str]) -> list[ToolCall]:
    """``name({...})``, ``name(key=value, ...)``, or a list of those; literals only."""
    try:
        tree = ast.parse(text.strip().rstrip(";"), mode="eval")
    except SyntaxError as exc:
        raise NormalizationError(f"not a parsable call: {exc.msg}") from None
    nodes = tree.body.elts if isinstance(tree.body, (ast.List, ast.Tuple)) else [tree.body]
    calls = []
    for n in nodes:
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
            raise NormalizationError("only plain function-call syntax can be recovered")
        name = n.func.id
        if any(k.arg is None for k in n.keywords) or any(isinstance(a, ast.Starred) for a in n.args):
            raise NormalizationError("argument unpacking is not allowed")
        if name not in allowed:
            raise NormalizationError(f"unknown tool '{name}'")
        try:
            if n.args and not n.keywords and len(n.args) == 1:
                args = _literal(n.args[0])
            elif not n.args:
                args = {k.arg: _literal(k.value) for k in n.keywords if k.arg}
            else:
                raise NormalizationError("mixed positional and keyword arguments")
        except (ValueError, SyntaxError, TypeError):
            raise NormalizationError("arguments must be literal values") from None
        if not isinstance(args, dict):
            raise NormalizationError("arguments must be an object")
        calls.append(ToolCall(id=f"recovered_{len(calls) + 1}", name=name, arguments=args))
    return calls


def _parse_json(text: str, allowed: set[str]) -> list[ToolCall]:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise NormalizationError(f"invalid JSON: {exc.msg}") from None
    items = value if isinstance(value, list) else [value]
    calls = []
    for v in items:
        if not isinstance(v, dict):
            raise NormalizationError("JSON must be an object")
        if "response_type" in v:                                      # a bare final response
            calls.append(ToolCall(f"recovered_{len(calls) + 1}", "respond", v))
            continue
        name = v.get("name") or (v.get("function") or {}).get("name")
        args = v.get("parameters", v.get("arguments", (v.get("function") or {}).get("arguments", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                raise NormalizationError("arguments are not valid JSON") from None
        if name not in allowed or not isinstance(args, dict):
            raise NormalizationError(f"unknown tool or bad arguments ({name!r})")
        calls.append(ToolCall(f"recovered_{len(calls) + 1}", name, args))
    return calls


def classify_and_normalize(text: str | None, allowed: set[str]) -> tuple[str, list[ToolCall], str | None]:
    """For a reply WITHOUT native tool calls: (format, recovered calls, error)."""
    if not text or not text.strip():
        return EMPTY, [], None
    body, fenced = _strip(text)
    if body.startswith("{") or body.startswith("["):
        try:
            calls = _parse_json(body, allowed)
            return (FENCED_JSON if fenced else RAW_JSON), calls, None
        except NormalizationError as exc:
            if body.startswith("["):                     # maybe a list of python-style calls
                try:
                    return TEXTUAL, _parse_python_calls(body, allowed), None
                except NormalizationError:
                    pass
            return MALFORMED, [], str(exc)
    m = CALL_START.search(body)
    if m and m.group(1) in allowed:
        # Accept only when the call is the whole reply (optionally preceded by short text such as "Sure:").
        candidate = body[m.start():]
        prefix = body[:m.start()].strip()
        try:
            calls = _parse_python_calls(candidate, allowed)
            if len(prefix) > 120:
                return MALFORMED, [], "tool call embedded in long text"
            return TEXTUAL, calls, None
        except NormalizationError as exc:
            return MALFORMED, [], str(exc)
    if re.fullmatch(r"[\w.]+\s*\(.*\)\s*;?", body, re.S):          # the whole reply is code-like call syntax
        return MALFORMED, [], "call syntax for an unknown function"
    if STRUCTURE_HINTS.search(body) or any(n in body for n in allowed if "_" in n):
        return MALFORMED, [], "looks like a structured response but could not be parsed"
    return PLAIN, [], None


def exposure_issues(text: str, tool_names: set[str]) -> list[str]:
    """Internal details that must never reach the customer."""
    issues = []
    t = text or ""
    if re.search(r'[{\[]\s*"', t) or "response_type" in t or "{" in t or "}" in t:
        issues.append("raw_json")
    if re.search(r"\b[a-z_]+\(\s*[{a-z_\"]", t) and any(f"{n}(" in t for n in tool_names):
        issues.append("tool_call_syntax")
    if any(n in t for n in tool_names if "_" in n):
        issues.append("tool_name")
    for name, pat in ID_PATTERNS.items():
        if pat.search(t):
            issues.append(name)
    if "Traceback (most recent call last)" in t:
        issues.append("stack_trace")
    return issues


def clean_customer_text(text: str, names_by_id: dict[str, str], tool_names: set[str]) -> tuple[str | None, list[str]]:
    """Replace known contact ids with names and drop draft/bill ids. Returns (clean text or None if it is still
    unsafe, issues found)."""
    issues = exposure_issues(text, tool_names)
    if not issues:
        return text, []
    out = ID_PATTERNS["contact_id"].sub(lambda m: names_by_id.get(m.group(0), "your contact"), text)
    out = ID_PATTERNS["draft_id"].sub("your transaction", out)
    out = ID_PATTERNS["bill_id"].sub("your bill", out)
    out = re.sub(r"\s*\((?:your contact|your transaction|your bill)\)", "", out)
    remaining = exposure_issues(out, tool_names)
    return (None if remaining else out), issues


# ------------------------------------------------------------------ deterministic contact selection
ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4,
            "5th": 4, "last": -1,
            # iTaukei ordinals ("na kena ikarua" = the second one; "otioti" = last). Pending fluent-speaker review.
            "imatai": 0, "ikadua": 0, "ikarua": 1, "ikatolu": 2, "ikava": 3, "ikalima": 4, "otioti": -1}
AMOUNT_LIKE = re.compile(r"\$|\bfjd\b|\bdollars?\b|\bdola\b|\bdoller\b|\d+\.\d")


def resolve_contact_choice(text: str, candidates: list[dict]) -> tuple[dict | None, str]:
    """Resolve a reply such as 'Jone Ratu', 'Ratu', 'the second one', '2' or 'I mean Jone Ratu' against the pending
    candidates (in the order they were shown). Returns (candidate or None, reason). Never guesses."""
    if len(candidates) == 1 and candidates[0].get("suggested"):
        # A single SUGGESTED contact ("Mary" -> Mere Tawake): needs an explicit yes, its name or "the first one".
        c = candidates[0]
        low = re.sub(r"[^\w\s']", " ", text.lower())
        if c["name"].lower() in low or set(c["name"].lower().split()) & set(low.split()):
            return c, "confirmed suggested contact by name"
        if re.match(r"^\s*(yes|yeah|yep|correct|that's (him|her|right)|that one|io|ia|the first( one)?|1)\b", low):
            return c, "confirmed suggested contact"
        return None, "suggestion not confirmed"
    if len(candidates) < 2:
        return None, "no pending choice"
    amount_like = bool(AMOUNT_LIKE.search(text.lower()))
    low = re.sub(r"[^\w\s']", " ", text.lower())
    words = low.split()
    if not words:
        return None, "empty reply"
    # 1. full name
    full = [c for c in candidates if c["name"].lower() in " ".join(words)]
    if len(full) == 1:
        return full[0], "full name"
    if len(full) > 1:
        same = {c["name"].lower() for c in full}
        if len(same) == 1:                          # identical names: need the secondary identifier
            digits = re.findall(r"\d{4}", text)
            hit = [c for c in full if c.get("mobile_last4") in digits]
            return (hit[0], "full name + mobile ending") if len(hit) == 1 else (None, "identical names: ask for mobile ending")
    # 2. position ("the second one", "number 2", "2")
    if not amount_like:
        pos = None
        for w in words:
            if w in ORDINALS:
                pos = ORDINALS[w]
                break
        if pos is None:
            m = re.fullmatch(r"\s*(?:(?:number|option|no)\s*)?(\d)\s*", low)
            pos = int(m.group(1)) - 1 if m else None
        if pos is not None and -1 <= pos < len(candidates):
            return candidates[pos], "position"
    # 3. a distinguishing name part (e.g. the surname): tokens not shared by every candidate
    shared = set.intersection(*[set(c["name"].lower().split()) for c in candidates])
    hits = [c for c in candidates if set(c["name"].lower().split()) - shared & set(words)]
    if len(hits) == 1:
        return hits[0], "distinguishing name"
    return None, "ambiguous or unrelated reply"


AMOUNT_IN_TEXT = re.compile(r"(?:\$|fjd\s*)(\d[\d,]*(?:\.\d{1,2})?)|(\d[\d,]*(?:\.\d{1,2})?)\s*(?:dollars?|fjd)\b|"
                            r"\b(?:send|transfer|give|pay)\s+(?:[a-z]+\s+)?\$?(\d[\d,]*(?:\.\d{1,2})?)\b", re.I)


def amount_from_customer_text(text: str) -> str | None:
    """A single explicit amount the customer typed (e.g. 'send 20 to Jone', '$20', '20 dollars'), else None."""
    found = [next(g for g in m.groups() if g) for m in AMOUNT_IN_TEXT.finditer(text or "")]
    found = list(dict.fromkeys(a.replace(",", "") for a in found))
    numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""))
    if len(found) != 1 or len({n.replace(",", "") for n in numbers}) > 1:     # none, or ambiguous ("20 or 30")
        return None
    return found[0]
