"""Read bounded JSON and Python-style lists without evaluating expressions."""

import ast
import json
import re

_LITERAL = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|\b(?:None|True|False)\b""")
_MAX_DEPTH = 64


def _too_deep(value: str) -> bool:
    if value.count("[") + value.count("{") <= _MAX_DEPTH:
        return False
    chars = iter(value)
    depth = 0
    for char in chars:
        if char in "'\"":
            for inner in chars:
                if inner == "\\":
                    next(chars, None)
                elif inner == char:
                    break
        elif char in "[{":
            depth += 1
            if depth > _MAX_DEPTH:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _json_literal(match: re.Match[str]) -> str:
    # Only a quoted string, None, True or False reaches the Python parser.
    return json.dumps(ast.literal_eval(match.group()))


def decode(value: str | None) -> object:
    """Keep unrecognized or oversized text intact."""
    if value is None or len(value) > 1_048_576 or _too_deep(value):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        if len(value) <= 16_384 and value.startswith("[") and value.endswith("]"):
            try:
                converted = _LITERAL.sub(_json_literal, value)
                return json.loads(re.sub(r",\s*\]$", "]", converted))
            except (SyntaxError, ValueError, RecursionError):
                pass
        return value


def structured(value: str) -> str | None:
    if value.startswith(("{", "[")):
        obj = decode(value)
        if isinstance(obj, dict):
            return "json"
        if isinstance(obj, list):
            return "list"
    return None
