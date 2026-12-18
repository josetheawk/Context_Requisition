"""Checks done by code alone: text compared as text, and what a new answer dropped from the old one.

Code never judges meaning here. It counts and compares; the model decides what words mean."""
from __future__ import annotations

import re

_BLOCK = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d{1,3}[.)])[ \t]+\S.*$", re.M)
_ROW = re.compile(r"^[ \t]*\|.*\|[ \t]*$", re.M)
_RULE = re.compile(r"^[\s|:\-]+$")


def plain(text: str) -> str:
    """Text as code compares it: every run of white space made one space, so a quote that wraps differently still
    matches."""
    return " ".join(str(text).split())


def pieces(text: str) -> dict[str, list[str]]:
    """An answer's code blocks (whole, fences included), list items and table rows (not the |---| rule line).

    These are the parts a rewrite drops without anyone noticing: a model asked to "make it shorter" can quietly lose
    a 40-line function."""
    blocks = [m.group(0) for m in _BLOCK.finditer(text)]
    prose = _BLOCK.sub("", text)
    return {
        "code": blocks,
        "list": [m.group(0).strip() for m in _ITEM.finditer(prose)],
        "table": [m.group(0).strip() for m in _ROW.finditer(prose) if not _RULE.match(m.group(0))],
    }


def lost(old: str, new: str) -> list[dict]:
    """Where the new answer has fewer code blocks, list items or table rows than the old one.

    For each such kind: the two counts, and the old pieces not found word for word in the new answer, so a person
    can be shown them and put them back. This is a warning, never a reject: the request may have asked for less."""
    was, now = pieces(old), pieces(new)
    here = plain(new)
    out = []
    for kind in ("code", "list", "table"):
        if len(now[kind]) >= len(was[kind]):
            continue
        missing = [p for p in was[kind] if plain(p) not in here]
        out.append({"kind": kind, "old": len(was[kind]), "new": len(now[kind]), "missing": missing})
    return out
