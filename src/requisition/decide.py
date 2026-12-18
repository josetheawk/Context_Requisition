"""The three side calls that decide a merge, and the code checks on their answers.

1. Decide and merge: is the new message a refinement of the last request? If so, write both as one request.
2. Blind list: from the user's original words, list what the result must still do, each with an exact quote.
3. Cover: is each of those requirements in the merged request, and where (exact words)?

The model decides what words mean. Code checks only what it can check exactly: that each quote is really in the
message it names, and that each `where` is really in the merged request. A miss gets one retry; a second miss, an
unsure verdict, an unreadable reply or a failed call all mean KEEP. A wrong KEEP costs a few tokens; a wrong merge
loses what the user asked for, so every doubt falls on the side of KEEP."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .backends.base import Backend
from .checks import plain

KEEP = "keep"
MERGE = "merge"

SIDE_OPTIONS = {"temperature": 0, "max_tokens": 1536}   # same answer each time; a merged request is short

DECIDE = ("(Do not answer this as a chat message. Do the task and reply in JSON.)\n"
          "My new message:\n<<<\n{new}\n>>>\n"
          "Does the new message change or add to what my last request asked you to make or explain, "
          "or does it ask for something else?\n"
          "\"refine\": it corrects, narrows, extends or restyles the same thing, "
          "and one new answer should take the place of your last answer.\n"
          "\"new\": it asks for a different thing, "
          "or your last answer must stay as it is for me to use or compare. If unsure, \"new\".\n"
          "If \"refine\", write \"request\": my last request and the new message as ONE request, "
          "in my voice, as if I had asked it this way from the start.\n"
          "- Keep every requirement the new message does not change. Where it changes one, keep only the new form.\n"
          "- A complaint about your last answer becomes a requirement of the result "
          "(\"too slow\" becomes \"must run fast\").\n"
          "- Do not mention an earlier answer or that anything changed.\n"
          "- Copy names, numbers and code exactly.")
FORCED = "\nIt is \"refine\" (I decided): write \"request\"."
RETRY = "Your rewrite left out: {missed}. Do the task again and reply in JSON."
LIST = ("(Do not answer this as a chat message. Reply in JSON.)\n"
        "My messages about one thing, oldest first:\n{turns}\n"
        "List each separate thing they require of the result as it stands after the last message: "
        "what to make or explain, each topic, limit, style, size, format, and each fault that must not come back. "
        "Where a later message changes an earlier requirement, list only the later form. "
        "For each: \"need\" (short), \"from\" (message number), "
        "\"quote\" (the exact words that say it, copied letter for letter).")
COVER = ("(Reply in JSON.)\n"
         "A request:\n<<<\n{merged}\n>>>\n"
         "For each numbered requirement: would someone who reads only this request know to do it? "
         "\"covered\": true or false; \"where\": the exact words of the request that ask for it, or \"\".\n"
         "{needs}\n"
         "\"extra\": words of the request that no requirement asks for.")

_S = {"type": "string"}
DECIDE_SHAPE = {"type": "object", "required": ["last_asked_for", "new_message_asks", "verdict", "request"],
                "properties": {"last_asked_for": _S, "new_message_asks": _S,
                               "verdict": {"type": "string", "enum": ["refine", "new"]}, "request": _S}}
LIST_SHAPE = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["need", "from", "quote"],
    "properties": {"need": _S, "from": {"type": "integer"}, "quote": _S}}}}}
COVER_SHAPE = {"type": "object", "required": ["checks", "extra"], "properties": {
    "checks": {"type": "array", "items": {"type": "object", "required": ["n", "covered", "where"],
                                          "properties": {"n": {"type": "integer"}, "covered": {"type": "boolean"},
                                                         "where": _S}}},
    "extra": {"type": "array", "items": _S}}}


@dataclass
class Decision:
    """What happened to the last pair, and the evidence. `extra` counts words in the merged request that no
    requirement asked for; it is recorded for testing, not used to reject."""
    action: str                                   # KEEP or MERGE
    why: str
    request: str = ""                             # the merged request, when merging
    items: list[dict] = field(default_factory=list)   # standing requirements, each with its quote
    missed: list[dict] = field(default_factory=list)  # requirements the merged request left out
    extra: int = 0
    tries: int = 0
    calls: list[dict] = field(default_factory=list)   # each side call's raw answer, for the log
    lost: list[dict] = field(default_factory=list)    # pieces the new answer dropped (set after the answer)


def decide(backend: Backend, base: list[dict], new: str, originals: list[str], send_as: str | None = None) -> Decision:
    """Decide whether `new` merges with the last pair.

    `base` is the chat's messages through the last pair, exactly as the answer call will send them, so every side
    call reuses the model's cached prefix. `originals` are the user's own words behind the last request, oldest
    first, never an earlier merge: checking against a merge would let losses add up over a chain. `send_as=MERGE`
    forces the verdict, but the request is still written and checked."""
    forced = send_as == MERGE
    turns = originals + [new]
    calls: list[dict] = []
    task = [{"role": "user", "content": DECIDE.format(new=new) + (FORCED if forced else "")}]
    got, text = _ask(backend, base, task, DECIDE_SHAPE, calls, "decide")
    request, why = _merged_request(got, forced)
    if not request:
        return Decision(KEEP, why, calls=calls)

    numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(turns, 1))
    list_task = [{"role": "user", "content": LIST.format(turns=numbered)}]
    listed, _ = _ask(backend, base, list_task, LIST_SHAPE, calls, "list")
    items = standing(listed, turns)
    if not items:
        return Decision(KEEP, "no requirement could be checked: the blind list quoted none of the user's words",
                        calls=calls)

    needs = "\n".join(f"{i}. {item['need']}" for i, item in enumerate(items, 1))
    for attempt in (1, 2):
        cover, _ = _ask(backend, base, [{"role": "user", "content": COVER.format(merged=request, needs=needs)}],
                        COVER_SHAPE, calls, "cover")
        missed = misses(cover, items, request)
        extra = len([x for x in ((cover or {}).get("extra") or []) if str(x).strip()])
        if not missed:
            return Decision(MERGE, "the merged request holds every standing requirement", request=request,
                            items=items, extra=extra, tries=attempt, calls=calls)
        if attempt == 2:
            break
        left_out = "; ".join(f"{m['need']} (\"{m['quote']}\")" for m in missed)
        retry = task + [{"role": "assistant", "content": text},
                        {"role": "user", "content": RETRY.format(missed=left_out)}]
        got, text = _ask(backend, base, retry, DECIDE_SHAPE, calls, "decide again")
        request, why = _merged_request(got, forced)
        if not request:
            return Decision(KEEP, "the second rewrite was not a merge: " + why, items=items, calls=calls)
    return Decision(KEEP, "the merged request left out a requirement twice: " + "; ".join(m["need"] for m in missed),
                    items=items, missed=missed, extra=extra, tries=2, calls=calls)


def standing(got: dict | None, turns: list[str]) -> list[dict]:
    """The blind list's items whose quote is really in the message they name. An item with an invented quote is
    dropped: the check must rest on the user's words, not on the model's memory of them."""
    items = (got or {}).get("items")
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        n, need, quote = item.get("from"), str(item.get("need") or "").strip(), str(item.get("quote") or "")
        if type(n) is int and 1 <= n <= len(turns) and need and quoted(quote, turns[n - 1]):
            out.append({"need": need, "from": n, "quote": quote.strip()})
    return out


def misses(got: dict | None, items: list[dict], merged: str) -> list[dict]:
    """The requirements the merged request does not hold. A requirement counts as held only when the cover call
    says so AND the words it points to are really in the merged request."""
    checks = {c.get("n"): c for c in ((got or {}).get("checks") or []) if isinstance(c, dict)}
    out = []
    for n, item in enumerate(items, 1):
        c = checks.get(n) or {}
        if not (c.get("covered") is True and quoted(str(c.get("where") or ""), merged)):
            out.append(item)
    return out


def quoted(quote: str, text: str) -> bool:
    """Are the quoted words really in the text? Letter for letter, except white space and the quote marks or end
    punctuation a model tends to add around a quote."""
    q = plain(quote).strip(" \"'“”‘’`").rstrip(".,;:")
    return bool(q) and q in plain(text)


def read_json(text: str) -> dict | None:
    try:
        got = json.loads(text)
    except ValueError:
        return None
    return got if isinstance(got, dict) else None


def _merged_request(got: dict | None, forced: bool) -> tuple[str, str]:
    """The merged request from a decide answer, or "" and why there is none."""
    if got is None:
        return "", "the model's verdict was not readable JSON"
    if not forced and got.get("verdict") != "refine":
        return "", ("the model said the message asks for something new" if got.get("verdict") == "new"
                    else "the model was unsure")
    request = str(got.get("request") or "").strip()
    return (request, "") if request else ("", "the model wrote no merged request")


def _ask(backend: Backend, base: list[dict], task: list[dict], shape: dict, calls: list[dict],
         name: str) -> tuple[dict | None, str]:
    """One side call: the chat through the last pair, then the task, with JSON forced. Returns the parsed object
    (None when unreadable) and the raw text. A failed call is logged and read as None: a side call must never
    break the chat, it only means KEEP."""
    try:
        reply = backend.chat(base + task, json_schema=shape, options=SIDE_OPTIONS)
    except Exception as e:  # noqa: BLE001  any failure here falls back to KEEP, by design
        calls.append({"call": name, "error": repr(e)})
        return None, ""
    calls.append({"call": name, "answer": reply.text, "finish": reply.finish})
    return read_json(reply.text), reply.text
