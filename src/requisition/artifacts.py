"""The artifacts arm: code lives in files, not in the chat.

A plain chat sends every old answer again on every call, so a file the model rewrote five times is in the context
five times. Here only what is sent changes, never the stored turns or the road:

- each `file:` block in a past answer is sent as a one-line stub that names the file and its size;
- the newest message (yours or the computer's) carries the current contents of the files the model wrote, once,
  under "Current files". That message is the tail, so the prefix the server has cached stays the same.

The current files get at most `cap_tokens`. Over that, the largest files are listed by name and size only."""
from __future__ import annotations

from typing import Callable

from .meter import PER_CHAR
from .road import Turn
from .sandbox import Rejected, Sandbox, parse, spans

STUB = '[wrote {path}, {size:,} bytes; its current version is under "Current files"]'
CUT = "[began {path}, but the answer was cut off there; it was not written]"
HEAD = ("Current files: the latest version of every file you wrote in this chat, read from the folder just now. "
        "Your earlier answers show a stub where each file was.")
SYSTEM = ('\n\nTo save room, your earlier answers are shown with a one-line stub in place of each file you wrote, and '
          'the newest message ends with the current version of those files under "Current files". To change a file, '
          'write it whole again in a file: block as usual.')


def stub(answer: str) -> str:
    """An answer with each `file:` block replaced by its stub. Other text and other blocks are left as they are."""
    lines = answer.splitlines(keepends=True)
    out, at = [], 0
    for info, body, closed, start, end in spans(answer):
        if info.startswith("file:"):
            path = info[len("file:"):].strip()
            line = STUB.format(path=path, size=len(body.encode())) if closed else CUT.format(path=path)
            out += lines[at:start] + [line + "\n"]
            at = end
    return "".join(out + lines[at:])


def fenced(name: str, text: str) -> str:
    """A file shown whole, in a fence longer than any run of backticks inside it."""
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{name} ({len(text.encode()):,} bytes):\n{fence}\n{text.rstrip()}\n{fence}\n"


class Artifacts:
    def __init__(self, sandbox: Sandbox, cap_tokens: int, per_char: Callable[[], float] = lambda: PER_CHAR):
        """`per_char` gives the tokens per character to turn the cap into characters (the meter's, once the server
        has given counts)."""
        self.sandbox = sandbox
        self.cap_tokens = cap_tokens
        self.per_char = per_char

    def stubbed(self, message: dict) -> dict:
        return {**message, "content": stub(message["content"])} if message["role"] == "assistant" else message

    def files(self, turns: list[Turn]) -> dict[str, str]:
        """Each file the answers in `turns` wrote that is still in the folder: its path there, and its text now."""
        found: dict[str, str] = {}
        for turn in turns:
            if turn.role != "assistant":
                continue
            for block in parse(turn.content):
                try:
                    real = self.sandbox.check(block.path)
                except Rejected:
                    continue
                if block.closed and real.is_file():
                    found[str(real.relative_to(self.sandbox.root))] = real.read_text(errors="replace")
        return found

    def current(self, turns: list[Turn]) -> str:
        """The "Current files" section, or "" when no file was written. Files are taken whole, smallest first,
        while they fit in the cap; the rest, the largest, are listed by name and size."""
        room = int(self.cap_tokens / self.per_char())
        shown, listed, used = {}, {}, 0
        for name, text in sorted(self.files(turns).items(), key=lambda item: len(item[1])):
            block = fenced(name, text)
            if used + len(block) <= room:
                shown[name], used = block, used + len(block)
            else:
                listed[name] = (f"{name} ({len(text.encode()):,} bytes): not shown; the files together are over "
                                f"the room they get here ({room:,} characters)\n")
        if not shown and not listed:
            return ""
        return "\n".join([HEAD] + [shown[n] for n in sorted(shown)] + [listed[n] for n in sorted(listed)])

    def unsent(self, turns: list[Turn]) -> int:
        """Characters the stubs keep out of one call: the file blocks in `turns` less their stubs."""
        return sum(len(t.content) - len(stub(t.content)) for t in turns if t.role == "assistant")
