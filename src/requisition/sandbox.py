"""Let the model write files, but only inside one folder (the sandbox) and its subfolders.

There is no tool calling. The model writes a file by putting its whole content in a fenced block whose info string
is `file:` and a path relative to the sandbox:

    ```file:notes/plan.md
    # Plan
    ```

Code finds those blocks by their structure (fences and the `file:` info string), never by what the words mean, and
checks every path before it writes. Nothing is ever run: this module only writes text files."""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

MAX_BYTES = 1_000_000                       # per file
MAX_FILES = 20                              # per answer
BLOCKED = {".git", ".venv", ".requisition"}   # no write lands inside one of these, at any depth
PROTECTED = {"CR.md"}                         # the person's instructions: never written, at any depth
HISTORY = Path(".requisition") / "history"    # old versions, kept before each overwrite

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")   # an opening fence and its info string


@dataclass(frozen=True)
class Block:
    """A `file:` block from an answer. `closed` is False when the answer ended inside it (cut off)."""
    path: str
    text: str
    closed: bool = True


@dataclass(frozen=True)
class Write:
    """What happened to one block: written (`ok`) or rejected, and a short note (or the reason it was rejected)."""
    path: str
    ok: bool
    note: str


class Rejected(Exception):
    """A path or file the sandbox will not write; the message says why."""


def fences(answer: str) -> list[tuple[str, str, bool]]:
    """Every fenced block in an answer, in order: (info string, body, closed). A block closes on a line of the same
    fence character, at least as long as the opening fence (so a file holding ``` lines can be opened with ````);
    `closed` is False when the answer ended inside it (cut off)."""
    return [(info, body, closed) for info, body, closed, _, _ in spans(answer)]


def spans(answer: str) -> list[tuple[str, str, bool, int, int]]:
    """The same blocks as fences(), each with the lines it takes: (info, body, closed, first line, line after it),
    counted from 0 in answer.splitlines()."""
    blocks: list[tuple[str, str, bool, int, int]] = []
    fence, info, body, start = "", "", [], 0
    for n, line in enumerate(answer.splitlines(keepends=True)):
        bare = line.rstrip("\r\n")
        if not fence:
            m = _FENCE.match(bare)
            if m and not (m[1][0] == "`" and "`" in m[2]):    # a ``` info string never holds a backtick
                fence, info, body, start = m[1], m[2].strip(), [], n
        elif bare.strip().startswith(fence) and set(bare.strip()) == {fence[0]}:
            blocks.append((info, "".join(body), True, start, n + 1))
            fence = ""
        else:
            body.append(line)
    if fence:
        blocks.append((info, "".join(body), False, start, len(answer.splitlines())))
    return blocks


def parse(answer: str) -> list[Block]:
    """The `file:` blocks in an answer, in order. Other fenced blocks are skipped whole, so a `file:` line shown
    inside an example is not a file."""
    return [Block(info[len("file:"):].strip(), body, closed) for info, body, closed in fences(answer)
            if info.startswith("file:")]


def runs(answer: str) -> list[str]:
    """The `run` blocks in an answer: shell commands the model asks the computer to run. A cut-off one is left out."""
    return [body for info, body, closed in fences(answer) if info == "run" and closed and body.strip()]


class Sandbox:
    def __init__(self, root: str | Path, max_bytes: int = MAX_BYTES, max_files: int = MAX_FILES):
        self.root = Path(root).resolve()
        self.max_bytes = max_bytes
        self.max_files = max_files

    def check(self, path: str) -> Path:
        """The real path a write of `path` would land on, or raise Rejected with the reason."""
        if not path:
            raise Rejected("no path given")
        if Path(path).is_absolute():
            raise Rejected("an absolute path; only paths relative to the folder are allowed")
        # each part on the way down, the target included: one that is a symlink must lead inside
        part = self.root
        for name in Path(path).parts:
            part = part / name
            if part.is_symlink() and not part.resolve().is_relative_to(self.root):
                raise Rejected(f"{part.relative_to(self.root)} is a symlink leading outside the folder")
        real = (self.root / path).resolve()
        if not real.is_relative_to(self.root):
            raise Rejected("outside the folder")
        inside = set(real.relative_to(self.root).parts)
        if not inside:
            raise Rejected("the folder itself is not a file")
        if BLOCKED & inside:
            raise Rejected(f"inside {', '.join(sorted(BLOCKED & inside))}, which is never written")
        if real.name in PROTECTED:
            raise Rejected(f"{real.name} holds the person's instructions and is never written")
        if real.exists() and not real.is_file():
            raise Rejected("a folder or other non-file is there")
        return real

    def write(self, block: Block, stamp: str) -> Write:
        """Write one block, keeping the old version under .requisition/history/<stamp>/ first."""
        try:
            if not block.closed:
                raise Rejected("the block was not closed (the answer was cut off)")
            data = block.text.encode()
            if len(data) > self.max_bytes:
                raise Rejected(f"over {self.max_bytes:,} bytes")
            real = self.check(block.path)
        except Rejected as e:
            return Write(block.path, False, str(e))
        shown = str(real.relative_to(self.root))
        if real.exists():
            if real.read_bytes() == data:
                return Write(shown, True, "unchanged")
            old = self.root / HISTORY / stamp / shown
            if not old.exists():      # two blocks for one path: keep the version from before this answer
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real, old)
            note = f"changed; the old one is in {old.relative_to(self.root)}"
        else:
            note = "new"
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_bytes(data)
        return Write(shown, True, note)

    def write_all(self, answer: str) -> list[Write]:
        """Write every `file:` block in an answer, up to `max_files`; the rest are rejected."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        blocks = parse(answer)
        done = [self.write(b, stamp) for b in blocks[:self.max_files]]
        return done + [Write(b.path, False, f"over {self.max_files} files in one answer")
                       for b in blocks[self.max_files:]]
