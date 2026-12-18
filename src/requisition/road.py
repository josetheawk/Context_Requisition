"""The road: the turns a merge took out of the chat, kept on disk, and a log of every decision.

Nothing the user or the model wrote is thrown away. It is only kept out of the context, where it would cost tokens
on every call. SQLite because it is one file, needs no server, and makes a merge's writes one transaction."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS road (
    conv_id   TEXT NOT NULL,
    merged_id TEXT NOT NULL,     -- the merged request that took these turns' place
    seq       INTEGER NOT NULL,  -- their order: old request, old answer, new message
    id        TEXT NOT NULL,
    role      TEXT NOT NULL,
    content   TEXT NOT NULL,
    finished  INTEGER NOT NULL,
    merged    INTEGER NOT NULL,
    PRIMARY KEY (conv_id, merged_id, seq)
);
CREATE TABLE IF NOT EXISTS decisions (
    n       INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id TEXT NOT NULL,
    at      REAL NOT NULL,
    kind    TEXT NOT NULL,       -- keep, merge, abandoned, undo
    detail  TEXT NOT NULL        -- JSON: why, the side calls' raw answers, what was checked
);
"""


@dataclass(frozen=True)
class Turn:
    """One message in the chat. `finished`: an answer that ended by itself (a request is always finished).
    `merged`: a request rewritten from earlier turns, whose own road is on disk."""
    id: str
    role: str
    content: str
    finished: bool = True
    merged: bool = False

    def message(self) -> dict:
        return {"role": self.role, "content": self.content}


class Road:
    def __init__(self, path: str = ":memory:"):
        # a chat may send from a worker thread (the terminal UI does), one call at a time
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def commit(self, conv_id: str, merged_id: str, turns: list[Turn], detail: dict) -> None:
        """Store the turns a merge replaces and log the merge, both or neither."""
        with self.db:
            self.db.executemany(
                "INSERT INTO road VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(conv_id, merged_id, seq, t.id, t.role, t.content, t.finished, t.merged)
                 for seq, t in enumerate(turns)])
            self._log(conv_id, "merge", detail)

    def turns(self, conv_id: str, merged_id: str) -> list[Turn]:
        """The turns one merge replaced, in their order; [] when `merged_id` is not a merge."""
        rows = self.db.execute(
            "SELECT id, role, content, finished, merged FROM road WHERE conv_id = ? AND merged_id = ? ORDER BY seq",
            (conv_id, merged_id)).fetchall()
        return [Turn(id, role, content, bool(finished), bool(merged)) for id, role, content, finished, merged in rows]

    def take_back(self, conv_id: str, merged_id: str, detail: dict) -> list[Turn]:
        """Undo a merge on disk: return its turns, delete them from the road and log the undo, in one transaction."""
        turns = self.turns(conv_id, merged_id)
        with self.db:
            self.db.execute("DELETE FROM road WHERE conv_id = ? AND merged_id = ?", (conv_id, merged_id))
            self._log(conv_id, "undo", detail)
        return turns

    def log(self, conv_id: str, kind: str, detail: dict) -> None:
        with self.db:
            self._log(conv_id, kind, detail)

    def decisions(self, conv_id: str) -> list[dict]:
        """Every logged decision of a chat, oldest first: labelled data from real use."""
        rows = self.db.execute("SELECT at, kind, detail FROM decisions WHERE conv_id = ? ORDER BY n",
                               (conv_id,)).fetchall()
        return [{"at": at, "kind": kind, **json.loads(detail)} for at, kind, detail in rows]

    def _log(self, conv_id: str, kind: str, detail: dict) -> None:
        self.db.execute("INSERT INTO decisions (conv_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                        (conv_id, time.time(), kind, json.dumps(detail)))
