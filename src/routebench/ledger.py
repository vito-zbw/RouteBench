"""Local, transactional accounting for inference attempts and cached outputs."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Attempt:
    key: str
    attempt: int
    model: str
    elapsed_ms: float
    status: str
    input_tokens: int | None
    output_tokens: int | None
    error: str | None = None


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.cell: tuple[str, str, str] | None = None
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS attempts (
                key TEXT NOT NULL, attempt INTEGER NOT NULL, model TEXT NOT NULL,
                elapsed_ms REAL NOT NULL, status TEXT NOT NULL,
                input_tokens INTEGER, output_tokens INTEGER, error TEXT,
                PRIMARY KEY (key, attempt)
            );
            CREATE TABLE IF NOT EXISTS attempt_cells (
                key TEXT NOT NULL, attempt INTEGER NOT NULL, run_id TEXT NOT NULL,
                qid TEXT NOT NULL, plan TEXT NOT NULL, PRIMARY KEY (key, attempt)
            );
            CREATE TABLE IF NOT EXISTS responses (
                key TEXT PRIMARY KEY, content TEXT NOT NULL
            );
            """
        )

    @contextmanager
    def for_cell(self, run_id: str, qid: str, plan: str) -> Iterator[None]:
        if self.cell is not None:
            raise RuntimeError("A ledger cell is already active")
        self.cell = (run_id, qid, plan)
        try:
            yield
        finally:
            self.cell = None

    def cached(self, key: str) -> str | None:
        row = self.connection.execute("SELECT content FROM responses WHERE key=?", (key,)).fetchone()
        return str(row[0]) if row else None

    def next_attempt(self, key: str) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(MAX(attempt), 0) FROM attempts WHERE key=?", (key,)
        ).fetchone()
        return int(row[0]) + 1

    def record(self, item: Attempt, content: str | None = None) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (item.key, item.attempt, item.model, item.elapsed_ms, item.status,
                 item.input_tokens, item.output_tokens, item.error),
            )
            if self.cell is not None:
                self.connection.execute("INSERT INTO attempt_cells VALUES (?, ?, ?, ?, ?)",
                                        (item.key, item.attempt, *self.cell))
            if content is not None:
                self.connection.execute(
                    "INSERT INTO responses VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
                    (item.key, content),
                )

    def close(self) -> None:
        self.connection.close()
