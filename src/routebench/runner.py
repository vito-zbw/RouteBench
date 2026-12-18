"""Resumable paired runner; experimental gold is never passed to plans."""

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from routebench.ledger import Ledger
from routebench.router import PLANS


@dataclass(frozen=True)
class Query:
    qid: str
    text: str


@dataclass(frozen=True)
class Output:
    ranked_ids: tuple[str, ...]
    answer: str
    raw: str = ""


Plan = Callable[[str], Output]


class PairedRunner:
    def __init__(self, path: Path, run_id: str, *, fingerprints: Mapping[str, str]) -> None:
        if not run_id:
            raise ValueError("Run ID required")
        if not fingerprints or any(not key or not value for key, value in fingerprints.items()):
            raise ValueError("Run fingerprints must have nonempty names and values")
        self.fingerprints = json.dumps(dict(fingerprints), sort_keys=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS results (
                run_id TEXT NOT NULL, qid TEXT NOT NULL, plan TEXT NOT NULL,
                ranked_ids TEXT NOT NULL, answer TEXT NOT NULL, total_ms REAL NOT NULL,
                raw_output TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, qid, plan)
            )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS run_queries (
                run_id TEXT NOT NULL, qid TEXT NOT NULL, position INTEGER NOT NULL,
                text_hash TEXT NOT NULL, PRIMARY KEY (run_id, qid),
                UNIQUE (run_id, position)
            )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS run_inputs (
                run_id TEXT PRIMARY KEY, fingerprints TEXT NOT NULL
            )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS failed_attempts (
                attempt_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, qid TEXT NOT NULL,
                plan TEXT NOT NULL, total_ms REAL NOT NULL, error_type TEXT NOT NULL
            )"""
        )
        self.run_id = run_id

    def run(
        self, queries: Sequence[Query], plans: dict[str, Plan], *, ledger: Ledger | None = None,
    ) -> int:
        if set(plans) != set(PLANS):
            raise ValueError("All three plans must be supplied")
        if len({query.qid for query in queries}) != len(queries):
            raise ValueError("Duplicate question ID")
        # A resumed rotation must use exactly the same question text and positions.
        # Existing result rows without this manifest cannot be safely resumed.
        expected = [(self.run_id, query.qid, index,
                     hashlib.sha256(query.text.encode("utf-8")).hexdigest())
                    for index, query in enumerate(queries)]
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            frozen = self.db.execute(
                "SELECT fingerprints FROM run_inputs WHERE run_id=?", (self.run_id,)
            ).fetchone()
            existing = self.db.execute(
                "SELECT run_id, qid, position, text_hash FROM run_queries "
                "WHERE run_id=? ORDER BY position", (self.run_id,)
            ).fetchall()
            if frozen is None:
                prior_result = self.db.execute(
                    "SELECT 1 FROM results WHERE run_id=? LIMIT 1", (self.run_id,)
                ).fetchone()
                if existing or prior_result:
                    raise ValueError("Existing run lacks input fingerprints; use a new run ID")
                self.db.execute("INSERT INTO run_inputs VALUES (?, ?)",
                                (self.run_id, self.fingerprints))
                self.db.executemany("INSERT INTO run_queries VALUES (?, ?, ?, ?)", expected)
            elif frozen[0] != self.fingerprints:
                raise ValueError("Run fingerprints changed; use a new run ID")
            elif existing != expected:
                raise ValueError("Query text or order changed; use a new run ID")
        completed = 0
        for index, query in enumerate(queries):
            # Rotate plan order deterministically across all six permutations.
            order = (
                ("dense", "iterative", "graph"), ("dense", "graph", "iterative"),
                ("iterative", "dense", "graph"), ("iterative", "graph", "dense"),
                ("graph", "dense", "iterative"), ("graph", "iterative", "dense"),
            )[index % 6]
            for name in order:
                exists = self.db.execute(
                    "SELECT 1 FROM results WHERE run_id=? AND qid=? AND plan=?",
                    (self.run_id, query.qid, name),
                ).fetchone()
                if exists:
                    continue
                start = time.perf_counter_ns()
                try:
                    scope = ledger.for_cell(self.run_id, query.qid, name) if ledger else nullcontext()
                    with scope:
                        output = plans[name](query.text)
                    if len(output.ranked_ids) != 5 or len(set(output.ranked_ids)) != 5:
                        raise ValueError(f"{name} must return five unique passage IDs")
                except (Exception, KeyboardInterrupt) as exc:
                    elapsed = (time.perf_counter_ns() - start) / 1_000_000
                    with self.db:
                        self.db.execute(
                            "INSERT INTO failed_attempts (run_id, qid, plan, total_ms, error_type) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (self.run_id, query.qid, name, elapsed, type(exc).__name__),
                        )
                    raise
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                with self.db:
                    self.db.execute(
                        "INSERT INTO results (run_id, qid, plan, ranked_ids, answer, total_ms, "
                        "raw_output) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (self.run_id, query.qid, name, json.dumps(output.ranked_ids),
                         output.answer, elapsed, output.raw),
                    )
                completed += 1
        return completed

    def coverage(self) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT plan, COUNT(*) FROM results WHERE run_id=? GROUP BY plan", (self.run_id,)
        ).fetchall()
        return {plan: dict(rows).get(plan, 0) for plan in PLANS}

    def close(self) -> None:
        self.db.close()
