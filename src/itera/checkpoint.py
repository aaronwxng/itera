"""Single-writer, per-example checkpoints for deterministic optimization runs."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from itera.grid import Settings


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    run_id: str
    revision: str

    def __post_init__(self):
        if not self.run_id.strip() or not self.revision.strip():
            raise ValueError("Specify a run ID and callback revision")


def _encode(value):
    # Preserve types and order. Never unpickle user data.
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if type(value) in (list, tuple):
        return [type(value).__name__, [_encode(v) for v in value]]
    if isinstance(value, Settings):
        return ["settings", _encode(value.pairs)]
    if type(value) is dict:
        return ["dict", [[_encode(k), _encode(v)] for k, v in value.items()]]
    raise TypeError("Checkpoint values must use JSON data or tuples")


@contextmanager
def session(checkpoint, cases, configs, budget, local_search):
    if checkpoint is None:
        yield None
        return
    manifest = (
        checkpoint.revision,
        [(c.input, c.expected) for c in cases],
        configs,
        budget,
        local_search,
    )
    signature = sha256(
        json.dumps(_encode(manifest), allow_nan=False).encode()
    ).hexdigest()
    with closing(sqlite3.connect(checkpoint.path)) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, signature TEXT NOT NULL, revision TEXT NOT NULL,
            budget INTEGER NOT NULL, examples INTEGER NOT NULL, winner INTEGER, stop TEXT
        );
        CREATE TABLE IF NOT EXISTS rewards (
            run_id TEXT, candidate INTEGER, example INTEGER, reward REAL NOT NULL,
            PRIMARY KEY (run_id,candidate,example)
        );
        """)
        key = checkpoint.run_id
        with db:
            db.execute(
                "INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,NULL,NULL)",
                (key, signature, checkpoint.revision, budget, len(cases)),
            )
            saved = db.execute(
                "SELECT signature FROM runs WHERE run_id=?", (key,)
            ).fetchone()
            if saved != (signature,):
                raise ValueError(
                    "Checkpoint mismatch: use a new run ID for changed experiments"
                )
        yield _Store(db, key, {config: i for i, config in enumerate(configs)})


@dataclass
class _Store:
    db: sqlite3.Connection
    key: str
    indices: dict

    def get(self, config, index):
        row = self.db.execute(
            "SELECT reward FROM rewards WHERE run_id=? AND candidate=? AND example=?",
            (self.key, self.indices[config], index),
        ).fetchone()
        return None if row is None else row[0]

    def put(self, config, index, reward):
        with self.db:
            self.db.execute(
                "INSERT INTO rewards VALUES (?,?,?,?)",
                (self.key, self.indices[config], index, float(reward)),
            )

    def finish(self, result):
        with self.db:
            self.db.execute(
                "UPDATE runs SET winner=?, stop=? WHERE run_id=?",
                (self.indices[result.winner], result.stop, self.key),
            )
