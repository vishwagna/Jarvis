"""SQLite storage layer: connection, schema, migrations. No business logic.

Why SQLite (and not a JSON file or a vector DB)?
  * single local file, zero servers, ships with Python;
  * transactions -> a crash mid-write never corrupts memory (JSON files do);
  * FTS5 full-text search built in -> relevant-memory retrieval without an
    embedding model. Vector search can be added later if keyword recall
    proves insufficient; for a personal assistant with tens-to-hundreds of
    facts it rarely is.

Migrations: ``PRAGMA user_version`` stores the schema version inside the DB
file. Each startup applies only the migrations the file hasn't seen, so the
schema can evolve in later phases without deleting your memories.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

# Append new migrations; never edit an old one once it has run anywhere.
MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE sessions (
        id          INTEGER PRIMARY KEY,
        started_at  TEXT NOT NULL,
        ended_at    TEXT,
        model       TEXT
    );

    CREATE TABLE messages (
        id          INTEGER PRIMARY KEY,
        session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content     TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        extracted   INTEGER NOT NULL DEFAULT 0   -- 1 once facts were mined from it
    );
    CREATE INDEX idx_messages_pending ON messages(extracted, id);

    CREATE TABLE facts (
        id            INTEGER PRIMARY KEY,
        key           TEXT NOT NULL UNIQUE,      -- e.g. user.name; upsert target
        value         TEXT NOT NULL,
        category      TEXT NOT NULL DEFAULT 'general',
        source        TEXT NOT NULL CHECK (source IN ('user', 'extracted')),
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        last_used_at  TEXT,
        use_count     INTEGER NOT NULL DEFAULT 0
    );
    """,
}

# Full-text index kept in sync with `facts` by triggers. Created separately
# (and idempotently) because some Python builds lack FTS5; we degrade instead
# of failing.
_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    key, value, content='facts', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, key, value) VALUES (new.id, new.key, new.value);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, key, value)
    VALUES ('delete', old.id, old.key, old.value);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF key, value ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, key, value)
    VALUES ('delete', old.id, old.key, old.value);
    INSERT INTO facts_fts(rowid, key, value) VALUES (new.id, new.key, new.value);
END;
"""


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")   # safe concurrent reads later (UI)
        self._migrate()
        self.fts_enabled = self._ensure_fts()
        log.info("Memory DB ready at %s (schema v%d, fts=%s)",
                 path, self.schema_version, self.fts_enabled)

    @property
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def _migrate(self) -> None:
        current = self.schema_version
        for version in sorted(v for v in MIGRATIONS if v > current):
            log.info("Applying memory migration v%d", version)
            with self.conn:  # one transaction per migration
                self.conn.executescript(MIGRATIONS[version])
                self.conn.execute(f"PRAGMA user_version = {version}")

    def _ensure_fts(self) -> bool:
        try:
            with self.conn:
                self.conn.executescript(_FTS_SQL)
                # Cheap for small tables; also repairs the index if facts were
                # written while FTS was unavailable.
                self.conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('rebuild')")
            return True
        except sqlite3.OperationalError as exc:
            log.warning("FTS5 unavailable (%s); memory retrieval falls back to recency", exc)
            return False

    def close(self) -> None:
        self.conn.close()
