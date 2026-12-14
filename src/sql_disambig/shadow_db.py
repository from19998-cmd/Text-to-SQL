"""[Member C] In-memory sampled shadow SQLite sub-database builder for fast candidate trial runs."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any


def build_shadow_sqlite(
    db_path: Path,
    max_rows_per_table: int = 1500,
) -> tuple[sqlite3.Connection, dict[str, Any]]:
    """Create an in-memory (`:memory:`) sampled SQLite sub-database preserving schema DDL and table samples."""
    t0 = time.perf_counter()
    src_uri = f"file:{db_path.as_posix()}?mode=ro"
    src = sqlite3.connect(src_uri, uri=True)
    mem = sqlite3.connect(":memory:")

    stats: dict[str, Any] = {"tables": {}, "build_ms": 0.0}
    try:
        ddl_rows = src.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL"
        ).fetchall()

        for tbl_name, create_sql in ddl_rows:
            mem.execute(create_sql)
            qtbl = f"`{tbl_name}`"
            rows = src.execute(f"SELECT * FROM {qtbl} LIMIT {int(max_rows_per_table)}").fetchall()
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                mem.executemany(f"INSERT INTO {qtbl} VALUES ({placeholders})", rows)
            stats["tables"][tbl_name] = len(rows)

        mem.commit()
        mem.execute("PRAGMA query_only = ON")
        stats["build_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return mem, stats
    finally:
        src.close()
