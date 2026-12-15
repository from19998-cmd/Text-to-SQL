"""Build a read-only, FK-aware in-memory sample from a SQLite database."""
import sqlite3
import time
from pathlib import Path


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def build_shadow_sqlite(db_path: Path, max_rows_per_table: int = 1500):
    if max_rows_per_table <= 0:
        raise ValueError("Sample size must be positive")
    start = time.perf_counter()
    mem = sqlite3.connect(":memory:", uri=True)
    try:
        mem.execute("ATTACH DATABASE ? AS src", (db_path.resolve().as_uri() + "?mode=ro",))
        tables = dict(mem.execute(
            "SELECT name, sql FROM src.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ))
        names = {name.lower(): name for name in tables}
        columns = {}
        for name, ddl in tables.items():
            mem.execute(ddl)
            columns[name] = list(mem.execute(f"PRAGMA main.table_info({quote(name)})"))

        links = {name: [] for name in tables}
        for name in tables:
            groups = {}
            for fk, seq, parent, child_col, ref, *_ in mem.execute(f"PRAGMA src.foreign_key_list({quote(name)})"):
                parent = names.get(parent.lower())
                if not parent:
                    continue
                if ref is None:
                    ref = next(col[1] for col in columns[parent] if col[5] == seq + 1)
                groups.setdefault((fk, parent), []).append((quote(child_col), quote(ref)))
            for (_, parent), pairs in groups.items():
                child_keys, parent_keys = zip(*pairs)
                links[name].append((parent, ", ".join(child_keys), ", ".join(parent_keys)))

        # Copy rowids too: heaps without declared keys must not duplicate rows on backfill.
        def copy(name, clause, params=()):
            table = quote(name)
            mem.execute(f"INSERT OR IGNORE INTO main.{table}(rowid, "
                        + ", ".join(quote(c[1]) for c in columns[name])
                        + f") SELECT rowid, * FROM src.{table} {clause}", params)

        done = set()
        while len(done) < len(tables):
            pending = [t for t in tables if t not in done]
            name = min(pending, key=lambda t: sum(p not in done and p != t for p, *_ in links[t]))
            table = quote(name)
            small = mem.execute(f"SELECT 1 FROM src.{table} LIMIT 1 OFFSET 3000").fetchone() is None
            if small:
                copy(name, "")
            else:
                conditions = [
                    f"({child}) IN (SELECT {ref} FROM main.{quote(parent)})"
                    for parent, child, ref in links[name] if parent in done
                ]
                if conditions:
                    copy(name, "WHERE " + " AND ".join(conditions) + f" LIMIT {max_rows_per_table}")
                count = mem.execute(f"SELECT COUNT(*) FROM main.{table}").fetchone()[0]
                if count < max_rows_per_table:
                    copy(name, f"WHERE rowid NOT IN (SELECT rowid FROM main.{table}) LIMIT {max_rows_per_table-count}")
                for _, col, kind, _, _, pk in columns[name]:
                    if pk or kind.upper() == "BLOB":
                        continue
                    field = quote(col)
                    values = mem.execute(
                        f"SELECT DISTINCT {field} FROM src.{table} WHERE {field} IS NOT NULL LIMIT 21"
                    ).fetchall()
                    if 1 <= len(values) <= 20:
                        present = set(mem.execute(f"SELECT DISTINCT {field} FROM main.{table}"))
                        for value in values:
                            if value not in present:
                                copy(name, f"WHERE {field} = ? ORDER BY rowid LIMIT 1", value)
            done.add(name)

        # Follow references to a fixed point, including self-references and cycles.
        while True:
            before = mem.total_changes
            for name, edges in links.items():
                for parent, child, ref in edges:
                    copy(parent, f"WHERE ({ref}) IN (SELECT {child} FROM main.{quote(name)})")
            if mem.total_changes == before:
                break
        for ddl, in mem.execute("SELECT sql FROM src.sqlite_master WHERE type='index' AND sql IS NOT NULL").fetchall():
            mem.execute(ddl)
        mem.commit()
        mem.execute("DETACH DATABASE src")
        mem.execute("PRAGMA query_only=ON")
        counts = {t: mem.execute(f"SELECT COUNT(*) FROM {quote(t)}").fetchone()[0] for t in tables}
        return mem, {"tables": counts, "build_ms": round((time.perf_counter()-start)*1000, 2)}
    except BaseException:
        mem.close()
        raise
