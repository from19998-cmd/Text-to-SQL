"""Shared read-only SQLite execution sandbox and official BIRD EX evaluation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any


def extract_sql(text: str) -> str:
    """Extract a single SELECT/WITH SQL statement from an LLM response."""
    if not text:
        return ""
    fences = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    candidates = fences if fences else [text]
    for cand in reversed(candidates):
        cand = cand.strip()
        m = re.search(r"\b(WITH|SELECT)\b.*", cand, flags=re.IGNORECASE | re.DOTALL)
        if m:
            sql = m.group(0).strip()
            for pos, char in enumerate(sql):
                if char == ";" and sqlite3.complete_statement(sql[:pos + 1]):
                    sql = sql[:pos].strip()
                    break
            return sql
    return ""


def extract_multiple_sqls(text: str) -> list[str]:
    """Extract multiple distinct fenced SQL queries from an LLM response."""
    fences = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    out: list[str] = []
    for block in fences:
        sql = extract_sql(f"```sql\n{block}\n```")
        if sql and sql not in out:
            out.append(sql)
    if not out:
        single = extract_sql(text)
        if single:
            out.append(single)
    return out


def safe_execute(
    db_target: Path | sqlite3.Connection,
    sql: str,
    max_steps: int = 30000,
    max_rows: int = 2000,
) -> dict[str, Any]:
    """Execute a read-only SQL query on a file Path or in-memory Connection with step timeout."""
    if not sql or not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        return {"ok": False, "error": "Empty or non-SELECT query", "rows": [], "latency_ms": 0.0}

    owns_conn = isinstance(db_target, Path)
    if owns_conn:
        uri = f"file:{db_target.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    else:
        conn = db_target

    ticks = itertools.count()
    t0 = time.perf_counter()
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_progress_handler(lambda: 1 if next(ticks) > max_steps else 0, 2000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows)
        cols = [d[0] for d in (cur.description or [])]
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": True, "error": None, "rows": rows, "columns": cols, "latency_ms": dt_ms}
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": False, "error": str(exc)[:220], "rows": [], "latency_ms": dt_ms}
    finally:
        conn.set_progress_handler(None, 0)
        if owns_conn:
            conn.close()


def _norm_cell(val: Any) -> Any:
    if val is None:
        return ("NULL", "")
    if isinstance(val, bool):
        return ("NUM", int(val))
    if isinstance(val, (int, float)):
        if math.isnan(val) or math.isinf(val):
            return ("STR", str(val))
        return ("NUM", round(float(val), 4))
    s = str(val).strip()
    try:
        f = float(s)
        if not (math.isnan(f) or math.isinf(f)):
            return ("NUM", round(f, 4))
    except ValueError:
        pass
    return ("STR", s)


def normalize_rows(rows: list[tuple[Any, ...]]) -> tuple[tuple[Any, ...], ...]:
    normed = [tuple(_norm_cell(c) for c in row) for row in rows]
    return tuple(sorted(normed))


def result_signature(rows: list[tuple[Any, ...]]) -> str:
    payload = json.dumps(normalize_rows(rows), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_empty_or_null_result(rows: list[tuple[Any, ...]]) -> bool:
    if not rows:
        return True
    if len(rows) == 1 and all(c is None or c == 0 for c in rows[0]):
        return True
    return False


def bird_ex_match(pred_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]]) -> bool:
    """Official BIRD Execution Accuracy comparison with float rounding tolerance."""
    p_set = set(normalize_rows(pred_rows))
    g_set = set(normalize_rows(gold_rows))
    if len(p_set) != len(g_set):
        return False
    if p_set == g_set:
        return True
    for pr, gr in zip(sorted(p_set), sorted(g_set)):
        if len(pr) != len(gr):
            return False
        for (pt, pv), (gt, gv) in zip(pr, gr):
            if pt != gt:
                return False
            if pt == "NUM":
                if not math.isclose(pv, gv, rel_tol=1e-3, abs_tol=1e-3):
                    return False
            elif pv != gv:
                return False
    return True
