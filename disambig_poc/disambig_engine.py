"""Core engine for Execution-Guided Active Disambiguation on BIRD Mini-Dev SQLite DBs.

Implements four technical modules:
1. Value-Aware Schema & Foreign-Key Grounder (automatic read-only DB profiling)
2. Multi-Hypothesis SQL Space Sampling
3. Execution Equivalence Clustering + sqlglot AST Structural Divergence Analysis
4. Execution-Grounded Active Clarification + Leak-Free User Simulator
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import sqlglot
from sqlglot import exp


STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "many", "much", "the", "and", "for", "with", "from", "that", "this",
    "are", "was", "were", "have", "has", "had", "not", "all", "any", "each",
    "among", "into", "over", "under", "more", "than", "less", "most", "least",
    "between", "their", "our", "your", "want", "need", "see", "know", "find",
    "list", "give", "show", "tell", "please", "review", "reviewing", "putting",
    "together", "preparing", "comparing", "focus", "total", "number", "count",
    "average", "rate", "percentage", "percent", "share", "ratio", "highest",
    "lowest", "top", "per", "out", "there", "would", "could", "should",
}


def extract_sql(text: str) -> str:
    """Extract a clean SELECT/WITH SQL query from an LLM response."""
    if not text:
        return ""
    fences = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    candidates = fences if fences else [text]
    for cand in reversed(candidates):
        cand = cand.strip()
        m = re.search(r"\b(WITH|SELECT)\b.*", cand, flags=re.IGNORECASE | re.DOTALL)
        if m:
            sql = m.group(0).strip()
            # Strip trailing explanation after final semicolon if any
            if ";" in sql:
                sql = sql.split(";")[0].strip()
            return sql
    return ""


def safe_execute(db_path: Path, sql: str, max_steps: int = 25000, max_rows: int = 2000) -> dict[str, Any]:
    """Execute a read-only SQL query safely with a progress-step timeout."""
    if not sql or not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        return {"ok": False, "error": "Empty or non-SELECT query", "rows": []}
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    ticks = itertools.count()
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_progress_handler(lambda: 1 if next(ticks) > max_steps else 0, 2000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows)
        cols = [d[0] for d in (cur.description or [])]
        return {"ok": True, "error": None, "rows": rows, "columns": cols}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:220], "rows": []}
    finally:
        conn.set_progress_handler(None, 0)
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
    """Order-insensitive canonical representation matching BIRD EX semantics."""
    normed = [tuple(_norm_cell(c) for c in row) for row in rows]
    return tuple(sorted(normed))


def result_signature(rows: list[tuple[Any, ...]]) -> str:
    normed = normalize_rows(rows)
    payload = json.dumps(normed, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def bird_ex_match(pred_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]]) -> bool:
    """Official BIRD Execution Accuracy comparison (set/multiset equivalence with float tolerance)."""
    p_set = set(normalize_rows(pred_rows))
    g_set = set(normalize_rows(gold_rows))
    if len(p_set) != len(g_set):
        return False
    if p_set == g_set:
        return True
    # Fallback pairwise tolerance check for borderline rounding (e.g., 0.3333 vs 0.3334)
    p_list = sorted(p_set)
    g_list = sorted(g_set)
    for pr, gr in zip(p_list, g_list):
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


def is_empty_or_null_result(rows: list[tuple[Any, ...]]) -> bool:
    if not rows:
        return True
    if len(rows) == 1 and all(c is None or c == 0 for c in rows[0]):
        return True
    return False


# ---------------------------------------------------------------------------
# Module 1: Value-Aware Schema & Foreign-Key Grounder
# ---------------------------------------------------------------------------

def build_db_value_profile(db_path: Path, question: str, max_enum_card: int = 20) -> str:
    """Inspect ready-made SQLite DB for FK joins, categorical enums, and question-matched cell values."""
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        keywords = [
            w.lower() for w in re.findall(r"[A-Za-z0-9_'-]{3,}", question)
            if w.lower() not in STOPWORDS and not w.isdigit()
        ]
        fk_lines: list[str] = []
        enum_lines: list[str] = []
        match_lines: list[str] = []

        for tbl in tables:
            qtbl = f'`{tbl}`'
            for fk in conn.execute(f"PRAGMA foreign_key_list({qtbl})").fetchall():
                # (id, seq, table, from, to, ...)
                fk_lines.append(f"{tbl}.{fk[3]} = {fk[2]}.{fk[4]}")

            cols = conn.execute(f"PRAGMA table_info({qtbl})").fetchall()
            for col in cols:
                cname, ctype = col[1], (col[2] or "").upper()
                if not any(t in ctype for t in ("CHAR", "TEXT", "CLOB", "")):
                    continue
                qcol = f'`{cname}`'
                try:
                    d_rows = conn.execute(
                        f"SELECT DISTINCT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL LIMIT {max_enum_card + 5}"
                    ).fetchall()
                except Exception:
                    continue
                vals = [str(r[0]).strip() for r in d_rows if str(r[0]).strip()]
                if not vals:
                    continue
                # Skip long prose or pure IDs/dates
                if sum(len(v) for v in vals) / len(vals) > 45:
                    continue
                if 1 <= len(vals) <= max_enum_card:
                    sample_str = ", ".join(repr(v) for v in vals[:12])
                    enum_lines.append(f"- {tbl}.{cname} distinct values: [{sample_str}]")
                elif keywords:
                    # High-cardinality text column: probe top keyword matches in DB
                    hits: list[str] = []
                    for kw in keywords[:6]:
                        try:
                            m_rows = conn.execute(
                                f"SELECT DISTINCT {qcol} FROM {qtbl} WHERE LOWER({qcol}) LIKE ? LIMIT 4",
                                (f"%{kw}%",),
                            ).fetchall()
                            for mr in m_rows:
                                s = str(mr[0]).strip()
                                if s and len(s) <= 60 and s not in hits:
                                    hits.append(s)
                        except Exception:
                            pass
                    if hits:
                        match_lines.append(
                            f"- {tbl}.{cname} matching values in DB: [{', '.join(repr(h) for h in hits[:6])}]"
                        )

        parts: list[str] = []
        if fk_lines:
            parts.append("Verified Foreign Keys:\n" + "\n".join(f"- {x}" for x in fk_lines[:15]))
        if match_lines:
            parts.append("Question-Matched Entity Strings Found in DB:\n" + "\n".join(match_lines[:10]))
        if enum_lines:
            parts.append("Low-Cardinality Categorical Values in DB:\n" + "\n".join(enum_lines[:10]))
        return "\n\n".join(parts)[:1800]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Module 3: sqlglot AST Structural Feature Extraction & Cluster Diff
# ---------------------------------------------------------------------------

def extract_ast_features(sql: str) -> dict[str, set[str]]:
    """Parse SQLite SQL into structural AST features using sqlglot."""
    feats: dict[str, set[str]] = {
        "tables": set(),
        "columns": set(),
        "literals": set(),
        "agg_formulas": set(),
        "joins_limits": set(),
    }
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return feats

    for t in tree.find_all(exp.Table):
        if t.name:
            feats["tables"].add(t.name.lower())

    for c in tree.find_all(exp.Column):
        if c.name:
            prefix = f"{c.table.lower()}." if c.table else ""
            feats["columns"].add(f"{prefix}{c.name.lower()}")

    for lit in tree.find_all(exp.Literal):
        val = str(lit.this).strip()
        if val:
            feats["literals"].add(repr(val) if lit.is_string else val)

    for agg in tree.find_all(exp.AggFunc):
        feats["agg_formulas"].add(agg.sql(dialect="sqlite").lower())

    for arith in tree.find_all((exp.Div, exp.Mul, exp.Add, exp.Sub)):
        feats["agg_formulas"].add(arith.sql(dialect="sqlite").lower()[:80])

    for d in tree.find_all(exp.Distinct):
        feats["agg_formulas"].add("DISTINCT")

    for j in tree.find_all(exp.Join):
        kind = (j.side or j.kind or "INNER").upper()
        feats["joins_limits"].add(f"{kind}_JOIN")

    for lim in tree.find_all(exp.Limit):
        feats["joins_limits"].add(lim.sql(dialect="sqlite").upper())

    return feats


def cluster_and_diff_hypotheses(
    db_path: Path, candidate_sqls: list[str]
) -> dict[str, Any]:
    """Execute candidate SQLs, cluster into execution equivalence classes, and compute sqlglot AST diffs."""
    clusters: dict[str, dict[str, Any]] = {}
    exec_logs: list[dict[str, Any]] = []

    for idx, sql in enumerate(candidate_sqls):
        if not sql:
            exec_logs.append({"idx": idx, "ok": False, "error": "No SQL extracted"})
            continue
        res = safe_execute(db_path, sql)
        if not res["ok"]:
            exec_logs.append({"idx": idx, "sql": sql, "ok": False, "error": res["error"]})
            continue
        sig = result_signature(res["rows"])
        preview = [tuple(round(c, 4) if isinstance(c, float) else c for c in r) for r in res["rows"][:3]]
        empty_flag = is_empty_or_null_result(res["rows"])
        exec_logs.append({
            "idx": idx,
            "sql": sql,
            "ok": True,
            "sig": sig,
            "row_count": len(res["rows"]),
            "empty_or_null": empty_flag,
            "preview": preview,
        })
        if sig not in clusters:
            clusters[sig] = {
                "sig": sig,
                "count": 0,
                "rep_sql": sql,
                "all_sqls": [],
                "rows": res["rows"],
                "row_count": len(res["rows"]),
                "empty_or_null": empty_flag,
                "preview": preview,
                "ast": extract_ast_features(sql),
            }
        clusters[sig]["count"] += 1
        clusters[sig]["all_sqls"].append(sql)

    # Prefer non-empty clusters first, then sort by vote count descending
    ranked = sorted(
        clusters.values(),
        key=lambda c: (not c["empty_or_null"], c["count"]),
        reverse=True,
    )
    non_empty = [c for c in ranked if not c["empty_or_null"]]

    # Determine whether clarification is needed
    if not ranked:
        return {
            "needs_clarification": True,
            "reason": "ALL_EXECUTION_FAILED",
            "num_valid": 0,
            "num_clusters": 0,
            "ranked_clusters": [],
            "ambiguity_types": ["EXECUTION_FAILURE"],
            "ast_diff_report": "All initial SQL candidates failed execution; clarify exact metric definition and filter terms.",
            "exec_logs": exec_logs,
        }

    if len(non_empty) == 1 and len(ranked) == 1 and ranked[0]["count"] >= 2:
        # Unanimous non-empty execution equivalence across hypotheses -> 0-turn fast output!
        return {
            "needs_clarification": False,
            "reason": "UNANIMOUS_EXECUTION_EQUIVALENCE",
            "num_valid": sum(c["count"] for c in ranked),
            "num_clusters": 1,
            "ranked_clusters": ranked,
            "ambiguity_types": [],
            "ast_diff_report": "All valid SQL hypotheses produced identical results on the database.",
            "exec_logs": exec_logs,
        }

    if len(non_empty) == 0:
        # Every candidate returned empty/NULL/0 -> silent filter/value mismatch trap!
        rep = ranked[0]
        return {
            "needs_clarification": True,
            "reason": "EMPTY_OR_ZERO_RESULT_TRAP",
            "num_valid": sum(c["count"] for c in ranked),
            "num_clusters": len(ranked),
            "ranked_clusters": ranked,
            "ambiguity_types": ["VALUE_OR_THRESHOLD"],
            "ast_diff_report": (
                f"Warning: Candidate SQLs returned empty/zero results {rep['preview']}. "
                f"Filter literals used: {sorted(rep['ast']['literals'])}; columns used: {sorted(rep['ast']['columns'])}."
            ),
            "exec_logs": exec_logs,
        }

    # Multiple distinct execution clusters exist: run pairwise sqlglot AST diff across top clusters!
    top_clusters = non_empty[:3] if len(non_empty) >= 2 else ranked[:2]
    amb_types: list[str] = []
    diff_lines: list[str] = []

    for i, c in enumerate(top_clusters, 1):
        diff_lines.append(
            f"Cluster {i} (votes={c['count']}, rows={c['row_count']}, sample_output={c['preview']}):\n"
            f"  SQL: {c['rep_sql']}"
        )

    if len(top_clusters) >= 2:
        a, b = top_clusters[0]["ast"], top_clusters[1]["ast"]
        col_diff = sorted(a["columns"] ^ b["columns"])
        lit_diff = sorted(a["literals"] ^ b["literals"])
        agg_diff = sorted(a["agg_formulas"] ^ b["agg_formulas"])
        join_diff = sorted(
            (a["tables"] ^ b["tables"]) | (a["joins_limits"] ^ b["joins_limits"])
        )

        if col_diff:
            amb_types.append("COLUMN_MAPPING")
            diff_lines.append(f"AST Diff - Contested Columns: {col_diff}")
        if lit_diff:
            amb_types.append("VALUE_OR_THRESHOLD")
            diff_lines.append(f"AST Diff - Contested Filter Values/Constants: {lit_diff}")
        if agg_diff:
            amb_types.append("FORMULA_OR_AGGREGATION")
            diff_lines.append(f"AST Diff - Contested Formula/Aggregation: {agg_diff}")
        if join_diff:
            amb_types.append("JOIN_OR_SCOPE")
            diff_lines.append(f"AST Diff - Contested Tables/Joins/Limits: {join_diff}")

    if not amb_types:
        amb_types.append("LOGIC_STRUCTURE")

    return {
        "needs_clarification": True,
        "reason": "EXECUTION_CLUSTER_CONFLICT",
        "num_valid": sum(c["count"] for c in ranked),
        "num_clusters": len(ranked),
        "ranked_clusters": ranked,
        "ambiguity_types": amb_types,
        "ast_diff_report": "\n".join(diff_lines),
        "exec_logs": exec_logs,
    }


# ---------------------------------------------------------------------------
# LLM Client Helper (OpenAI-compatible endpoint: local llama-server or SiliconFlow)
# ---------------------------------------------------------------------------

def chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    api_key: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if "siliconflow" in endpoint.lower():
        payload["enable_thinking"] = False
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    choice = data["choices"][0]
    return {
        "content": (choice["message"].get("content") or "").strip(),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
    }
