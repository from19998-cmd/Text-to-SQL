"""[Member B] Value-aware database schema, foreign-key, and categorical enum grounder."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "many", "much", "the", "and", "for", "with", "from", "that", "this",
    "are", "was", "were", "have", "has", "had", "not", "all", "any", "each",
    "among", "into", "over", "under", "more", "than", "less", "most", "least",
    "between", "their", "our", "your", "want", "need", "see", "know", "find",
    "list", "give", "show", "tell", "please", "total", "number", "count",
    "average", "rate", "percentage", "percent", "share", "ratio", "highest",
    "lowest", "top", "per",
}


def inspect_db_grounding(db_path: Path, question: str, max_enum_card: int = 20) -> dict[str, Any]:
    """Extract foreign keys, low-cardinality enum maps, and keyword-matched entity values."""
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
        # Map lowercase column_name -> list of distinct enum string values
        enum_map: dict[str, list[str]] = {}

        for tbl in tables:
            qtbl = f"`{tbl}`"
            for fk in conn.execute(f"PRAGMA foreign_key_list({qtbl})").fetchall():
                fk_lines.append(f"{tbl}.{fk[3]} = {fk[2]}.{fk[4]}")

            for col in conn.execute(f"PRAGMA table_info({qtbl})").fetchall():
                cname, ctype = col[1], (col[2] or "").upper()
                if ctype and not any(t in ctype for t in ("CHAR", "TEXT", "CLOB")):
                    continue
                qcol = f"`{cname}`"
                try:
                    d_rows = conn.execute(
                        f"SELECT DISTINCT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL LIMIT {max_enum_card + 5}"
                    ).fetchall()
                except Exception:
                    continue
                vals = [str(r[0]).strip() for r in d_rows if str(r[0]).strip()]
                if not vals or sum(len(v) for v in vals) / len(vals) > 45:
                    continue

                if 2 <= len(vals) <= max_enum_card:
                    enum_map[cname.lower()] = vals
                    enum_map[f"{tbl.lower()}.{cname.lower()}"] = vals
                    sample_str = ", ".join(repr(v) for v in vals[:12])
                    enum_lines.append(f"- {tbl}.{cname} distinct values: [{sample_str}]")
                elif keywords:
                    hits: list[str] = []
                    for kw in keywords[:6]:
                        try:
                            m_rows = conn.execute(
                                f"SELECT DISTINCT {qcol} FROM (SELECT {qcol} FROM {qtbl} LIMIT 5000) WHERE LOWER({qcol}) LIKE ? LIMIT 4",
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
            parts.append("Low-Cardinality Categorical Values in DB:\n" + "\n".join(enum_lines[:12]))

        return {
            "profile_text": "\n\n".join(parts)[:2000],
            "enum_map": enum_map,
            "foreign_keys": fk_lines,
        }
    finally:
        conn.close()
