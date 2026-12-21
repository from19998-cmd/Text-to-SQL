"""[Member C] AST deduplication, execution equivalence clustering, and sqlglot AST structural diff."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from .executor import is_empty_or_null_result, result_signature, safe_execute


def weighted_sqls(samples, probes):
    # Preserve insertion order for deterministic ties. Never fold literal case.
    groups = {}
    for sql, vote in [(s, 1) for s in samples] + [(s, 0) for s in probes]:
        if not sql or not sql.strip():
            continue
        try:
            key = sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite")
        except Exception:
            key = sql
        entry = groups.setdefault(key, [sql, 0])
        entry[1] += vote
    return groups.values()


def dedup_sqls_by_ast(sql_list: list[str]) -> list[str]:
    return [sql for sql, _ in weighted_sqls(sql_list, ())]


def extract_ast_features(sql: str) -> dict[str, set[str]]:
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
    for _ in tree.find_all(exp.Distinct):
        feats["agg_formulas"].add("DISTINCT")
    for j in tree.find_all(exp.Join):
        kind = (j.side or j.kind or "INNER").upper()
        feats["joins_limits"].add(f"{kind}_JOIN")
    for lim in tree.find_all(exp.Limit):
        feats["joins_limits"].add(lim.sql(dialect="sqlite").upper())
    return feats


def cluster_and_diff_hypotheses(
    db_target: Path | sqlite3.Connection,
    candidate_sqls: list[str],
    enable_equiv_gate: bool = True,
    enable_ast_diff: bool = True,
    probes=(),
) -> dict[str, Any]:
    """Trial-execute candidate SQLs, cluster by execution equivalence, and extract sqlglot AST diffs."""
    deduped = weighted_sqls(candidate_sqls, probes)
    clusters: dict[str, dict[str, Any]] = {}
    total_trial_ms = 0.0

    for sql, votes in deduped:
        res = safe_execute(db_target, sql)
        total_trial_ms += res["latency_ms"]
        if not res["ok"]:
            continue
        sig = result_signature(res["rows"])
        preview = [tuple(round(c, 4) if isinstance(c, float) else c for c in r) for r in res["rows"][:3]]
        empty_flag = is_empty_or_null_result(res["rows"])
        if sig not in clusters:
            clusters[sig] = {
                "sig": sig,
                "count": 0,
                "rep_sql": sql,
                "all_sqls": [],
                "row_count": len(res["rows"]),
                "empty_or_null": empty_flag,
                "preview": preview,
                "ast": extract_ast_features(sql),
            }
        clusters[sig]["count"] += votes
        clusters[sig]["all_sqls"].append(sql)

    ranked = sorted(
        clusters.values(),
        key=lambda c: (not c["empty_or_null"], c["count"]),
        reverse=True,
    )
    non_empty = [c for c in ranked if not c["empty_or_null"]]

    if not ranked:
        return {
            "needs_clarification": True,
            "reason": "ALL_EXECUTION_FAILED",
            "num_clusters": 0,
            "ranked_clusters": [],
            "ambiguity_types": ["EXECUTION_FAILURE"],
            "ast_diff_report": "All initial SQL candidates failed execution; clarify exact metric definition and filter terms.",
            "trial_latency_ms": round(total_trial_ms, 2),
        }

    support = [c["count"] for c in non_empty if c["count"]]
    if enable_equiv_gate and support and max(support) >= 3 and not (
            support == [4] and len(non_empty) > 1):
        return dict(needs_clarification=False, reason="STRONG_CONSENSUS",
                    num_clusters=len(ranked), ranked_clusters=ranked,
                    ambiguity_types=[], ast_diff_report="Strong natural consensus.",
                    trial_latency_ms=round(total_trial_ms, 2))

    if len(non_empty) == 0:
        rep = ranked[0]
        report = f"Candidate SQLs returned empty/null results {rep['preview']}."
        if enable_ast_diff:
            report += f" Literals: {sorted(rep['ast']['literals'])}; Columns: {sorted(rep['ast']['columns'])}."
        return {
            "needs_clarification": True,
            "reason": "EMPTY_OR_NULL_RESULT_TRAP",
            "num_clusters": len(ranked),
            "ranked_clusters": ranked,
            "ambiguity_types": ["VALUE_OR_THRESHOLD"],
            "ast_diff_report": report,
            "trial_latency_ms": round(total_trial_ms, 2),
        }

    top_clusters = non_empty[:3] if len(non_empty) >= 2 else ranked[:2]
    amb_types: list[str] = []
    diff_lines: list[str] = []

    for i, c in enumerate(top_clusters, 1):
        diff_lines.append(
            f"Cluster {i} (votes={c['count']}, rows={c['row_count']}, sample_output={c['preview']}):\n"
            f"  SQL: {c['rep_sql']}"
        )

    if enable_ast_diff and len(top_clusters) >= 2:
        a, b = top_clusters[0]["ast"], top_clusters[1]["ast"]
        col_diff = sorted(a["columns"] ^ b["columns"])
        lit_diff = sorted(a["literals"] ^ b["literals"])
        agg_diff = sorted(a["agg_formulas"] ^ b["agg_formulas"])
        join_diff = sorted((a["tables"] ^ b["tables"]) | (a["joins_limits"] ^ b["joins_limits"]))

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
        "reason": "EXECUTION_CLUSTER_CONFLICT" if len(ranked) >= 2 else "FORCED_NO_EQUIV_GATE",
        "num_clusters": len(ranked),
        "ranked_clusters": ranked,
        "ambiguity_types": amb_types,
        "ast_diff_report": "\n".join(diff_lines),
        "trial_latency_ms": round(total_trial_ms, 2),
    }
