"""[Member B] Programmatic sqlglot AST counterfactual mutator to prevent LLM mode collapse."""

from __future__ import annotations

import sqlglot
from sqlglot import exp


def _is_opaque_code(val: str, question: str) -> bool:
    """True when an enum code (e.g. 'F', 'P', 'A', 'B') does not appear verbatim as a clear word in the question."""
    v = val.strip()
    if not v:
        return False
    if len(v) <= 3:
        # Short code like 'F', 'P', 'SME', 'CZE': check if exact token is absent in question
        q_tokens = {tok.upper() for tok in question.replace("?", " ").replace(",", " ").split()}
        return v.upper() not in q_tokens
    return v.lower() not in question.lower()


def generate_ast_counterfactuals(
    base_sql: str,
    question: str,
    enum_map: dict[str, list[str]],
    max_variants: int = 4,
) -> list[str]:
    """Deterministically mutate opaque enum filters, DISTINCT counts, and scale factors via sqlglot AST."""
    if not base_sql:
        return []
    try:
        tree = sqlglot.parse_one(base_sql, read="sqlite")
    except Exception:
        return []

    variants: list[str] = []

    # 1. Opaque Enum Filter Perturbation (e.g., Virtual = 'P' -> 'F', 'V', ...)
    for eq_node in tree.find_all(exp.EQ):
        left, right = eq_node.left, eq_node.right
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
            col_key = left.name.lower()
            cur_val = str(right.this)
            siblings = enum_map.get(col_key, [])
            if siblings and _is_opaque_code(cur_val, question):
                for alt in siblings:
                    if alt != cur_val:
                        mutated = tree.copy()
                        for target_eq in mutated.find_all(exp.EQ):
                            if target_eq.sql("sqlite") == eq_node.sql("sqlite"):
                                target_eq.set("expression", exp.Literal.string(alt))
                                break
                        sql_str = mutated.sql(dialect="sqlite")
                        if sql_str not in variants and sql_str != base_sql:
                            variants.append(sql_str)
                        if len(variants) >= max_variants:
                            return variants

    # 2. Join Fan-out Deduplication Probe: COUNT(col) -> COUNT(DISTINCT col) when JOIN exists
    has_join = any(True for _ in tree.find_all(exp.Join))
    if has_join and len(variants) < max_variants:
        for cnt in tree.find_all(exp.Count):
            if not isinstance(cnt.this, exp.Distinct) and isinstance(cnt.this, exp.Column):
                mutated = tree.copy()
                for m_cnt in mutated.find_all(exp.Count):
                    if m_cnt.sql("sqlite") == cnt.sql("sqlite"):
                        m_cnt.set("this", exp.Distinct(expressions=[m_cnt.this.copy()]))
                        break
                sql_str = mutated.sql(dialect="sqlite")
                if sql_str not in variants and sql_str != base_sql:
                    variants.append(sql_str)
                break

    # 3. Monthly / Percentage Scale Probe (e.g., "monthly" AVG(x) vs AVG(x)/12, "percent" ratio vs * 100)
    q_low = question.lower()
    select_exprs = tree.expressions
    if len(select_exprs) == 1 and len(variants) < max_variants:
        proj = select_exprs[0]
        inner = proj.this if isinstance(proj, exp.Alias) else proj
        inner_sql = inner.sql("sqlite")
        if "monthly" in q_low and "/ 12" not in inner_sql and "/12" not in inner_sql:
            mutated = tree.copy()
            target = mutated.expressions[0]
            scaled = exp.Div(this=(target.this.copy() if isinstance(target, exp.Alias) else target.copy()),
                             expression=exp.Literal.number(12))
            if isinstance(target, exp.Alias):
                target.set("this", scaled)
            else:
                mutated.expressions[0] = scaled
            variants.append(mutated.sql(dialect="sqlite"))
        elif ("percent" in q_low or "%" in q_low) and "100" not in inner_sql:
            mutated = tree.copy()
            target = mutated.expressions[0]
            scaled = exp.Mul(this=(target.this.copy() if isinstance(target, exp.Alias) else target.copy()),
                             expression=exp.Literal.number(100.0))
            if isinstance(target, exp.Alias):
                target.set("this", scaled)
            else:
                mutated.expressions[0] = scaled
            variants.append(mutated.sql(dialect="sqlite"))

    return variants[:max_variants]
