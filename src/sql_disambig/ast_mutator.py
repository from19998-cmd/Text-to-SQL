"""Bounded SQLite AST probes. Change exactly one node per hypothesis."""
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


def generate_ast_counterfactuals(base_sql: str, question: str, enum_map: dict[str, list[str]],
                                 max_variants: int = 4) -> list[str]:
    if not base_sql or max_variants <= 0:
        return []
    variants = []
    try:
        tree = sqlglot.parse_one(base_sql, read="sqlite")
        if not isinstance(tree, exp.Select):
            return []
        enums = {k.casefold(): vals for k, vals in enum_map.items()}
        aliases = {t.alias_or_name.casefold(): t.name.casefold() for t in tree.find_all(exp.Table)}
        canonical = tree.sql("sqlite")

        def emit(node, replacement):
            if len(variants) >= max_variants:
                return
            node.replace(replacement)
            try:
                sql = tree.sql("sqlite")
                if sql != canonical and sql not in variants:
                    variants.append(sql)
            finally:
                replacement.replace(node)

        for pred in list(tree.find_all(exp.EQ, exp.In)):
            col = pred.this
            values = pred.expressions if isinstance(pred, exp.In) else [pred.expression]
            if not isinstance(col, exp.Column):
                continue
            key = col.name.casefold()
            table = aliases.get(col.table.casefold(), col.table.casefold())
            options = enums.get(f"{table}.{key}", enums.get(key, []))
            used = {str(v.this).casefold() for v in values if isinstance(v, exp.Literal)}
            for lit in list(values):
                if not isinstance(lit, exp.Literal) or not lit.is_string:
                    continue
                if re.search(r"(?<!\w)" + re.escape(str(lit.this)) + r"(?!\w)", question, re.I):
                    continue
                for value in options:
                    if str(value).casefold() not in used:
                        emit(lit, exp.Literal.string(str(value)))
        if tree.find(exp.Join):
            for count in list(tree.find_all(exp.Count)):
                arg = count.this
                if isinstance(arg, exp.Column) and not arg.is_star:
                    emit(arg, exp.Distinct(expressions=[arg.copy()]))
                elif isinstance(arg, exp.Distinct) and len(arg.expressions) == 1:
                    emit(arg, arg.expressions[0].copy())
        for pred in list(tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ)):
            if not isinstance(pred.expression, exp.Literal) or pred.expression.is_string:
                continue
            opposite = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT, exp.EQ: exp.NEQ}
            emit(pred, opposite[type(pred)](this=pred.this.copy(), expression=pred.expression.copy()))
        for between in list(tree.find_all(exp.Between)):
            lower = exp.GT(this=between.this.copy(), expression=between.args["low"].copy())
            upper = exp.LT(this=between.this.copy(), expression=between.args["high"].copy())
            emit(between, exp.Paren(this=exp.and_(lower, upper)))
        if not variants and tree.find(exp.Join) and not tree.find(exp.AggFunc):
            tree.set("distinct", None if tree.args.get("distinct") else exp.Distinct())
            variants.append(tree.sql("sqlite"))
        if len(tree.expressions) == 1:
            proj = tree.expressions[0]
            inner = proj.this if isinstance(proj, exp.Alias) else proj
            if inner.find(exp.AggFunc):
                if "monthly" in question.lower() and not re.search(r"/\s*12\b", inner.sql()):
                    emit(inner, exp.Div(this=exp.Paren(this=inner.copy()), expression=exp.Literal.number(12.0)))
                elif ("percent" in question.lower() or "%" in question) and "100" not in inner.sql():
                    emit(inner, exp.Mul(this=exp.Paren(this=inner.copy()), expression=exp.Literal.number(100.0)))
    except (SqlglotError, ValueError, TypeError, AttributeError, RecursionError):
        return variants
    return variants
