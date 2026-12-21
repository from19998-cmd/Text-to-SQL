"""Fail closed on changes outside the evidence-backed edit."""
import re
import sqlglot
from sqlglot import exp
from .simulator import terms


def risk(sql, question, schema):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None
    for lit in tree.find_all(exp.Literal):
        code = lit.this
        if (lit.is_string and lit.find_ancestor(exp.Where, exp.Having, exp.If)
                and re.fullmatch(r"[A-Za-z]{1,2}|[^\w\s%_]{1,2}", code)
                and not re.search(r"(?<!\w)" + re.escape(code) + r"(?!\w)", question)):
            return "implicit_code"
    for term in re.findall(r"\b(?:abnormal|normal|elevated|high risk|overdue|delinquent|"
                           r"anemia|hypertension|obese|positive|negative|high|low)\b", question, re.I):
        if (not re.search(r"\b"+term+r"\b", schema, re.I)
                and not re.search(term+r".{0,15}\d", question, re.I)):
            return "undefined_threshold"
    return None


def supported_edit(base, proposed, reply):
    try:
        a, b = [sqlglot.parse_one(s, read="sqlite") for s in (base, proposed)]
        if a == b or not isinstance(b, exp.Query):
            return False
        # Mask one changed expression only. Equality checks all other clauses,
        # including nested queries, null checks, ordering and row limits.
        kinds = [exp.Literal, exp.Column, exp.Predicate, exp.AggFunc, exp.Div, exp.Mul]
        for kind in kinds:
            for old, new in zip(a.find_all(kind), b.find_all(kind)):
                if old == new or old.find_ancestor(exp.Join, exp.Limit, exp.Order, exp.Is):
                    continue
                if any(n.find(exp.Null, exp.Select, exp.Join, exp.Order, exp.Limit)
                       for n in (old, new)):
                    continue
                if isinstance(old, exp.Predicate) and not isinstance(old.parent, (exp.Where, exp.And, exp.Having)):
                    continue
                if isinstance(new, exp.Column) and old.table != new.table:
                    continue
                delta = terms(new.sql()) - terms(old.sql())
                if (not delta and not isinstance(new, exp.Literal)) or not delta <= terms(reply):
                    continue
                # Single-letter codes and exact thresholds must appear verbatim.
                if any(not re.search(r"(?<!\w)" + re.escape(x.this) + r"(?!\w)", reply)
                       for x in new.find_all(exp.Literal) if x not in list(old.find_all(exp.Literal))):
                    continue
                replacement = new.copy()
                old.replace(replacement)
                matched = a == b
                replacement.replace(old)
                if matched:
                    return True
    except Exception:
        return False
    return False
