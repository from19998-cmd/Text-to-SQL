"""Private side of V2.1. No schema or reference SQL."""
import re
from .simulator import REFUSAL, SQL_LEAK_PATTERN, terms

PROTOCOL = """Act as a business user. Answer ONLY the analyst's specific question from
the original request and private definitions. Never infer an answer from the offered
options. If the notes do not distinguish tables, data sources, record versus entity,
monthly versus cumulative, denominator or deduplication, refuse that choice.
For any unsupported part say 'I cannot clarify that further.' separately.
Use short business sentences, one fact per sentence. Include exact codes in quotes,
state thresholds and inclusion in words. No SQL, operators, table aliases,
illustrations, guessed numbers, or unsolicited rules. Do not repeat wrong options."""
SQL = re.compile(SQL_LEAK_PATTERN.pattern.replace('|DISTINCT','') +
                 r'|\bjoin\s+\w+\s+(?:as\s+)?\w*\s*on\b|\bselect\s+distinct\b', re.I)
DENY = re.compile(r"cannot|can't|unable|unsure|not (?:sure|specified|covered|provided|defined)|"
                  r"don't know|unclear|insufficient|no further|not enough", re.I)
NUMBER = r'(?<![\w])\d+(?:\.\d+)?(?!\w)'
COMPARE = {
    '>=': r'at least|no less than|greater than or equal to|at or above|>=|≥',
    '<=': r'at most|no more than|less than or equal to|at or below|<=|≤',
    '>': r'greater than|above|over|higher than|more than|>',
    '<': r'less than|below|under|lower than|<',
    '=': r'exactly|equal to|=',
}


def comparisons(text):
    text = re.sub(r"([<>])\s+=", r"\1=", text.lower())
    pattern = '|'.join('(?:'+p+')' for p in COMPARE.values())
    for m in re.finditer(r'('+pattern+r")\s*['\"]?("+NUMBER+')', text):
        yield next(k for k, p in COMPARE.items() if re.fullmatch(p, m[1])), float(m[2])


def scope_missing(ask, evidence):
    # Require evidence of the distinction itself, not mere overlap on the topic.
    a, e = ask.lower(), evidence.lower()
    if not re.search(r'\bor\b|versus|rather than|which (?:table|source)', a):
        return False
    if re.search(r'cumulative|across (?:all )?months|single month|monthly (?:\w+ ){0,2}(?:record|transaction|consumption)|per customer|individual (?:\w+ )?customers?', a):
        if not re.search(r'per month|each month|monthly|across months|cumulative|distinct|sum\s*\(\s*consumption', e):
            return True
    if re.search(r'per (?:\w+ )?\w+ or per |each \w+ or (?:each|all)|single record|aggregate across', a):
        if not re.search(r'per |each |group by|distinct|cumulative', e):
            return True
    if re.search(r'unique|distinct|counted once|per (?:record|entity)|individual (?:rows|records)', a):
        if not re.search(r'unique|distinct|count\s*\(|each record|per (?:record|entity)|only once', e):
            return True
    if 'disposition' in a and 'disposition' not in e and 'disp.' not in e:
        return True
    if re.search(r'\b(?:tables?|source|translations?|translated|printed|foreign data|primary record|history)\b', a):
        options = r'translat\w*|printed|foreign|history|primary record|yearmonth|examination|patient table|transactions_\w+'
        if not any(x in e for x in re.findall(options, a)) and not re.search(r'\w+\.\w+', e):
            return True
    if re.search(r'denominator|out of|divided by', a) and not re.search(r'divide|/|denominator|out of', e):
        return True
    return False


def screen(question, evidence, ask, raw):
    source = (question + ' ' + evidence).replace('\x60','')
    numbers = {float(x) for x in re.findall(NUMBER, source)}
    relations = set(comparisons(source.replace("'",'')))
    flags = dict(sql_leak=False, unsupported_fact=False, unsupported_direction=False,
                 unrelated=False, refused=False)
    accepted = []
    normalized = raw.replace('\x60','').strip()
    for part in re.split(r'(?<=[.!?;])\s+|\n+|,\s+(?:but|however)\s+', normalized, flags=re.I):
        if not part or DENY.search(part):
            flags['refused'] = True
            continue
        leak = bool(SQL.search(part) or '\x60'*3 in raw)
        quotes = re.findall(r'(?<!\w)[‘“"\x27]([^’”"\x27]+)[’”"\x27]', part)
        codes = re.findall(r'\b(?:[B-HJ-Z]|[A-Z]{2,})\b|[∞*]', part)
        missing = (any(float(x) not in numbers for x in re.findall(NUMBER, part))
                   or any(x.strip(' .,').lower() not in source.lower() for x in quotes)
                   or any(not re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)', source, re.I) for x in codes)
                   or any(len(x)==1 and not re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)',source) for x in quotes)
                   or scope_missing(ask, evidence))
        reversed_op = any((op,n) not in relations and any(v==n for _,v in relations)
                          for op,n in comparisons(part))
        facts = terms(part)
        linked = any(facts & terms(note) and terms(ask) & terms(note) for note in evidence.split(';'))
        unrelated = not (facts & terms(ask) or linked or
                         (quotes and any(q in evidence for q in quotes) and terms(ask) & terms(evidence)))
        for k, value in zip(('sql_leak','unsupported_fact','unsupported_direction','unrelated'),
                            (leak, missing, reversed_op, unrelated)):
            flags[k] |= value
        if not (leak or missing or reversed_op or unrelated):
            accepted.append(part)
    # An isolated endpoint statement cannot identify a removed threshold.
    if (flags['sql_leak'] or flags['unsupported_direction']) and accepted and all(
            re.search(r'endpoint|boundar', p, re.I) and not re.search(NUMBER,p) for p in accepted):
        accepted = []
    valid = bool(accepted)
    return dict(raw_reply=raw, normalized_reply=normalized, reply=' '.join(accepted) or REFUSAL,
                partial_reply=valid and any(flags.values()), valid_reply=valid, valid=valid,
                leak=flags['sql_leak'], unsupported=flags['unsupported_fact'] or flags['unsupported_direction'],
                **flags)


def simulate(call, question, evidence, ask):
    raw = call([dict(role='system', content=PROTOCOL), dict(role='user', content=(
        f"Original question: {question}\nPrivate definitions: {evidence}\nAnalyst: {ask}"))])
    return dict(question=ask, **screen(question, evidence, ask, raw))
