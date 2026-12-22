"""Pure SC, deferred column lookup and one evidence-authorized change."""
import re
import sqlite3
from contextlib import closing
import sqlglot
from sqlglot import exp
from .baselines import sql_gen_messages
from .cluster_diff import cluster_and_diff_hypotheses, extract_ast_features
from .conservative import risk, supported_edit
from .executor import extract_sql, safe_execute, is_empty_or_null_result, result_signature
from .screen_v21 import comparisons

THRESHOLD = re.compile(r'\b(abnormal|normal|elevated|borderline|underage|high risk|overdue|'
                       r'delinquent|anemia|hypertension|obese|exceeded the normal range)\b', re.I)


def parse(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None


def risks(sc, question, schema):
    reasons = []
    if THRESHOLD.search(question):
        reasons.append('threshold')
    if re.search(r'\b(severe|mild|moderate degree|positive degree|negative result)\b', question, re.I):
        reasons.append('category')
    if risk(sc['sql'], question, schema) == 'implicit_code':
        reasons.append('implicit_code')
    if sc['votes'] == [3, 1]:
        features = [extract_ast_features(s) for s in sc['samples']]
        for f in features:
            f['columns'] = {c.split('.')[-1] for c in f['columns']}
            f['agg_formulas'] = {re.sub(r'\b[a-z_]\w*\.', '', q) for q in f['agg_formulas']}
        for field in ('columns','agg_formulas'):
            if any(f[field] != features[0][field] for f in features[1:]):
                if field == 'columns' and any(re.search(r'(?:colou?r|_id|id)$', c)
                        for f in features for c in f[field] ^ features[0][field]):
                    reasons.append('attribute')
                if field == 'agg_formulas' and re.search(r'percent|ratio|difference|monthly|annual|average', question, re.I):
                    reasons.append('formula')
    return sorted(set(reasons))


def profile(db, sc, question):
    """Only inspect referenced predicates or divergent foreign keys, never the entire DB."""
    tree = parse(sc['sql'])
    if tree is None:
        return '', []
    aliases = {t.alias_or_name.lower(): t.name for t in tree.find_all(exp.Table)}
    fields, lines, variants = [], [], []
    def quote(name):
        return '"' + name.replace('"','""') + '"'
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)) as conn:
        for pred in tree.find_all(exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In, exp.Between):
            col = pred.this
            lit = pred.expression if not isinstance(pred, exp.In) else next(iter(pred.expressions), None)
            if not isinstance(col, exp.Column) or not isinstance(lit, exp.Literal):
                continue
            if re.search(r'(?<!\w)'+re.escape(lit.this)+r'(?!\w)',question):
                continue
            fields.append((pred,col,lit))
        for pred,col,lit in fields:
            table = aliases.get(col.table.lower()) or (next(iter(aliases.values())) if len(aliases)==1 else None)
            if not table or len(lines)>=3:
                continue
            name = quote(col.name)
            try:
                if col.name.lower() not in {r[1].lower() for r in conn.execute(f'pragma table_info({quote(table)})')}:
                    continue
                # Numeric distributions are not definitions.
                values = [r[0] for r in conn.execute(
                    f'SELECT DISTINCT {name} FROM {quote(table)} WHERE {name} IS NOT NULL LIMIT 11')]
            except sqlite3.Error:
                continue
            if len(values)>10:
                if not lit.is_string or len(lit.this)>2:
                    continue
                values = [r[0] for r in conn.execute(
                    f"SELECT DISTINCT {name} FROM {quote(table)} WHERE length({name})<=2 "
                    f"AND {name} NOT GLOB '*[0-9]*' LIMIT 10")]
            values = [x for x in values if len(str(x))<=45]
            if values:
                lines.append(f'{table}.{col.name} observed values: {values}')
            for value in values:
                if str(value)==lit.this or len(variants)>=2 or not isinstance(pred, (exp.EQ,exp.In)):
                    continue
                candidate = tree.copy()
                pos = list(tree.find_all(exp.Literal)).index(lit)
                list(candidate.find_all(exp.Literal))[pos].replace(exp.convert(value))
                variants.append(candidate.sql('sqlite'))
        for join in tree.find_all(exp.Join):
            for c in join.find_all(exp.Column):
                if len(lines)>=3 or not re.search(r'_.+_id$', c.name, re.I):
                    continue
                table = aliases.get(c.table.lower())
                if table:
                    suffix = c.name.split('_',1)[1].lower()
                    alt = [r[1] for r in conn.execute(f'pragma table_info({quote(table)})')
                           if r[1].lower().endswith(suffix)]
                    if len(alt)>1:
                        lines.append(f'{table} alternative keys: {alt[:10]}')
    return '\n'.join(lines), variants


def plan(db, sc, question, schema):
    flags = risks(sc,question,schema)
    votes = sc['votes']
    weak = max(votes or [0]) <= 2
    active = weak or (bool(flags) and votes in ([4],[3,1]))
    context, probes = profile(db,sc,question) if active else ('',[])
    if votes == [4] and active:
        # For a guessed numeric bound, test inclusive vs exclusive locally.
        tree = parse(sc['sql'])
        if tree and 'threshold' in flags:
            for pred in tree.find_all(exp.GT,exp.GTE,exp.LT,exp.LTE):
                if isinstance(pred.expression,exp.Literal) and pred.expression.this not in question:
                    flip = {exp.GT:exp.GTE,exp.GTE:exp.GT,exp.LT:exp.LTE,exp.LTE:exp.LT}
                    pred.replace(flip[type(pred)](this=pred.this.copy(),expression=pred.expression.copy()))
                    probes.insert(0,tree.sql('sqlite'))
                    break
        probes = probes[:2]
        sig = result_signature(safe_execute(db,sc['sql'])['rows'])
        active = any(r['ok'] and not is_empty_or_null_result(r['rows']) and result_signature(r['rows'])!=sig
                     for r in (safe_execute(db,p) for p in probes))
    return dict(sqls=sc['samples'], probes=probes, context=context, risks=flags, ask=active)


def ask_question(call, schema, question, pool, report):
    if 'threshold' in pool['risks']:
        prompt = (f"Original question: {question}\nAsk one short open-ended question about the undefined "
                  "business or medical metric. Request its complete definition, cutoff or both bounds and "
                  "whether endpoints are included. No numbers, examples, guesses, options or SQL.")
    else:
        prompt = (f"Schema: {schema}\nQuestion: {question}\nObserved options: {pool['context']}\n"
                  f"Disagreement: {report}\nRisks: {pool['risks']}\nAsk one concise business question "
                  "about the highest-impact uncertainty. For competing fields, foreign keys or codes use "
                  "brief verified alternatives and allow another answer. Do not assume the meaning of codes. "
                  "Prioritize category definitions over formatting. No SQL or explanation.")
    ask = call([dict(role='user', content=prompt)])
    if 'threshold' in pool['risks'] and (re.search(r'\d|either|versus|e\.g\.', ask, re.I) or '?' not in ask):
        ask = 'What is the complete definition of the requested level, including any bounds and whether they are inclusive?'
    return ask


def join_edit(base, reply):
    """Change only a parallel attribute key explicitly named in the reply."""
    tree = parse(base)
    if not tree:
        return None
    for join in tree.find_all(exp.Join):
        for c in join.find_all(exp.Column):
            match = re.fullmatch(r'(\w+?)_(\w+)_id',c.name)
            if not match:
                continue
            attribute = match[2].replace('colour','color')
            for word in re.findall(r'\b([a-z]+)\s+'+re.escape(attribute)+r'\b',reply.lower().replace('colour','color')):
                if (word not in ('the','a','its','their','of',match[1].lower())
                        and not re.search(r'\b(?:not|except|excluding|rather than)\s+(?:the\s+)?'+word+r'\b',reply,re.I)):
                    c.set('this',exp.to_identifier(word+'_'+match[2]+'_id'))
                    return tree.sql('sqlite')


def authorized(base, proposed, reply):
    a,b = parse(base),parse(proposed)
    if not a or not b or a==b:
        return False
    if any(not x.this.strip() and x not in list(a.find_all(exp.Literal))
           for x in b.find_all(exp.Literal)):
        return False
    if list(a.find_all(exp.Join)) != list(b.find_all(exp.Join)):
        key = join_edit(base,reply)
        return bool(key and parse(key)==b)
    # Compare the new operator with the direction explicitly stated in the answer.
    relations = set(comparisons(reply))
    for op,number in set(comparisons(proposed))-set(comparisons(base)):
        if any(n==number for _,n in relations) and (op,number) not in relations:
            return False
    if supported_edit(base,proposed,reply):
        return True
    if re.search(r'\b(unique|distinct|only once|without duplicates)\b',reply,re.I):
        for node in b.find_all(exp.Distinct):
            if node.args.get('on'):
                continue
            if isinstance(node.parent, exp.Select):
                node.parent.set('distinct',None)
            elif isinstance(node.parent,exp.Count) and len(node.expressions)==1:
                node.replace(node.expressions[0].copy())
            return a==b
    return False


def resolve(call, db, schema, question, base, pool, report, turn, guarded=True):
    if not turn['valid_reply']:
        return base,'refusal'
    reply = turn['reply']
    def usable(q):
        r = safe_execute(db,q,max_steps=60000)
        return r['ok'] and not is_empty_or_null_result(r['rows'])
    if guarded:
        key = join_edit(base,reply)
        if key and usable(key):
            return key,'attribute_key'
        matches = {q for q in pool['sqls']+pool['probes'] if authorized(base,q,reply) and usable(q)}
        if len(matches)==1:
            return matches.pop(),'candidate'
    context = (f"Default SQL: {base}\n{pool['context']}\n{report}\nAnalyst: {turn['question']}\n"
               f"Clarification: {reply}\nUse the clarified definition. "
               "Modify only what this authorizes. Preserve aliases, unrelated predicates, ordering, "
               "limits and null handling. Retain the exact original SQL if already correct.")
    sql = extract_sql(call(sql_gen_messages(schema,question,context)))
    if guarded and not authorized(base,sql,reply):
        return base,'unchanged_or_unauthorized'
    return (sql,'revised') if usable(sql) else (base,'execution_fallback')
