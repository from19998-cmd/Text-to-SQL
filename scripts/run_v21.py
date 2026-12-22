"""Fixed V2.1 stages. Only dev_set and test_set are read."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from run_experiment import PROJECT_ROOT as ROOT, grade_prediction, validate_pair
from sql_disambig.dataset import resolve_db_path
from sql_disambig.executor import safe_execute
from sql_disambig.baselines import run_self_consistency
from sql_disambig.llm_client import set_request_directory, SJTU_ENDPOINT
from sql_disambig.simulator import screen as old_screen

RESULTS = ROOT / 'results'
MAIN = RESULTS / 'test_qwen38_v2_1'
DEV = RESULTS / 'dev_qwen38_v2_1'
V1 = RESULTS / 'test_qwen38_main'
V2 = RESULTS / 'test_qwen38_v2'
MODEL = 'qwen3.8-27b'
VARIANTS = ['no_clarify', 'no_conservative', 'no_ast_diff']


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def records(path):
    rows = load(path/'records.json')
    assert len(rows) == len({r['question_id'] for r in rows})
    return {r['question_id']: r for r in rows}


def base(split):
    source = V1 if split == 'test' else RESULTS / 'dev_qwen38_v2'
    old = records(source)
    meta = load(source/'meta.json')
    assert meta['model'] == MODEL and meta['split'] == split
    questions = load(ROOT/'data'/'splits'/f'{split}_set.json')
    assert len(questions) == len(old) == (240 if split == 'test' else 30)
    assert set(old) == {q['question_id'] for q in questions}

    def prepare(q):
        row = old[q['question_id']]
        validate_pair(q, row)
        db = resolve_db_path(q['db_id'])
        gold = safe_execute(db, q['SQL'], max_steps=80000)
        assert gold['ok'] and gold['rows']
        a = row['arms']
        for k in ['direct', 'oracle']:
            checked = grade_prediction(db, a[k]['sql'], gold['rows'])
            assert all(checked[x] == a[k][x] for x in ('ex','exec_ok','error'))
        samples = a['sc']['samples']
        assert len(samples) == 4 and samples[0] == a['direct']['sql']
        sc = run_self_consistency(db, '', '', '', '', saved=samples)
        sc.update(grade_prediction(db, sc['sql'], gold['rows']))
        return dict(row, arms=dict(direct=a['direct'], sc=sc, oracle=a['oracle']),
                    text_question=a['text_clarify'].get('agent_question'))
    with ThreadPoolExecutor(3) as workers:
        rows = list(workers.map(prepare, questions))
    print(split, 'SC', sum(r['arms']['sc']['ex'] for r in rows))
    save((MAIN if split=='test' else DEV)/'base.json', rows)

from sql_disambig import v21
from sql_disambig.screen_v21 import screen, simulate
from sql_disambig.llm_client import chat_completion
from sql_disambig.executor import extract_sql
from sql_disambig.baselines import sql_gen_messages
from sql_disambig.cluster_diff import cluster_and_diff_hypotheses


def schemas():
    return load(ROOT/'data/raw/schemas_sqlite.json')


def planned(row, schema):
    return v21.plan(resolve_db_path(row['db_id']),row['arms']['sc'],row['question'],schema)


def offline():
    tables = schemas()
    old = records(V1)
    new = records(V2)
    report = {}
    for split,folder in [('test',MAIN),('dev',DEV)]:
        base(split)
        rows = load(folder/'base.json')
        plans = {str(r['question_id']):planned(r,tables[r['db_id']]) for r in rows}
        save(folder/'plans.json',plans)
        counts = Counter()
        for row in rows:
            sc = row['arms']['sc']
            p = plans[str(row['question_id'])]
            if split=='test':
                assert sc['sql']==new[row['question_id']]['arms']['sc']['sql']
            counts['correct'] += sc['ex']
            group = str(sc['votes']) if max(sc['votes'] or [0])>=3 else 'low'
            counts[group+' eligible'] += 1
            counts[group+' ask'] += p['ask']
            counts['ask'] += p['ask']
            counts['open'] += p['ask'] and 'threshold' in p['risks']
        report[split]=counts
    assert report['test']['correct']==130
    for label,data in [('V1 delivered',old),('V2 raw',new),
                       ('no gate raw',records(RESULTS/'test_v2_ablate_no_equiv_gate'))]:
        c = Counter()
        for row in data.values():
            for d in row['arms']['ours']['dialogue']:
                args = row['question'],row['gold_evidence'],d['question'],d.get('raw_reply',d['reply'])
                c['total']+=1
                c['old']+=old_screen(*args)['valid']
                c['new']+=screen(*args)['valid']
        report[label]=c
    for i in (427,1490):
        row=old[i]
        d=row['arms']['ours']['dialogue'][0]
        assert not screen(row['question'],row['gold_evidence'],d['question'],d['reply'])['valid']
    row = new[775]
    q = row['arms']['sc']['sql']
    edit = v21.join_edit(q,'Blue refers to the skin color.')
    assert edit and v21.authorized(q,edit,'Blue refers to the skin color.')
    db = resolve_db_path(row['db_id'])
    assert grade_prediction(db,edit,safe_execute(db,row['gold_sql'])['rows'])['ex']
    assert not v21.authorized(new[847]['arms']['sc']['sql'],old[847]['arms']['ours']['sql'],
                              old[847]['arms']['ours']['dialogue'][0]['reply'])
    assert screen('abnormal LDH','LDH > 500','What LDH threshold?',
                  'LDH is above 500. I cannot clarify that further.')['partial_reply']
    assert screen('abnormal LDH','LDH > 500','What LDH threshold?',
                  'LDH is below 500.')['unsupported_direction']
    report['regression'] = [427,775,847,1490]
    print(report)
    save(MAIN/'offline_summary.json',report)


def evaluate(row, pool, schema, call, variant, prior):
    a = row['arms']
    sc = a['sc']
    base_sql = sc['sql']
    question = row['question']
    evidence = row['gold_evidence']
    db = resolve_db_path(row['db_id'])
    gold = safe_execute(db,row['gold_sql'],max_steps=80000)
    assert gold['ok']

    def grade(sql,dialogue,reason,**metadata):
        if any(not t['valid_reply'] for t in dialogue):
            assert sql == base_sql
        return dict(grade_prediction(db,sql,gold['rows']),turns=len(dialogue),dialogue=dialogue,
                    stop_reason=reason,**metadata)

    result = {}
    if not variant:
        # V1/dev analyst decisions are frozen. Only the simulator and answer change.
        ask = row['text_question']
        dialogue = []
        text_sql = a['direct']['sql']
        if ask:
            turn = simulate(call,question,evidence,ask)
            dialogue.append(turn)
            text_sql = base_sql
            if turn['valid']:
                ctx = f"Analyst asked: {ask}\nBusiness user replied: {turn['reply']}"
                text_sql = extract_sql(call(sql_gen_messages(schema,question,ctx)))
        result = dict(direct=a['direct'],sc=sc,
                      text_clarify=grade(text_sql,dialogue,'text',agent_question=ask))
    if not pool['ask'] or variant=='no_clarify':
        ours = grade(base_sql,[],'default',ambiguity_types=[],initial_pool=pool)
    elif variant=='no_conservative' and not prior['dialogue'][0]['valid']:
        ours = prior
    else:
        diag = cluster_and_diff_hypotheses(db,pool['sqls'],False,variant!='no_ast_diff',pool['probes'])
        report = diag['ast_diff_report']
        if variant=='no_conservative':
            turn = prior['dialogue'][0]
        else:
            ask = v21.ask_question(call,schema,question,pool,report)
            turn = simulate(call,question,evidence,ask)
        sql,reason = v21.resolve(call,db,schema,question,base_sql,pool,report,turn,variant!='no_conservative')
        ours = grade(sql,[turn],reason,initial_pool=pool,ambiguity_types=diag['ambiguity_types'],
                     ast_diff_report=report)
    result['ours'] = ours
    if not variant:
        result['oracle']=a['oracle']
    return dict(row,arms=result)


def script(name,*args):
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts'/f'{name}.py'),*args],check=True)


def run(split,key,variant=''):
    source = MAIN if split=='test' else DEV
    folder = RESULTS/('test_v2_1_ablate_'+variant) if variant else source
    prior = records(source) if variant else {}
    tables = schemas()
    plans = load(source/'plans.json')
    rows = load(source/'base.json')
    def call(messages):
        return chat_completion(SJTU_ENDPOINT, MODEL, messages, api_key=key)['content']

    def item(row):
        i=row['question_id']
        p=plans[str(i)]
        assert p['sqls']==row['arms']['sc']['samples']
        path=folder/'verified_parts'/f'q_{i}.json'
        prev=prior[i]['arms']['ours'] if variant else None
        if path.exists():
            r=load(path)
            assert r['arms']['ours']['initial_pool']==p and r['question']==row['question']
            return r
        # Identical payloads across ablations use the same cached response.
        set_request_directory(source/'calls'/str(i))
        r=evaluate(row,p,tables[row['db_id']],call,variant,prev)
        save(path,r)
        if p['ask']:
            print(variant,i,r['arms']['ours']['stop_reason'],flush=True)
        return r
    start=time.monotonic()
    resumed=any((folder/'verified_parts').glob('*.json')) or (source/'calls').exists()
    with ThreadPoolExecutor(2) as workers:
        futures=[workers.submit(item,row) for row in rows]
        try:
            data=[f.result() for f in futures]
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    save(folder/'records.json',data)
    if not (folder/'meta.json').exists() or 'revision' not in load(folder/'meta.json'):
        save(folder/'meta.json',dict(model=MODEL,split=split,num_questions=len(data),revision=2,elapsed_scope='cached revalidation' if resumed else 'full stage',
              elapsed_seconds=round(time.monotonic()-start,1),max_turns=int(variant!='no_clarify'),
              arms=list(data[0]['arms']),ablations=dict(no_conservative_update=variant=='no_conservative',
              no_ast_diff=variant=='no_ast_diff'),source=source.name if variant else
              (V1.name if split=='test' else 'dev_qwen38_v2')))
    script('analyze_results',folder/'records.json')
    script('audit_simulator',folder)
    return folder


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['offline','dev','test'])
    stage=parser.parse_args().stage
    if stage=='offline':
        return offline()
    assert load(MAIN/'offline_summary.json')['test']['correct']==130
    key = next((l.split('=',1)[1].strip().strip("'\"") for l in
                (ROOT/'.env').read_text(encoding='utf-8-sig').splitlines()
                if l.startswith('OPENAI_API_KEY=')),None)
    if not key:
        raise RuntimeError('Missing SJTU key')
    if stage=='dev':
        run('dev',key)
        return
    assert len(records(DEV))==30 and (DEV/'audit_summary.json').exists()
    run('test',key)
    variants=[run('test',key,v) for v in VARIANTS]
    script('plot_figures',MAIN,*variants,RESULTS/'shadow_benchmark')


if __name__=='__main__':
    main()
