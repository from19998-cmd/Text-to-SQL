"""Paired checks and tables. Never read a holdout split."""
from compare_v2 import paired
from run_v21 import MAIN, DEV, V1, V2, VARIANTS, RESULTS, records, load


def validate(rows, v1, variants):
    for i, row in rows.items():
        a = row['arms']
        sc, ours = a['sc'], a['ours']
        for other in [v1, *variants.values()]:
            assert all(row[k] == other[i][k] for k in ('question','db_id','gold_sql','gold_evidence'))
        for k in ('direct','oracle'):
            assert a[k] == v1[i]['arms'][k]
        assert sc['samples'] == v1[i]['arms']['sc']['samples'] == ours['initial_pool']['sqls']
        assert bool(ours['turns']) == ours['initial_pool']['ask']
        for k, group in variants.items():
            alt = group[i]['arms']['ours']
            assert alt['initial_pool'] == ours['initial_pool']
            if k=='no_clarify':
                assert alt['turns']==0 and alt['sql']==sc['sql'] and alt['ex']==sc['ex']
            else:
                assert alt['turns']==ours['turns']
                if k=='no_conservative':
                    assert alt['dialogue']==ours['dialogue']
        for result in [ours,a['text_clarify'],*(x[i]['arms']['ours'] for x in variants.values())]:
            if any(not d['valid_reply'] for d in result['dialogue']):
                assert result['sql']==sc['sql']
        if not ours['turns']:
            assert ours['sql']==sc['sql']


def report():
    v1,v2,v21 = map(records,(V1,V2,MAIN))
    variants = {k:records(RESULTS/('test_v2_1_ablate_'+k)) for k in VARIANTS}
    assert len(v21)==240 and all(g.keys()==v21.keys() for g in [v1,v2,*variants.values()])
    validate(v21,v1,variants)
    off=load(MAIN/'offline_summary.json')
    groups={}
    for version,rows in [('V1',v1),('V2',v2),('V2.1',v21)]:
        for arm in next(iter(rows.values()))['arms']:
            groups[version+' '+arm]={i:r['arms'][arm] for i,r in rows.items()}
    for k,g in variants.items():
        groups[k]={i:r['arms']['ours'] for i,r in g.items()}
    ours=groups['V2.1 ours']
    direct,sc=groups['V2.1 direct'],groups['V2.1 sc']
    score=sum(x['ex'] for x in ours.values())
    asks=sum(x['turns'] for x in ours.values())
    recommendation=('未超过 SC，结束本轮迭代，暂不盲测' if score<=130 else
                    '未超过 V1 完整方法，建议保留结果并暂缓盲测' if score<=134 else
                    '超过 V1 完整方法，可考虑冻结后独立验证' if score<=138 else
                    '超过历史最高 138 题，建议优先冻结后独立验证')
    lines=['# V1、V2 与 V2.1 同题配对诊断','',
           f'V2.1 答对 {score}/240（{score/240:.2%}），追问 {asks} 题（{asks/240:.2%}）。{recommendation}。本轮未读取或启动 226 题盲测。',
           '', '本组题目参与过错误分析和规则设计，结果仅作同题诊断。交大 qwen3.8-27b，关闭思考，最多 4096 token。原库最多取 2000 行，按去重结果集判分。跨版本变化同时涉及采样、门控、审核与更新，不能归因于单一模块。',
           '', '## 零请求预演','',
           '复判 Direct 和 Oracle，现存 960 条自然样本按出现次数投票，探针零票。回归检查验证 775 可改肤色外键、847 不可额外过滤空值、427 和 1490 在缺少区分依据时拒答。','',
           '| 票型 | 题数 | 追问 |','|---|---:|---:|']
    for k,label in [('low','最高票≤2（含全空或全错）'),('[3]','三票且其余无有效结果'),('[3, 1]','3 比 1'),('[4]','4 比 0')]:
        lines.append(f"| {label} | {off['test'][k+' eligible']} | {off['test'][k+' ask']} |")
    lines += ['', '| Ours 历史输入 | 轮数 | V2 通过率 | V2.1 通过率 |','|---|---:|---:|---:|']
    for key in ('V1 delivered','V2 raw','no gate raw'):
        d=off[key]
        lines.append(f"| {key} | {d['total']} | {d['old']} ({d['old']/d['total']:.2%}) | {d['new']} ({d['new']/d['total']:.2%}) |")
    lines += ['', 'V1 只存交付回复，V2 和关等价门用拦截前原文。关门组与主组有重叠。通过率不代表事实准确率。','',
              '## 主实验与同池消融','',
              '配对列均以列头基线为起点，SC 为修复计票后的纯净 130 题版本。W→R 表示修对，R→W 表示改错。双侧精确 McNemar 检验仅使用不一致题，无差异记 1。报告原始 p 值，未做多重校正，题目共享数据库。','',
              '| 组别 | 正确 | EX | 追问题数 | 追问率 | Direct W→R | R→W | p | SC W→R | R→W | p |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,g in groups.items():
        n=sum(x['ex'] for x in g.values())
        t=sum(x['turns']>0 for x in g.values())
        lines.append(f'| {k} | {n} | {n/240:.2%} | {t} | {t/240:.2%} | {paired(g,direct)} | {paired(g,sc)} |')
    lines += ['', '| V2.1 Ours 相对 | 修对 | 改错 | p |','|---|---:|---:|---:|']
    for k in ['V1 ours','V2 ours',*variants]:
        lines.append(f'| {k} | {paired(ours,groups[k])} |')
    lines += ['', 'Text Clarify 沿用原文本分析师的提问决定，零轮复用 Direct，有问题时重新模拟和裁决。两个交互组无有效回复均回退纯净 SC。关追问直接使用 SC，关护栏复用对话，关差分保留同一门控、候选与接地信息，仅移除差异摘要。相同请求共享缓存。','',
              '## 审核漏斗','',
              '| 阶段与组别 | 追问 | 全拒答 | 全拦截 | 有效 | 有效率 | 部分保留 | SQL | 事实 | 方向 | 相关性 | 相对 SC 改写 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,data in [('开发集',records(DEV)),('诊断集',v21),*variants.items()]:
        for arm in ('text_clarify','ours'):
            if arm not in next(iter(data.values()))['arms']:
                continue
            pairs=[(r['arms'][arm],r['arms'].get('sc',sc.get(i))) for i,r in data.items() if r['arms'][arm]['turns']]
            ds=[x['dialogue'][0] for x,_ in pairs]
            valid=sum(d['valid'] for d in ds)
            refused=sum(d['refused'] and not d['valid'] for d in ds)
            counts=[sum(d[k] for d in ds) for k in ('partial_reply','sql_leak','unsupported_fact','unsupported_direction','unrelated')]
            edits=sum(x['sql']!=s['sql'] for x,s in pairs)
            values=[name+' '+arm,len(ds),refused,len(ds)-refused-valid,valid,
                    f'{valid/len(ds):.2%}' if ds else '—',*counts,edits]
            lines.append('| '+' | '.join(map(str,values))+' |')
    lines += ['', '全拒答优先计入含拒答且未保留任何内容的轮次。其余无效回复计为全拦截。各层触发可重叠，含部分保留。改写只计已追问题。','',
              '## 分库 EX（正确数与比例）','']
    labels=['V1 ours','V2 ours','V2.1 direct','V2.1 sc','V2.1 text_clarify','V2.1 ours','V2.1 oracle']
    lines+=['| 数据库 | N | '+' | '.join(labels)+' |','|---|---:|'+'---:|'*len(labels)]
    for db in sorted({r['db_id'] for r in v21.values()}):
        ids=[i for i,r in v21.items() if r['db_id']==db]
        vals=[sum(groups[k][i]['ex'] for i in ids) for k in labels]
        lines.append(f'| {db} | {len(ids)} | '+' | '.join(f'{n} ({n/len(ids):.1%})' for n in vals)+' |')
    lines += ['', '## 个案与配对差异','', '| 题号 | SC | V1 | V2 | V2.1 | 轮次 | 决策 |','|---:|---:|---:|---:|---:|---:|---|']
    for i,x in ours.items():
        if x['ex']!=sc[i]['ex'] or i in (427,775,847,1155,1242,1490):
            lines.append(f"| {i} | {sc[i]['ex']} | {groups['V1 ours'][i]['ex']} | {groups['V2 ours'][i]['ex']} | {x['ex']} | {x['turns']} | {x['stop_reason']} |")
    path=MAIN/'COMPARISON_V1_V2_V21.md'
    marker='## 本轮复核与限制'
    if path.exists():
        previous,sep,notes=path.read_text(encoding='utf8').partition(marker)
        if sep and previous.strip()=='\n'.join(lines).strip():
            lines.extend(['',marker+notes.rstrip()])
    path.write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__=='__main__':
    report()
