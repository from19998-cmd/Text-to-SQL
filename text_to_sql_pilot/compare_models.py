"""Audit the two saved runs and report changes for matched questions."""
from stage2 import ARMS, MODELS, RULES, read, save, p
import hashlib
from pathlib import Path

def audit(size):
    folder=p.ROOT/f"results_{size}_abc"
    summary=read(folder/"summary.json")
    assert summary["model"]==MODELS[size]
    assert summary["rules"]==RULES
    assert (summary["temperature"], summary["seed"], summary["max_tokens"])==(0,42,240)
    for path in (p.DATA,p.ROOT/"questions.json",p.ROOT/"prompts.json",folder/"responses.json"):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==summary["sha256"][path.name],path
    records=read(folder/"responses.json")
    rows=p.grade(records,read(p.ROOT/"questions.json"))
    idx={(r["question"],r["condition"]):r for r in rows}
    assert len(idx)==len(rows)==36
    assert set(idx)=={(q,a) for q in RULES for a in ARMS}
    for a in ARMS:
        for kind in ("basic","kpi","all"):
            subset=[r for r in rows if r["condition"]==a and kind in (r["kind"],"all")]
            g=summary["groups"][a][kind]
            assert g["robust_correct"]==sum(all(r[w]=="correct" for w in p.WORLDS) for r in subset)
            assert g["base_correct"]==sum(r["base"]=="correct" for r in subset)
            assert g["executable"]==sum(all(r[w]!="error" for w in p.WORLDS) for r in subset)
    return idx,summary

def compare():
    before,s7=audit("7b")
    after,s14=audit("14b")
    result={}
    for a in ARMS:
        deltas={}
        for q in RULES:
            old,new=before[q,a],after[q,a]
            label=("gained" if new["robust"] else "lost") if old["robust"]!=new["robust"] else ("both_correct" if new["robust"] else "both_failed")
            deltas.setdefault(label,[]).append(q)
        result[a]=deltas
        print(a,deltas)
        for s in (s7,s14):
            print(s["model"],[(g["total"],g["base_correct"],g["robust_correct"],g["executable"],g["truncated"]) for g in s["groups"][a].values()])
    for q in RULES:
        print(q,*["".join({"error":"E","wrong_result":"x","correct":"+"}[idx[q,a][w]] for w in p.WORLDS) for a in ARMS for idx in (before,after)])
    save(p.ROOT/"results_14b_abc"/"paired_vs_7b.json",result)

if __name__=="__main__":
    compare()
