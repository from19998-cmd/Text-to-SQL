"""Three-arm 7B or 14B pilot. Regrade saved responses by default."""
import argparse, csv, hashlib, itertools, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pilot as p

MODEL = "Qwen2.5-Coder-7B-Instruct-Q4_K_M"
MODELS = {"7b": MODEL, "14b": "Qwen2.5-Coder-14B-Instruct-Q4_K_M"}
ARMS = (*p.CONDITIONS, "relevant")
# One-based glossary positions, preserving original order and dependencies.
RULES = {"S01": [], "S02": [], "S03": [], "S04": [],
         "K01": [1], "K02": [2], "K03": [2], "K04": [2,3],
         "K05": [2,4], "K06": [5], "K07": [6], "K08": [7]}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def request(job):
    q, arm = job
    conf = read(p.ROOT/"prompts.json")
    if arm == "relevant":
        conf["policies"] = [conf["policies"][i-1] for i in RULES[q["id"]]]
        arm = p.CONDITIONS[bool(conf["policies"])]
    return (q, arm), conf

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--size", choices=MODELS, default="7b")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8091/v1/chat/completions")
    args = parser.parse_args()
    model = MODELS[args.size]
    out = args.output or p.ROOT/f"results_{args.size}_abc"
    out.mkdir(exist_ok=True, parents=True)
    questions = read(p.ROOT/"questions.json")
    assert {q["id"] for q in questions} == set(RULES)
    jobs = list(itertools.product(questions, ARMS))
    raw = out/"responses.json"
    def run(job):
        actual, config = request(job)
        record = p.generate(actual, args.endpoint, config, model)
        record["condition"] = job[1]
        return record
    if (out/"summary.json").exists() and read(out/"summary.json")["model"] != model:
        parser.error("Saved model and --size differ.")
    if args.run:
        if raw.exists():
            parser.error("Choose a new --output to preserve saved responses.")
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run, jobs))
        save(raw, records)
    records = read(raw)
    assert sorted((r["question"],r["condition"]) for r in records) == sorted((q["id"],a) for q,a in jobs)
    score(records, questions, out, model)

def score(records, questions, out, model, seed=42):
    raw = out/"responses.json"
    rows = p.grade(records,questions)
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"groups": {}, "paired": {}, "model": model, "rules":RULES,
               "requests":len(records),"scores":len(rows)*len(p.WORLDS),
               "temperature":0,"seed":seed,"max_tokens":p.MAX_TOKENS,
               "sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                          [p.DATA,p.ROOT/"questions.json",p.ROOT/"prompts.json",raw]}}
    for pair in itertools.combinations(ARMS,2):
        s = p.summarize(rows,pair)
        summary["groups"].update(s["groups"])
        summary["paired"][" -> ".join(pair)] = s["paired_robust_outcomes"]
    for arm, groups in summary["groups"].items():
        for kind, group in groups.items():
            group["executable"] = group["total"]-group["execution_errors"]
            group["hidden_error_rate"] = (group["base_correct_but_edge_failure"]/group["base_correct"]
                                           if group["base_correct"] else None)
            group["truncated"] = [r["question"] for r in rows if r["condition"]==arm
                                  and kind in ("all",r["kind"]) and r["finish_reason"]=="length"]
        print(arm,groups["kpi"])
    save(out/"summary.json",summary)

if __name__ == "__main__":
    main()
