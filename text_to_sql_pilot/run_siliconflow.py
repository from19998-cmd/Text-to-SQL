"""SiliconFlow Qwen3.5. Default is offline grading. Use --run for paid requests."""
import getpass, os, sys, json, itertools, hashlib
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from stage2 import p, read, save, score, request, ARMS

options={"122b":"Qwen/Qwen3.5-122B-A10B","35b":"Qwen/Qwen3.5-35B-A3B","27b":"Qwen/Qwen3.5-27B"}
size=next((s for s in sys.argv if s in options),"35b")
MODEL=options[size]
URL="https://api.siliconflow.cn/v1/chat/completions"
out=p.ROOT/f"results_qwen35_{size}"
qs=read(p.ROOT/"questions.json")
jobs=list(itertools.product(qs,ARMS))

def payload(job):
    actual,cfg=request(job)
    return dict(model=MODEL,messages=p.prompt_messages(*actual,cfg),temperature=0,
                max_tokens=p.MAX_TOKENS,enable_thinking=False,stream=False)

def fetch(job):
    q,arm=job
    path=out/"parts"/(q["id"]+"_"+arm+".json")
    body=json.dumps(payload(job)).encode()
    digest=hashlib.sha256(body).hexdigest()
    if path.exists():
        r=read(path)
        assert r["input_sha256"]==digest
        return r
    req=Request(URL,data=body,headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    try:
        with urlopen(req,timeout=120) as res: result=json.load(res)
    except HTTPError as e:
        try:
            error=json.loads(e.read())
            print("HTTP",e.code,error.get("code"),str(error.get("message",""))[:180].replace(key,"[hidden]"),flush=True)
        except ValueError:
            print("HTTP",e.code,"non-JSON response",flush=True)
        raise SystemExit(1)
    choice=result["choices"][0]
    r=dict(question=q["id"],condition=arm,response=choice["message"]["content"] or "",
           finish_reason=choice["finish_reason"],usage=result["usage"],
           model=result["model"],input_sha256=digest)
    save(path,r)
    print(q["id"],arm,r["model"],r["finish_reason"],flush=True)
    return r

if __name__=="__main__":
    raw=out/"responses.json"
    if "--run" in sys.argv and not raw.exists():
        (out/"parts").mkdir(exist_ok=True,parents=True)
        key=os.environ.get("SILICONFLOW_API_KEY")
        if not key:
            if not sys.stdin.isatty(): raise SystemExit("Interactive terminal required")
            key=getpass.getpass("SiliconFlow key (hidden): ").strip()
        with urlopen(Request("https://api.siliconflow.cn/v1/models",headers={"Authorization":"Bearer "+key}),timeout=30) as res:
            available=[m["id"] for m in json.load(res)["data"] if "qwen3.5" in m["id"].lower()]
        print("Available Qwen3.5:",available,flush=True)
        if MODEL not in available: raise SystemExit("Model unavailable")
        first=fetch(jobs[0])
        if first["model"]!=MODEL: raise SystemExit("Check model name")
        with ThreadPoolExecutor(3) as pool:
            records=[first]+list(pool.map(fetch,jobs[1:]))
        save(raw,records)
    records=read(raw)
    assert [(r["question"],r["condition"]) for r in records]==[(q["id"],a) for q,a in jobs]
    assert all(r["model"]==MODEL and r["input_sha256"]==hashlib.sha256(json.dumps(payload(j)).encode()).hexdigest() for r,j in zip(records,jobs))
    score(records,qs,out,MODEL,seed=None)
    print({k:sum(r["usage"][k] for r in records) for k in ("prompt_tokens","completion_tokens")})

