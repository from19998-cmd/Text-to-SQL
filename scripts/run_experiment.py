"""[Member E] Batch experiment & ablation runner with per-question checkpointing.

Examples:
  # Cloud API (SiliconFlow Qwen3.5-35B-A3B):
  $env:SILICONFLOW_API_KEY="sk-..."
  python scripts/run_experiment.py --split dev --endpoint https://api.siliconflow.cn/v1/chat/completions --model Qwen/Qwen3.5-35B-A3B --run-name dev_qwen35

  # Ablation run (disable AST counterfactual mutator):
  python scripts/run_experiment.py --split dev --arms ours --no-mutator --run-name ablate_no_mutator

  # Shadow sub-DB trial speedup test:
  python scripts/run_experiment.py --split dev --arms ours --use-shadow-db --run-name shadow_db_test
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from urllib.request import urlopen
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sql_disambig.baselines import (  # noqa: E402
    run_direct,
    run_oracle,
    run_self_consistency,
    run_text_only_clarify,
)
from sql_disambig.clarify_agent import run_ours_disambig  # noqa: E402
from sql_disambig.dataset import resolve_db_path  # noqa: E402
from sql_disambig.executor import bird_ex_match, safe_execute  # noqa: E402
from sql_disambig.llm_client import resolve_api_key  # noqa: E402
from sql_disambig.shadow_db import build_shadow_sqlite  # noqa: E402

ALL_ARMS = ("direct", "sc", "text_clarify", "ours", "oracle")


@contextmanager
def local_server(out_dir):
    runtime = PROJECT_ROOT / "text_to_sql_pilot/.runtime"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(runtime / "bin/llama-server.exe"), "-m", "model.gguf",
               "-ngl", "99", "-np", "2", "-c", "20480", "--port", str(port),
               "-fa", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256",
               "--host", "127.0.0.1", "-a", "Qwen2.5-Coder-7B-Instruct-Q4_K_M"]
    with (out_dir / "server.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local server exited. Check {out_dir / 'server.log'}")
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Local model startup timed out")
            yield base + "/v1/chat/completions"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def grade_prediction(db_path: Path, sql: str, gold_rows: list[tuple[Any, ...]]) -> dict[str, Any]:
    res = safe_execute(db_path, sql, max_steps=60000)
    if not res["ok"]:
        return {"sql": sql, "exec_ok": False, "error": res["error"], "ex": 0, "preview": []}
    matched = bird_ex_match(res["rows"], gold_rows)
    preview = [tuple(round(c, 4) if isinstance(c, float) else c for c in r) for r in res["rows"][:3]]
    return {"sql": sql, "exec_ok": True, "error": None, "ex": int(matched), "preview": preview}


def evaluate_item(
    item: dict[str, Any],
    schema: str,
    arms: list[str],
    args: argparse.Namespace,
    api_key: str | None,
) -> dict[str, Any]:
    db_id = item["db_id"]
    db_path = resolve_db_path(db_id)
    gold_exec = safe_execute(db_path, item["SQL"], max_steps=80000)
    if not gold_exec["ok"] or not gold_exec["rows"]:
        raise RuntimeError(f"Invalid gold result for {item['question_id']}: {gold_exec['error']}")
    gold_rows = gold_exec["rows"]

    rec: dict[str, Any] = {
        "question_id": item["question_id"],
        "db_id": db_id,
        "difficulty": item.get("difficulty", ""),
        "question": item["question"],
        "gold_evidence": item["evidence"],
        "gold_sql": item["SQL"],
        "arms": {},
    }

    shadow_conn = None
    shadow_stats = None
    try:
        if args.use_shadow_db and "ours" in arms:
            shadow_conn, shadow_stats = build_shadow_sqlite(db_path, max_rows_per_table=args.shadow_rows)

        for arm in arms:
            if arm == "direct":
                out = run_direct(schema, item["question"], args.endpoint, args.model, api_key)
            elif arm == "oracle":
                out = run_oracle(schema, item["question"], item["evidence"], args.endpoint, args.model, api_key)
            elif arm == "sc":
                out = run_self_consistency(db_path, schema, item["question"], args.endpoint, args.model, k=4,
                                           api_key=api_key, first_sql=rec["arms"].get("direct", {}).get("sql"))
            elif arm == "text_clarify":
                out = run_text_only_clarify(schema, item["question"], item["evidence"], args.endpoint, args.model, api_key)
            elif arm == "ours":
                out = run_ours_disambig(
                    db_path=db_path,
                    schema=schema,
                    question=item["question"],
                    gold_evidence=item["evidence"],
                    endpoint=args.endpoint,
                    model=args.model,
                    api_key=api_key,
                    trial_db=shadow_conn if shadow_conn is not None else db_path,
                    enable_mutator=not args.no_mutator,
                    enable_equiv_gate=not args.no_equiv_gate,
                    enable_ast_diff=not args.no_ast_diff,
                    max_turns=args.max_turns,
                    initial_pool=args.pools.get(item["question_id"]),
                )
                if shadow_stats is not None:
                    out["shadow_db_stats"] = shadow_stats
            else:
                raise ValueError(f"Unknown arm: {arm}")

            graded = grade_prediction(db_path, out["sql"], gold_rows)
            rec["arms"][arm] = {**out, **graded}
    finally:
        if shadow_conn is not None:
            shadow_conn.close()

    scores_str = " ".join(f"{a}={rec['arms'][a]['ex']}(t={rec['arms'][a]['turns']})" for a in arms)
    print(f"[Q{item['question_id']:>4} | {db_id:<23}] {scores_str}", flush=True)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "custom"], default="dev")
    parser.add_argument("--split-file", type=Path, help="Custom split JSON path when --split=custom")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of questions to run")
    parser.add_argument("--arms", default="direct,sc,text_clarify,ours,oracle", help="Comma-separated arms")
    parser.add_argument("--endpoint", default="https://api.siliconflow.cn/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=1)
    parser.add_argument("--no-mutator", action="store_true", help="Ablation: disable AST counterfactual mutator")
    parser.add_argument("--no-equiv-gate", action="store_true", help="Ablation: disable 0-turn equivalence gate")
    parser.add_argument("--no-ast-diff", action="store_true", help="Ablation: disable sqlglot AST diff summary")
    parser.add_argument("--use-shadow-db", action="store_true", help="Run candidate trials on in-memory sampled shadow DB")
    parser.add_argument("--shadow-rows", type=int, default=1500)
    parser.add_argument("--run-name", default="dev_run")
    parser.add_argument("--local-7b", action="store_true", help="Manage a local GPU llama-server")
    parser.add_argument("--reuse-hypotheses-from", type=Path, help="Paired run directory with initial pools")
    args = parser.parse_args()
    if args.local_7b:
        args.model = "Qwen2.5-Coder-7B-Instruct-Q4_K_M"
        args.workers = min(args.workers, 2)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            parser.error(f"Unknown arm '{a}'. Valid choices: {ALL_ARMS}")

    if "direct" in arms and "sc" in arms and arms.index("sc") < arms.index("direct"):
        arms.remove("direct")
        arms.insert(0, "direct")
    schema_path = PROJECT_ROOT / "data/raw/schemas_sqlite.json"
    if not schema_path.exists():
        schema_path = PROJECT_ROOT / "disambig_poc/data/schemas_sqlite.json"
    schemas = json.loads(schema_path.read_bytes())
    if args.split == "custom":
        if not args.split_file:
            parser.error("--split-file is required when --split=custom")
        questions = json.loads(args.split_file.read_text(encoding="utf-8"))
    else:
        split_path = PROJECT_ROOT / "data" / "splits" / f"{args.split}_set.json"
        if not split_path.exists():
            parser.error(f"Split file not found: {split_path}. Run `python scripts/download_bird_minidev.py` first.")
        questions = json.loads(split_path.read_text(encoding="utf-8"))

    if args.limit > 0:
        questions = questions[: args.limit]

    args.pools = {}
    if args.reuse_hypotheses_from:
        source = args.reuse_hypotheses_from
        meta = json.loads((source / "meta.json").read_bytes())
        if (meta["split"] != args.split or meta["model"] != args.model
                or meta["ablations"]["no_mutator"] != args.no_mutator or "ours" not in arms):
            parser.error("Pool reuse requires matching split, model, mutator and the ours arm")
        prior = {r["question_id"]: r for r in json.loads((source / "records.json").read_bytes())}
        for q in questions:
            r = prior.get(q["question_id"])
            if not r or r["db_id"] != q["db_id"] or r["question"] != q["question"]:
                parser.error(f"Unpaired question {q['question_id']}")
            pool = r["arms"].get("ours", {}).get("initial_pool")
            if not pool or not pool.get("sqls") or "probes" not in pool:
                parser.error(f"Missing candidate pool for {q['question_id']}")
            args.pools[q["question_id"]] = pool
    api_key = None if args.local_7b else resolve_api_key()
    out_dir = PROJECT_ROOT / "results" / args.run_name
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    config = dict(model=args.model, split=args.split, arms=arms, turns=args.max_turns,
                  mutator=not args.no_mutator, equiv=not args.no_equiv_gate, diff=not args.no_ast_diff,
                  shadow=args.use_shadow_db, rows=args.shadow_rows, reuse=str(args.reuse_hypotheses_from),
                  local=args.local_7b, ids=[q["question_id"] for q in questions])
    config_file = out_dir / "config.json"
    if config_file.exists() and json.loads(config_file.read_bytes()) != config:
        parser.error("Run configuration changed. Choose a new --run-name.")
    if not config_file.exists() and any(parts_dir.glob("q_*.json")):
        parser.error("Legacy checkpoints. Choose a new --run-name.")
    config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

    def run_cached(q: dict[str, Any]) -> dict[str, Any]:
        pfile = parts_dir / f"q_{q['question_id']}.json"
        if pfile.exists():
            rec = json.loads(pfile.read_bytes())
            if (rec["question"] != q["question"] or rec["db_id"] != q["db_id"]
                    or rec["gold_sql"] != q["SQL"] or rec["gold_evidence"] != q["evidence"]):
                raise ValueError(f"Stale checkpoint: {pfile}")
            if args.pools and rec["arms"]["ours"]["initial_pool"] != args.pools[q["question_id"]]:
                raise ValueError(f"Candidate pool changed: {pfile}")
            return rec
        rec = evaluate_item(q, schemas[q["db_id"]], arms, args, api_key)
        temp = pfile.with_suffix(".tmp")
        temp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(pfile)
        return rec

    t0 = time.perf_counter()
    cached = all((parts_dir / f"q_{q['question_id']}.json").is_file() for q in questions)
    server = local_server(out_dir) if args.local_7b and not cached else nullcontext(args.endpoint)
    with server as endpoint:
        args.endpoint = endpoint
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(run_cached, questions))
    elapsed = round(time.perf_counter() - t0, 1)

    if cached and (out_dir / "meta.json").exists() and (out_dir / "records.json").exists():
        if records == json.loads((out_dir / "records.json").read_bytes()):
            print(f"Verified {len(records)} cached records in {out_dir}")
            return
    (out_dir / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "run_name": args.run_name,
        "split": args.split,
        "num_questions": len(records),
        "model": args.model,
        "reuse_hypotheses_from": args.reuse_hypotheses_from.name if args.reuse_hypotheses_from else None,
        "arms": arms,
        "ablations": {
            "no_mutator": args.no_mutator,
            "no_equiv_gate": args.no_equiv_gate,
            "no_ast_diff": args.no_ast_diff,
            "use_shadow_db": args.use_shadow_db,
        },
        "max_turns": args.max_turns,
        "elapsed_seconds": elapsed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} records to {out_dir / 'records.json'} ({elapsed}s).")


if __name__ == "__main__":
    main()
