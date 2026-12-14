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
import sys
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
from sql_disambig.dataset import load_questions_and_schemas, resolve_db_path  # noqa: E402
from sql_disambig.executor import bird_ex_match, safe_execute  # noqa: E402
from sql_disambig.llm_client import resolve_api_key  # noqa: E402
from sql_disambig.shadow_db import build_shadow_sqlite  # noqa: E402

ALL_ARMS = ("direct", "sc", "text_clarify", "ours", "oracle")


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
                out = run_self_consistency(db_path, schema, item["question"], args.endpoint, args.model, k=4, api_key=api_key)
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
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            parser.error(f"Unknown arm '{a}'. Valid choices: {ALL_ARMS}")

    _, schemas = load_questions_and_schemas()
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

    api_key = resolve_api_key()
    out_dir = PROJECT_ROOT / "results" / args.run_name
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    def run_cached(q: dict[str, Any]) -> dict[str, Any]:
        pfile = parts_dir / f"q_{q['question_id']}.json"
        if pfile.exists():
            return json.loads(pfile.read_text(encoding="utf-8"))
        rec = evaluate_item(q, schemas[q["db_id"]], arms, args, api_key)
        pfile.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_cached, questions))
    elapsed = round(time.perf_counter() - t0, 1)

    (out_dir / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "run_name": args.run_name,
        "split": args.split,
        "num_questions": len(records),
        "model": args.model,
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
