"""End-to-end empirical verification of Execution-Guided Active Disambiguation on BIRD Mini-Dev.

Compares 5 paired conditions across real BIRD Mini-Dev SQLite databases:
1. direct_no_evidence   : 0-turn lower bound (Schema + Question only)
2. self_consistency_k4  : 0-turn majority execution-cluster voting (K=4 samples, no interaction)
3. text_only_clarify    : 1-turn pure-text LLM clarification (no DB probing, no execution clustering, no AST diff)
4. ours_exec_ast        : Execution-Guided Active Disambiguation (Value Grounding + Hypothesis SQLs + Execution Clustering + sqlglot AST Diff + Targeted Clarification)
5. oracle_gold_evidence : 0-turn upper bound (Schema + Question + Official Gold Evidence)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from disambig_engine import (
    bird_ex_match,
    build_db_value_profile,
    chat_completion,
    cluster_and_diff_hypotheses,
    extract_sql,
    safe_execute,
)

POC_ROOT = Path(__file__).resolve().parent
DATA_DIR = POC_ROOT / "data"
DB_DIR = DATA_DIR / "databases"
PILOT_RT = POC_ROOT.parent / "text_to_sql_pilot" / ".runtime"


def extract_multiple_sqls(text: str) -> list[str]:
    fences = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    out: list[str] = []
    for block in fences:
        sql = extract_sql(f"```sql\n{block}\n```")
        if sql and sql not in out:
            out.append(sql)
    if not out:
        single = extract_sql(text)
        if single:
            out.append(single)
    return out


def sql_gen_messages(schema: str, question: str, extra_context: str = "") -> list[dict[str, str]]:
    ctx_block = f"\nAdditional Context / Clarified Business Definitions:\n{extra_context}\n" if extra_context else ""
    user_prompt = (
        "You are an expert SQLite data analyst. Given the database schema and user question, "
        "write a single valid SQLite query that accurately answers the question.\n\n"
        f"Database Schema:\n{schema}\n"
        f"{ctx_block}\n"
        f"Question:\n{question}\n\n"
        "Rules:\n"
        "- Output ONLY the requested columns in SELECT, with no extra columns.\n"
        "- In SQLite, cast integers to REAL (e.g., `CAST(x AS REAL) / y` or `1.0 * x / y`) to avoid integer truncation.\n"
        "- Briefly reason in 2-3 lines, then output the final SQL inside a single ```sql ... ``` block."
    )
    return [{"role": "user", "content": user_prompt}]


def simulate_user_reply(
    endpoint: str,
    model: str,
    question: str,
    gold_evidence: str,
    agent_question: str,
    api_key: str | None = None,
) -> str:
    """Strict τ-bench style business User Simulator holding private domain evidence."""
    sys_msg = (
        "You are a domain business stakeholder who asked a data analyst a question. "
        "You have private business definition notes below, which the analyst cannot see.\n"
        "STRICT PROTOCOL:\n"
        "1. ONLY answer the specific ambiguity or definition that the analyst explicitly asks about.\n"
        "2. If the analyst asks about something NOT mentioned in your private notes (e.g., generic sorting or formatting), "
        "answer naturally based ONLY on your original question, and DO NOT volunteer or dump unasked rules from your notes.\n"
        "3. Reply in 1-2 plain business English sentences. NEVER output SQL code, SELECT statements, or raw formulas like T1.col."
    )
    user_msg = (
        f"Your Original Question:\n{question}\n\n"
        f"Your Private Business Notes (ground truth definitions):\n{gold_evidence}\n\n"
        f"Data Analyst's Clarifying Question:\n{agent_question}\n\n"
        "Your concise business reply:"
    )
    res = chat_completion(
        endpoint,
        model,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.0,
        max_tokens=160,
        api_key=api_key,
    )
    return res["content"]


def select_benchmark_questions(per_db: int = 6, release: str = "2025") -> list[dict]:
    if release == "2025":
        rows = json.loads((DATA_DIR / "mini_dev_2025_sqlite.json").read_text(encoding="utf-8"))
    else:
        rows = [json.loads(l) for l in open(DATA_DIR / "mini_dev_sqlite.jsonl", encoding="utf-8") if l.strip()]
    target_dbs = ["debit_card_specializing", "california_schools", "student_club"]
    selected: list[dict] = []
    for db in target_dbs:
        db_path = DB_DIR / f"{db}.sqlite"
        cands = sorted(
            [r for r in rows if r["db_id"] == db and (r.get("evidence") or "").strip()],
            key=lambda x: x["question_id"],
        )
        picked = 0
        for r in cands:
            t0 = time.perf_counter()
            gold_exec = safe_execute(db_path, r["SQL"])
            dt = time.perf_counter() - t0
            if gold_exec["ok"] and dt < 0.5 and len(gold_exec["rows"]) > 0:
                r["gold_rows"] = gold_exec["rows"]
                selected.append(r)
                picked += 1
                if picked >= per_db:
                    break
    return selected


def eval_sql(db_path: Path, sql: str, gold_rows: list[tuple]) -> dict:
    res = safe_execute(db_path, sql)
    if not res["ok"]:
        return {"sql": sql, "exec_ok": False, "error": res["error"], "ex": 0, "preview": []}
    matched = bird_ex_match(res["rows"], gold_rows)
    preview = [tuple(round(c, 4) if isinstance(c, float) else c for c in row) for row in res["rows"][:3]]
    return {"sql": sql, "exec_ok": True, "error": None, "ex": int(matched), "preview": preview}


def run_question_all_arms(
    item: dict,
    schema: str,
    endpoint: str,
    model: str,
    api_key: str | None = None,
) -> dict:
    qid = item["question_id"]
    db_id = item["db_id"]
    db_path = DB_DIR / f"{db_id}.sqlite"
    question = item["question"]
    evidence = item["evidence"]
    gold_rows = item["gold_rows"]

    out: dict = {
        "question_id": qid,
        "db_id": db_id,
        "difficulty": item["difficulty"],
        "question": question,
        "gold_evidence": evidence,
        "gold_sql": item["SQL"],
        "gold_preview": [tuple(round(c, 4) if isinstance(c, float) else c for c in r) for r in gold_rows[:3]],
        "arms": {},
    }

    # ------------------------------------------------------------------
    # Arm 1: Direct w/o Evidence (0-turn Lower Bound)
    # ------------------------------------------------------------------
    r_direct = chat_completion(endpoint, model, sql_gen_messages(schema, question), temperature=0.0, max_tokens=550, api_key=api_key)
    sql_direct = extract_sql(r_direct["content"])
    out["arms"]["direct_no_evidence"] = {**eval_sql(db_path, sql_direct, gold_rows), "turns": 0}

    # ------------------------------------------------------------------
    # Arm 5: Oracle w/ Gold Evidence (0-turn Upper Bound)
    # ------------------------------------------------------------------
    r_oracle = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=evidence),
        temperature=0.0, max_tokens=550, api_key=api_key
    )
    sql_oracle = extract_sql(r_oracle["content"])
    out["arms"]["oracle_gold_evidence"] = {**eval_sql(db_path, sql_oracle, gold_rows), "turns": 0}

    # ------------------------------------------------------------------
    # Arm 2: Self-Consistency (K=4, 0-turn execution-cluster majority vote)
    # ------------------------------------------------------------------
    sc_sqls = [sql_direct]
    for s_idx in range(1, 4):
        r_sc = chat_completion(
            endpoint, model, sql_gen_messages(schema, question),
            temperature=0.7, max_tokens=550, api_key=api_key, seed=100 + s_idx
        )
        sc_sqls.append(extract_sql(r_sc["content"]))
    sc_cluster = cluster_and_diff_hypotheses(db_path, sc_sqls)
    if sc_cluster["ranked_clusters"]:
        best_sc_sql = sc_cluster["ranked_clusters"][0]["rep_sql"]
    else:
        best_sc_sql = sql_direct
    out["arms"]["self_consistency_k4"] = {
        **eval_sql(db_path, best_sc_sql, gold_rows),
        "turns": 0,
        "num_clusters": sc_cluster["num_clusters"],
    }

    # ------------------------------------------------------------------
    # Arm 3: Text-Only Active Clarification (No DB probing, no execution clustering, no AST diff)
    # ------------------------------------------------------------------
    text_clar_prompt = (
        "You are a data analyst preparing to write a SQLite query for a business user.\n"
        f"Database Schema:\n{schema}\n\n"
        f"User Question:\n{question}\n\n"
        "If the user question is already unambiguous given the schema, output exactly: NO_QUESTION\n"
        "Otherwise, write ONE concise clarifying question (1-2 sentences, plain business English, no SQL) "
        "to ask the user before writing the query."
    )
    r_tc_ask = chat_completion(
        endpoint, model, [{"role": "user", "content": text_clar_prompt}],
        temperature=0.0, max_tokens=150, api_key=api_key
    )
    tc_q = r_tc_ask["content"].strip()
    if "NO_QUESTION" in tc_q.upper() or len(tc_q) < 8:
        out["arms"]["text_only_clarify"] = {
            **out["arms"]["direct_no_evidence"],
            "agent_question": None,
            "user_reply": None,
        }
    else:
        tc_reply = simulate_user_reply(endpoint, model, question, evidence, tc_q, api_key=api_key)
        tc_ctx = f"Analyst asked: {tc_q}\nBusiness user replied: {tc_reply}"
        r_tc_sql = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, extra_context=tc_ctx),
            temperature=0.0, max_tokens=550, api_key=api_key
        )
        sql_tc = extract_sql(r_tc_sql["content"])
        out["arms"]["text_only_clarify"] = {
            **eval_sql(db_path, sql_tc, gold_rows),
            "turns": 1,
            "agent_question": tc_q,
            "user_reply": tc_reply,
        }

    # ------------------------------------------------------------------
    # Arm 4: OURS — Execution-Guided Active Disambiguation
    # (Module 1 Value Grounding + Module 2 Multi-Hypothesis + Module 3 Execution Clustering & sqlglot AST Diff + Module 4 Grounded Clarification)
    # ------------------------------------------------------------------
    val_profile = build_db_value_profile(db_path, question)
    grounded_ctx = f"Verified Database Value & Join Profile:\n{val_profile}"

    # H0: Greedy grounded hypothesis
    r_h0 = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=grounded_ctx),
        temperature=0.0, max_tokens=550, api_key=api_key
    )
    h0_sql = extract_sql(r_h0["content"])

    # H1..H3: Explicit diverse semantic hypotheses exploring alternative columns, values, or formulas
    alt_prompt = (
        "You are an expert SQLite analyst checking for semantic ambiguities in a user request.\n"
        f"Database Schema:\n{schema}\n\n"
        f"{grounded_ctx}\n\n"
        f"User Question:\n{question}\n\n"
        "Task:\n"
        "- Identify plausible domain ambiguities in the question (e.g., which column/table represents a metric, "
        "which exact categorical string/code applies, whether a ratio is 0-1 or percentage 0-100, or filter scope).\n"
        "- Always use float division (`1.0 * x / y` or `CAST(x AS REAL) / y`) in SQLite.\n"
        "- If there is genuinely ONLY ONE possible interpretation on this schema, output that single ```sql ... ``` query.\n"
        "- Otherwise, output 3 DISTINCT plausible SQLite queries (each in its own ```sql ... ``` block) representing "
        "competing business interpretations."
    )
    r_alts = chat_completion(
        endpoint, model, [{"role": "user", "content": alt_prompt}],
        temperature=0.3, max_tokens=850, api_key=api_key, seed=202
    )
    alt_sqls = extract_multiple_sqls(r_alts["content"])
    hyp_sqls = [h0_sql] + [s for s in alt_sqls if s != h0_sql]
    if len(hyp_sqls) == 1:
        # Add one stochastic sample to confirm execution consensus
        r_h_extra = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, extra_context=grounded_ctx),
            temperature=0.6, max_tokens=550, api_key=api_key, seed=203
        )
        extra_sql = extract_sql(r_h_extra["content"])
        if extra_sql:
            hyp_sqls.append(extra_sql)
    else:
        # Keep H0 plus up to 3 distinct alternatives
        hyp_sqls = [h0_sql] + alt_sqls[:3]

    diag = cluster_and_diff_hypotheses(db_path, hyp_sqls)

    if not diag["needs_clarification"]:
        # 0-turn automatic fast path: execution equivalence proved!
        chosen_sql = diag["ranked_clusters"][0]["rep_sql"]
        out["arms"]["ours_exec_ast"] = {
            **eval_sql(db_path, chosen_sql, gold_rows),
            "turns": 0,
            "stop_reason": diag["reason"],
            "num_hypotheses": len(hyp_sqls),
            "num_clusters": diag["num_clusters"],
            "ambiguity_types": [],
            "ast_diff_report": diag["ast_diff_report"],
            "agent_question": None,
            "user_reply": None,
        }
    else:
        # Synthesize laser-focused clarification question from sqlglot AST Diff & execution clusters
        ours_ask_prompt = (
            "You are a senior data analyst. You tested multiple candidate SQL interpretations on the live database "
            "and found an execution discrepancy.\n\n"
            f"Database Schema:\n{schema}\n\n"
            f"{grounded_ctx}\n\n"
            f"User Question:\n{question}\n\n"
            f"Live Execution Clusters & sqlglot AST Divergence Report:\n{diag['ast_diff_report']}\n\n"
            "Instructions:\n"
            "- DO NOT repeat or paraphrase the user's entire question.\n"
            "- Ask ONE targeted business clarification question (1-2 sentences, plain English, NO SQL syntax) about the "
            "specific uncertain term, calculation formula (e.g., ratio vs percentage * 100, monthly vs annual division), "
            "or exact category/status meaning where the clusters above diverge."
        )
        r_ours_ask = chat_completion(
            endpoint, model, [{"role": "user", "content": ours_ask_prompt}],
            temperature=0.0, max_tokens=160, api_key=api_key
        )
        ours_q = r_ours_ask["content"].strip()
        ours_reply = simulate_user_reply(endpoint, model, question, evidence, ours_q, api_key=api_key)

        resolve_ctx = (
            f"{grounded_ctx}\n\n"
            f"Tested SQL Clusters & Execution Previews:\n{diag['ast_diff_report']}\n\n"
            f"Clarification Q&A with Business User:\n"
            f"- Analyst asked: {ours_q}\n"
            f"- Business user replied: {ours_reply}\n\n"
            "Select or refine the exact SQLite query that faithfully implements the user's clarified business definition."
        )
        r_ours_final = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, extra_context=resolve_ctx),
            temperature=0.0, max_tokens=600, api_key=api_key
        )
        final_sql = extract_sql(r_ours_final["content"])

        # Execution safety check: if final_sql has a SQLite syntax/column error, repair once with error message
        check_exec = safe_execute(db_path, final_sql)
        if not check_exec["ok"]:
            repair_ctx = (
                f"{resolve_ctx}\n\n"
                f"Your previous SQL failed on SQLite with error: {check_exec['error']}\n"
                f"Broken SQL: {final_sql}\nFix the SQLite error and return the corrected query."
            )
            r_rep = chat_completion(
                endpoint, model, sql_gen_messages(schema, question, extra_context=repair_ctx),
                temperature=0.0, max_tokens=550, api_key=api_key
            )
            rep_sql = extract_sql(r_rep["content"])
            if safe_execute(db_path, rep_sql)["ok"]:
                final_sql = rep_sql
            elif diag["ranked_clusters"]:
                final_sql = diag["ranked_clusters"][0]["rep_sql"]

        out["arms"]["ours_exec_ast"] = {
            **eval_sql(db_path, final_sql, gold_rows),
            "turns": 1,
            "stop_reason": diag["reason"],
            "num_hypotheses": len(hyp_sqls),
            "num_clusters": diag["num_clusters"],
            "ambiguity_types": diag["ambiguity_types"],
            "ast_diff_report": diag["ast_diff_report"],
            "agent_question": ours_q,
            "user_reply": ours_reply,
        }

    print(
        f"[Q{qid:>3} | {db_id:<23}] "
        f"Direct={out['arms']['direct_no_evidence']['ex']} "
        f"SC4={out['arms']['self_consistency_k4']['ex']} "
        f"TextClar={out['arms']['text_only_clarify']['ex']}(t={out['arms']['text_only_clarify']['turns']}) "
        f"OURS={out['arms']['ours_exec_ast']['ex']}(t={out['arms']['ours_exec_ast']['turns']},c={out['arms']['ours_exec_ast']['num_clusters']}) "
        f"Oracle={out['arms']['oracle_gold_evidence']['ex']}",
        flush=True,
    )
    return out


def summarize_results(records: list[dict], model_name: str) -> dict:
    n = len(records)
    arm_names = [
        "direct_no_evidence",
        "self_consistency_k4",
        "text_only_clarify",
        "ours_exec_ast",
        "oracle_gold_evidence",
    ]
    summary = {"model": model_name, "num_questions": n, "arms": {}, "by_db": {}}
    for arm in arm_names:
        correct = sum(r["arms"][arm]["ex"] for r in records)
        exec_ok = sum(int(r["arms"][arm]["exec_ok"]) for r in records)
        turns = sum(r["arms"][arm]["turns"] for r in records)
        summary["arms"][arm] = {
            "correct": correct,
            "total": n,
            "ex_pct": round(100.0 * correct / n, 2),
            "exec_valid_pct": round(100.0 * exec_ok / n, 2),
            "avg_turns": round(turns / n, 2),
            "zero_turn_count": sum(1 for r in records if r["arms"][arm]["turns"] == 0),
        }

    low = summary["arms"]["direct_no_evidence"]["ex_pct"]
    high = summary["arms"]["oracle_gold_evidence"]["ex_pct"]
    gap = high - low
    for arm in arm_names:
        rec = round(100.0 * (summary["arms"][arm]["ex_pct"] - low) / gap, 1) if gap > 0 else None
        summary["arms"][arm]["gap_recovery_pct"] = rec

    for db in sorted({r["db_id"] for r in records}):
        sub = [r for r in records if r["db_id"] == db]
        summary["by_db"][db] = {
            arm: f"{sum(r['arms'][arm]['ex'] for r in sub)}/{len(sub)}" for arm in arm_names
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-db", type=int, default=5, help="Questions per database (3 DBs total)")
    parser.add_argument("--release", choices=["2025", "2026"], default="2025")
    parser.add_argument("--qids", default="", help="Optional comma-separated question_ids to run")
    parser.add_argument("--endpoint", default="")
    parser.add_argument("--model", default="Qwen2.5-Coder-7B-Instruct-Q4_K_M")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    schemas = json.loads((DATA_DIR / "schemas_sqlite.json").read_text(encoding="utf-8"))
    if args.qids:
        wanted = {int(x) for x in args.qids.split(",") if x.strip()}
        all_rows = (
            json.loads((DATA_DIR / "mini_dev_2025_sqlite.json").read_text(encoding="utf-8"))
            if args.release == "2025"
            else [json.loads(l) for l in open(DATA_DIR / "mini_dev_sqlite.jsonl", encoding="utf-8") if l.strip()]
        )
        questions = []
        for r in all_rows:
            if r["question_id"] in wanted:
                r["gold_rows"] = safe_execute(DB_DIR / f"{r['db_id']}.sqlite", r["SQL"])["rows"]
                questions.append(r)
    else:
        questions = select_benchmark_questions(per_db=args.per_db, release=args.release)
    print(f"Selected {len(questions)} BIRD Mini-Dev ({args.release}) questions.", flush=True)

    api_key = os.environ.get("SILICONFLOW_API_KEY")
    server = None
    endpoint = args.endpoint

    try:
        if not endpoint:
            llama_bin = PILOT_RT / "bin" / "llama-server.exe"
            gguf = PILOT_RT / "model.gguf"
            endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
            log_file = (POC_ROOT / "llama_server.log").open("w", encoding="utf-8")
            print(f"Starting local GPU llama-server ({gguf.name}) on port {args.port}...", flush=True)
            server = subprocess.Popen(
                [
                    str(llama_bin),
                    "-m", gguf.name,
                    "-a", args.model,
                    "-ngl", "99",
                    "-np", str(args.workers),
                    "-c", str(6144 * args.workers),
                    "--host", "127.0.0.1",
                    "--port", str(args.port),
                ],
                cwd=PILOT_RT,
                stdout=log_file,
                stderr=log_file,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            for _ in range(90):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited early; inspect disambig_poc/llama_server.log")
                try:
                    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as res:
                        if res.status == 200:
                            print("Local GPU model server is healthy and ready!", flush=True)
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Timed out waiting for local llama-server startup")

        out_dir = POC_ROOT / (f"results_{args.release}" if args.release != "2026" else "results")
        parts_dir = out_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)

        def run_with_cache(q: dict) -> dict:
            part_file = parts_dir / f"q_{q['question_id']}.json"
            if part_file.exists():
                return json.loads(part_file.read_text(encoding="utf-8"))
            rec = run_question_all_arms(q, schemas[q["db_id"]], endpoint, args.model, api_key)
            part_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            return rec

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_with_cache, q) for q in questions]
            records = [f.result() for f in futures]

        elapsed = round(time.perf_counter() - t_start, 1)
        summary = summarize_results(records, args.model)
        summary["elapsed_seconds"] = elapsed

        (out_dir / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== SUMMARY ===", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        if server is not None:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
