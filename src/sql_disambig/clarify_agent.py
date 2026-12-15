"""[Member D] Execution-Guided Active Disambiguation Agent with ablation switches."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .ast_mutator import generate_ast_counterfactuals
from .baselines import sql_gen_messages
from .cluster_diff import cluster_and_diff_hypotheses
from .executor import extract_multiple_sqls, extract_sql, safe_execute
from .grounder import inspect_db_grounding
from .llm_client import chat_completion
from .simulator import simulate_user_reply


def run_ours_disambig(
    db_path: Path,
    schema: str,
    question: str,
    gold_evidence: str,
    endpoint: str,
    model: str,
    api_key: str | None = None,
    trial_db: Path | sqlite3.Connection | None = None,
    enable_mutator: bool = True,
    enable_equiv_gate: bool = True,
    enable_ast_diff: bool = True,
    max_turns: int = 1,
    initial_pool: dict | None = None,
) -> dict[str, Any]:
    """Full Execution-Guided + AST Disambiguation pipeline with modular ablation toggles."""
    grounding = inspect_db_grounding(db_path, question)
    grounded_ctx = f"Verified Database Value & Join Profile:\n{grounding['profile_text']}"
    exec_target = trial_db if trial_db is not None else db_path

    if initial_pool is not None:
        hyp_sqls = list(initial_pool["sqls"])
        h0_sql = hyp_sqls[0]
        ast_probes = initial_pool["probes"]
    else:
        # 1. Primary grounded hypothesis H0
        r_h0 = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, extra_context=grounded_ctx),
            temperature=0.0, max_tokens=550, api_key=api_key,
        )
        h0_sql = extract_sql(r_h0["content"])

        # 2. LLM multi-perspective hypotheses + programmatic sqlglot AST counterfactual probes
        alt_prompt = (
            "You are an expert SQLite analyst checking for semantic ambiguities in a user request.\n"
            f"Database Schema:\n{schema}\n\n"
            f"{grounded_ctx}\n\n"
            f"User Question:\n{question}\n\n"
            "Task:\n"
            "- Identify plausible domain ambiguities (column choice, categorical code, ratio vs percentage * 100, join scope).\n"
            "- Always use float division (`1.0 * x / y` or `CAST(x AS REAL) / y`).\n"
            "- If there is ONLY ONE possible interpretation on this schema, output that single ```sql ... ``` query.\n"
            "- Otherwise, output up to 3 DISTINCT plausible SQLite queries (each in its own ```sql ... ``` block)."
        )
        r_alts = chat_completion(
            endpoint, model, [{"role": "user", "content": alt_prompt}],
            temperature=0.3, max_tokens=850, api_key=api_key, seed=202,
        )
        hyp_sqls = [h0_sql] + [s for s in extract_multiple_sqls(r_alts["content"]) if s != h0_sql][:3]

        ast_probes: list[str] = []
        if enable_mutator and h0_sql:
            ast_probes = generate_ast_counterfactuals(h0_sql, question, grounding["enum_map"], max_variants=4)
            hyp_sqls.extend(p for p in ast_probes if p not in hyp_sqls)

        if len(hyp_sqls) == 1:
            r_extra = chat_completion(
                endpoint, model, sql_gen_messages(schema, question, extra_context=grounded_ctx),
                temperature=0.6, max_tokens=550, api_key=api_key, seed=203,
            )
            extra_sql = extract_sql(r_extra["content"])
            if extra_sql:
                hyp_sqls.append(extra_sql)

    pool = {"sqls": hyp_sqls, "probes": ast_probes}
    # 3. Trial execution & equivalence clustering (on shadow sub-DB or full DB)
    diag = cluster_and_diff_hypotheses(
        exec_target,
        hyp_sqls,
        enable_equiv_gate=enable_equiv_gate,
        enable_ast_diff=enable_ast_diff,
    )

    if not diag["needs_clarification"] or max_turns <= 0:
        chosen_sql = diag["ranked_clusters"][0]["rep_sql"] if diag["ranked_clusters"] else h0_sql
        return {
            "sql": chosen_sql,
            "turns": 0,
            "stop_reason": diag["reason"],
            "initial_pool": pool, "num_hypotheses": len(hyp_sqls),
            "num_ast_probes": len(ast_probes),
            "num_clusters": diag["num_clusters"],
            "ambiguity_types": [],
            "trial_latency_ms": diag["trial_latency_ms"],
            "ast_diff_report": diag["ast_diff_report"],
            "dialogue": [],
        }

    # 4. Multi-turn targeted clarification loop (up to max_turns)
    dialogue: list[dict[str, Any]] = []
    cur_sql = h0_sql
    for _ in range(max_turns):
        history_str = "\n".join(
            f"- Analyst Q: {d['question']}\n  User A: {d['reply']}" for d in dialogue
        )
        ask_prompt = (
            "You are a senior data analyst. You tested candidate SQL interpretations on the database "
            "and found an execution discrepancy.\n\n"
            f"Database Schema:\n{schema}\n\n"
            f"{grounded_ctx}\n\n"
            f"User Question:\n{question}\n\n"
            f"Execution Clusters & Divergence Report:\n{diag['ast_diff_report']}\n"
            + (f"\nPrior Clarification History:\n{history_str}\n" if history_str else "")
            + "\nInstructions:\n"
            "- DO NOT repeat the user's entire question.\n"
            "- Ask ONE concise business clarification question (1-2 sentences, plain English, NO SQL syntax) "
            "about the specific contested metric formula, join scope, or category meaning."
        )
        r_ask = chat_completion(
            endpoint, model, [{"role": "user", "content": ask_prompt}],
            temperature=0.0, max_tokens=160, api_key=api_key,
        )
        agent_q = r_ask["content"].strip()
        sim = simulate_user_reply(endpoint, model, question, gold_evidence, agent_q, api_key=api_key)
        dialogue.append({"question": agent_q, "reply": sim["reply"], "leak": sim["sql_leak_detected"],
                         "unsupported": sim["unsupported"]})

    qa_text = "\n".join(f"- Analyst asked: {d['question']}\n- User replied: {d['reply']}" for d in dialogue)
    resolve_ctx = (
        f"{grounded_ctx}\n\n"
        f"Tested SQL Clusters:\n{diag['ast_diff_report']}\n\n"
        f"Clarification Q&A:\n{qa_text}\n\n"
        "Select or refine the exact SQLite query matching the user's clarified business definition."
    )
    r_final = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=resolve_ctx),
        temperature=0.0, max_tokens=600, api_key=api_key,
    )
    cur_sql = extract_sql(r_final["content"])

    # Final execution syntax verification on actual DB before returning
    chk = safe_execute(db_path, cur_sql)
    if not chk["ok"]:
        rep_ctx = (
            f"{resolve_ctx}\n\nPrevious SQL failed on SQLite with error: {chk['error']}\n"
            f"Broken SQL: {cur_sql}\nFix the SQLite error and return the valid query."
        )
        r_rep = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, extra_context=rep_ctx),
            temperature=0.0, max_tokens=550, api_key=api_key,
        )
        rep_sql = extract_sql(r_rep["content"])
        if safe_execute(db_path, rep_sql)["ok"]:
            cur_sql = rep_sql
        elif diag["ranked_clusters"]:
            cur_sql = diag["ranked_clusters"][0]["rep_sql"]

    return {
        "sql": cur_sql,
        "turns": len(dialogue),
        "stop_reason": diag["reason"],
        "initial_pool": pool, "num_hypotheses": len(hyp_sqls),
        "num_ast_probes": len(ast_probes),
        "num_clusters": diag["num_clusters"],
        "ambiguity_types": diag["ambiguity_types"],
        "trial_latency_ms": diag["trial_latency_ms"],
        "ast_diff_report": diag["ast_diff_report"],
        "dialogue": dialogue,
    }
