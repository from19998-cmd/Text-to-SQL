"""[Member D] Execution-Guided Active Disambiguation Agent with ablation switches."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .ast_mutator import generate_ast_counterfactuals
from .baselines import sql_gen_messages, run_self_consistency
from .conservative import risk, supported_edit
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
    initial_pool: dict | None = None, grounded=None, prior=None, conservative=True, frozen_question=None,
) -> dict[str, Any]:
    """Full Execution-Guided + AST Disambiguation pipeline with modular ablation toggles."""
    grounding = inspect_db_grounding(db_path, question)
    grounded_ctx = f"Verified Database Value & Join Profile:\n{grounding['profile_text']}"
    exec_target = trial_db if trial_db is not None else db_path

    if grounded is None:
        grounded = run_self_consistency(db_path, schema, question, endpoint, model, api_key=api_key,
                                        context=grounded_ctx, saved=initial_pool and initial_pool["sqls"])
    base = grounded["sql"]
    samples = grounded["samples"]
    votes = grounded["votes"]
    flag = risk(base, question, schema) if votes == [4] else None
    if initial_pool is None:
        mechanical, semantic = [], []
        if enable_mutator and base and (not votes or votes[0] <= 2):
            mechanical = generate_ast_counterfactuals(base, question, grounding["enum_map"], max_variants=2)
        if flag or not votes:
            prompt = (f"{schema}\\n{grounded_ctx}\\nQuestion: {question}\\nDefault: {base}\\n"
                      f"Risk: {flag or 'no usable result'}. Give one or two alternative plausible SQLite "
                      "interpretations of the code or threshold. Keep unrelated clauses identical. "
                      "One fenced SQL block per alternative.")
            res = chat_completion(endpoint, model, [{"role": "user", "content": prompt}],
                                  temperature=.3, seed=202, api_key=api_key)
            semantic = [q for q in extract_multiple_sqls(res["content"]) if q not in samples][:2]
        initial_pool = dict(sqls=samples, probes=mechanical, semantic=semantic, risk=flag)
    assert samples == initial_pool["sqls"]
    probes = initial_pool["probes"] + initial_pool["semantic"]
    diag = cluster_and_diff_hypotheses(exec_target, samples, enable_equiv_gate, enable_ast_diff, probes)
    result = dict(sql=base, turns=0, dialogue=[], initial_pool=initial_pool, votes=votes,
                  num_hypotheses=len(samples)+len(probes), num_ast_probes=len(initial_pool["probes"]),
                  **{k: diag[k] for k in ("num_clusters", "ambiguity_types", "trial_latency_ms", "ast_diff_report")})
    if max_turns <= 0 or not diag["needs_clarification"]:
        return dict(result, stop_reason="P0_DEFAULT")

    dialogue = list(prior["dialogue"]) if prior else []
    for _ in range(len(dialogue), max_turns):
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
        r_ask = {"content": frozen_question} if frozen_question is not None else chat_completion(
            endpoint, model, [{"role": "user", "content": ask_prompt}],
            temperature=0.0, max_tokens=160, api_key=api_key,
        )
        agent_q = r_ask["content"].strip()
        sim = simulate_user_reply(endpoint, model, question, gold_evidence, agent_q, api_key=api_key)
        dialogue.append(dict(question=agent_q, **sim))
        if not sim["valid"]:
            break
    result.update(dialogue=dialogue, turns=len(dialogue))
    if not dialogue or not all(d["valid"] for d in dialogue):
        return dict(result, stop_reason="P0_INVALID_REPLY")
    reply = " ".join(d["reply"] for d in dialogue)
    if conservative:
        # Prefer uniquely supported tested alternatives to free generation.
        matches = [c for c in diag["ranked_clusters"] if not c["empty_or_null"]
                   and supported_edit(base, c["rep_sql"], reply)]
        if len(matches) == 1 and safe_execute(db_path, matches[0]["rep_sql"])["ok"]:
            return dict(result, sql=matches[0]["rep_sql"], stop_reason="P1_TESTED")
    qa_text = "\n".join(f"- Analyst asked: {d['question']}\n- User replied: {d['reply']}" for d in dialogue)
    resolve_ctx = (
        f"{grounded_ctx}\n\n"
        f"Tested SQL Clusters:\n{diag['ast_diff_report']}\n\n"
        f"Clarification Q&A:\n{qa_text}\n\n"
        f"Default SQL: {base}\n"
        + ("Change ONLY the explicitly clarified expression, preserve all other clauses and aliases. " if conservative else "")
        + "Select or refine the exact SQLite query matching the user's clarified business definition."
    )
    r_final = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=resolve_ctx),
        temperature=0.0, max_tokens=600, api_key=api_key,
    )
    cur_sql = extract_sql(r_final["content"])

    if conservative and not supported_edit(base, cur_sql, reply):
        return dict(result, stop_reason="P3_UNSUPPORTED_OR_UNCHANGED")
    if not safe_execute(db_path, cur_sql)["ok"]:
        return dict(result, stop_reason="P4_EXECUTION_FAILURE")
    return dict(result, sql=cur_sql, stop_reason="P2_EDIT" if conservative else "FREE_EDIT")
