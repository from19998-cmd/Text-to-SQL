"""[Member D] Baseline methods: Direct, Self-Consistency, Text-Only Clarification, and Oracle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .cluster_diff import cluster_and_diff_hypotheses
from .executor import extract_sql
from .llm_client import chat_completion
from .simulator import simulate_user_reply


def sql_gen_messages(schema: str, question: str, extra_context: str = "") -> list[dict[str, str]]:
    ctx_block = f"\nAdditional Context / Business Definitions:\n{extra_context}\n" if extra_context else ""
    prompt = (
        "You are an expert SQLite data analyst. Given the database schema and user question, "
        "write a single valid SQLite query that accurately answers the question.\n\n"
        f"Database Schema:\n{schema}\n"
        f"{ctx_block}\n"
        f"Question:\n{question}\n\n"
        "Rules:\n"
        "- Output ONLY the requested columns in SELECT, with no extra columns.\n"
        "- In SQLite, use float division (`1.0 * x / y` or `CAST(x AS REAL) / y`) to avoid integer truncation.\n"
        "- Briefly reason in 2-3 lines, then output the final SQL inside a single ```sql ... ``` block."
    )
    return [{"role": "user", "content": prompt}]


def run_direct(schema: str, question: str, endpoint: str, model: str, api_key: str | None = None) -> dict[str, Any]:
    res = chat_completion(endpoint, model, sql_gen_messages(schema, question), temperature=0.0, max_tokens=550, api_key=api_key)
    return {"sql": extract_sql(res["content"]), "turns": 0}


def run_oracle(
    schema: str, question: str, gold_evidence: str, endpoint: str, model: str, api_key: str | None = None
) -> dict[str, Any]:
    res = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=gold_evidence),
        temperature=0.0, max_tokens=550, api_key=api_key,
    )
    return {"sql": extract_sql(res["content"]), "turns": 0}


def run_self_consistency(
    db_path: Path, schema: str, question: str, endpoint: str, model: str, k: int = 4, api_key: str | None = None,
    first_sql: str | None = None, context="", saved=None,
) -> dict[str, Any]:
    samples = list(saved) if saved is not None else ([] if first_sql is None else [first_sql])
    for idx in range(len(samples), k):
        temp = 0.0 if idx == 0 else 0.7
        res = chat_completion(
            endpoint, model, sql_gen_messages(schema, question, context),
            temperature=temp, max_tokens=550, api_key=api_key, seed=100 + idx,
        )
        samples.append(extract_sql(res["content"]))
    clustered = cluster_and_diff_hypotheses(db_path, samples)
    best_sql = clustered["ranked_clusters"][0]["rep_sql"] if clustered["ranked_clusters"] else (samples[0] if samples else "")
    return {"sql": best_sql, "turns": 0, "samples": samples, "num_clusters": clustered["num_clusters"],
            "votes": [c["count"] for c in clustered["ranked_clusters"] if not c["empty_or_null"]]}


def run_text_only_clarify(
    schema: str,
    question: str,
    gold_evidence: str,
    endpoint: str,
    model: str,
    api_key: str | None = None, direct_sql=None, fallback=None, frozen_question=None,
) -> dict[str, Any]:
    ask_prompt = (
        "You are a data analyst preparing to write a SQLite query for a business user.\n"
        f"Database Schema:\n{schema}\n\n"
        f"User Question:\n{question}\n\n"
        "If the user question is already unambiguous given the schema, output exactly: NO_QUESTION\n"
        "Otherwise, write ONE concise clarifying question (1-2 sentences, plain business English, no SQL) "
        "to ask the user before writing the query."
    )
    ask_res = {"content": frozen_question} if frozen_question is not None else chat_completion(endpoint, model, [{"role": "user", "content": ask_prompt}], temperature=0.0, max_tokens=150, api_key=api_key)
    agent_q = ask_res["content"].strip()
    if "NO_QUESTION" in agent_q.upper() or len(agent_q) < 8:
        direct = (dict(sql=direct_sql, turns=0) if direct_sql is not None else
                  run_direct(schema, question, endpoint, model, api_key))
        return {**direct, "agent_question": None, "user_reply": None}

    sim = simulate_user_reply(endpoint, model, question, gold_evidence, agent_q, api_key=api_key)
    audit = dict(turns=1, dialogue=[dict(question=agent_q, **sim)], agent_question=agent_q,
                 user_reply=sim["reply"], sql_leak_detected=sim["leak"], unsupported=sim["unsupported"])
    if not sim["valid"]:
        return dict(sql=fallback if fallback is not None else direct_sql, **audit)
    ctx = f"Analyst asked: {agent_q}\nBusiness user replied: {sim['reply']}"
    fin = chat_completion(
        endpoint, model, sql_gen_messages(schema, question, extra_context=ctx),
        temperature=0.0, max_tokens=550, api_key=api_key,
    )
    return dict(sql=extract_sql(fin["content"]), **audit)
