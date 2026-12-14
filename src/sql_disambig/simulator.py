"""[Member A] Strict leak-free τ-bench style business User Simulator."""

from __future__ import annotations

import re
from .llm_client import chat_completion

SQL_LEAK_PATTERN = re.compile(
    r"\b(SELECT\s+.+\s+FROM|INNER\s+JOIN|LEFT\s+JOIN|GROUP\s+BY|HAVING\s+|T1\.|T2\.)\b",
    flags=re.IGNORECASE,
)


def simulate_user_reply(
    endpoint: str,
    model: str,
    question: str,
    gold_evidence: str,
    agent_question: str,
    api_key: str | None = None,
) -> dict[str, str | bool]:
    """Answer an analyst's clarification question using ONLY private business evidence.

    Note: Neither database Schema nor Gold SQL is ever passed to this function,
    physically preventing schema/SQL leakage.
    """
    sys_msg = (
        "You are a domain business stakeholder who asked a data analyst a question. "
        "You have private business definition notes below, which the analyst cannot see.\n"
        "STRICT PROTOCOL:\n"
        "1. ONLY answer the specific ambiguity or definition that the analyst explicitly asks about.\n"
        "2. If the analyst asks about something NOT covered in your private notes (such as generic sorting or formatting), "
        "reply naturally based ONLY on your original question and DO NOT volunteer unasked rules from your notes.\n"
        "3. Reply in 1-2 plain business English sentences. NEVER write SQL code or database table aliases."
    )
    user_msg = (
        f"Your Original Question:\n{question}\n\n"
        f"Your Private Business Notes:\n{gold_evidence}\n\n"
        f"Data Analyst's Clarifying Question:\n{agent_question}\n\n"
        "Your concise business reply:"
    )
    res = chat_completion(
        endpoint=endpoint,
        model=model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        temperature=0.0,
        max_tokens=160,
        api_key=api_key,
    )
    reply = res["content"]
    leaked = bool(SQL_LEAK_PATTERN.search(reply))
    return {"reply": reply, "sql_leak_detected": leaked}
