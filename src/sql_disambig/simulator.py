"""Business user simulator with reply screening for SQL and unsupported details."""

from __future__ import annotations

import re
from .llm_client import chat_completion

SQL_LEAK_PATTERN = re.compile(
    r"\b(?:SELECT|(?:INNER|LEFT|RIGHT|CROSS)\s+JOIN|(?:GROUP|ORDER)\s+BY|HAVING|"
    r"IS\s+(?:NOT\s+)?NULL|CASE\s+WHEN|UNION|DISTINCT)\b|"
    r"\b(?:COUNT|SUM|AVG|CAST|IIF|MIN|MAX|SUBSTR|STRFTIME|COALESCE)\s*\(|"
    r"\b(?:T\d+|[a-z])\s*\.\s*(?=[a-z_\x60\[])|\b[a-z_]\w*\.(?=[a-z_\x60\[])|\x60|<>|!=",
    flags=re.IGNORECASE,
)


def unsupported_detail(question: str, evidence: str, reply: str) -> bool:
    """Flag new names, quoted values and numbers absent from the user's own sources."""
    context = (question + " " + evidence).casefold()
    facts = re.findall(r'(?<=[a-z,] )[A-Z][a-z]{2,}\b|\b\d+(?:\.\d+)?\b|["\x60][^"\x60]+["\x60]', reply)
    return any(value.strip('"\x60').casefold() not in context for value in facts)


def simulate_user_reply(
    endpoint: str,
    model: str,
    question: str,
    gold_evidence: str,
    agent_question: str,
    api_key: str | None = None,
) -> dict[str, str | bool]:
    """Answer an analyst's clarification question using ONLY private business evidence.

    Schema and reference SQL are withheld. Evidence may still contain SQL fragments.
    """
    sys_msg = (
        "You are a domain business stakeholder who asked a data analyst a question. "
        "You have private business definition notes below, which the analyst cannot see.\n"
        "STRICT PROTOCOL:\n"
        "1. ONLY answer the specific ambiguity or definition that the analyst explicitly asks about.\n"
        "2. If the analyst asks about something NOT covered in your private notes (such as generic sorting or formatting), "
        "say 'I cannot clarify that further.' Never volunteer unasked rules, formulas or additional filters.\n"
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
    unsupported = unsupported_detail(question, gold_evidence, reply)
    if leaked or unsupported:
        reply = "I cannot clarify that further."
    return {"reply": reply, "sql_leak_detected": leaked, "unsupported": unsupported}
