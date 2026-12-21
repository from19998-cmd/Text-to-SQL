"""Business user simulator with reply screening for SQL and unsupported details."""

from __future__ import annotations

import re
from .llm_client import chat_completion

SQL_LEAK_PATTERN = re.compile(
    r"\b(?:SELECT|(?:INNER|LEFT|RIGHT|CROSS)\s+JOIN|(?:GROUP|ORDER)\s+BY|HAVING|"
    r"IS\s+(?:NOT\s+)?NULL|CASE\s+WHEN|UNION|DISTINCT)\b|"
    r"\b(?:COUNT|SUM|AVG|CAST|IIF|MIN|MAX|SUBSTR|STRFTIME|COALESCE)\s*\(|"
    r"\b(?:T\d+|[a-z])\s*\.\s*(?=[a-z_\x60\[])|\b[a-z_]\w*\.(?=[a-z_\x60\[])|\b\w+\s*(?:[<>]=?|=)\s*\S|\b\w+\s+(?:LIKE|IN)\s*[\x27\x22(]|<>|!=",
    flags=re.IGNORECASE,
)


REFUSAL = "I cannot clarify that further."
STOP = set(("a an the and of in on to for by that this it does is are as be or do you i should "
            "would could what which when where how with from about please can if so mean means "
            "refer refers specifically referring use using defined includes include only yes no "
            "based value values stored exactly corresponds represented any its formula calculated result specific list field level indicated being code category range symbol greater less than above below equal to plus sign must both at least most").split())


def terms(text):
    return {w.removesuffix("s") for w in re.findall(r"[a-z0-9]+|[∞*]", text.lower()) if w not in STOP}


def unsupported_detail(question, evidence, reply):
    source = question + " " + evidence
    facts = re.findall(r"(?<!\w)['\"]([^'\"]+)['\"]", reply)
    numbers = r"\b\d+(?:\.\d+)?\b"
    def normalize(text):
        return re.sub(r"\s+", " ", text.lower().replace("biggest", "highest").replace("smallest", "lowest"))

    source = normalize(source).replace("is not null", "is not null present").replace("is null", "is null missing")
    return (any(v and normalize(v) not in source for v in facts)
            or any(not re.search(r"\b"+v+r"\b", question+" "+evidence) for v in re.findall(r"\b[A-Z]\b", reply))
            or bool(set(re.findall(numbers, reply)) - set(re.findall(numbers, source)))
            or bool(terms(normalize(reply)) - terms(source)))


def screen(question, evidence, ask, raw):
    reply = raw.replace("\x60", "").strip()
    leak = bool(SQL_LEAK_PATTERN.search(reply) or "\x60" * 3 in raw)
    refused = not reply or bool(re.search(
        r"cannot|can't|unable|not (?:sure|specified|provided|available|covered)|don't know|"
        r"no (?:further|additional)|insufficient|unclear|unspecified", reply, re.I))
    answer = terms(reply) | set(re.findall(r"\b[A-Z]\b", reply))
    # A code can answer an implicit question via the same definition.
    linked = any(answer & (terms(part) | set(re.findall(r"\b[A-Z]\b", part)))
                 and terms(ask) & terms(part) for part in evidence.split(";"))
    unrelated = not (answer & terms(ask) or linked)
    unsupported = not refused and unsupported_detail(question, evidence, reply)
    valid = bool(answer) and not (refused or leak or unrelated or unsupported)
    return dict(raw_reply=raw, reply=reply if valid else REFUSAL, leak=leak,
                sql_leak_detected=leak, unsupported=unsupported, unrelated=unrelated and not refused,
                refused=refused, valid=valid)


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
        "3. Reply in 1-2 plain business English sentences. Use the original words and values. Explain comparisons in words, "
        "for example 'above' or 'at least', and say 'missing' or 'present' for null checks. "
        "Never use SQL, operators, aliases, examples or invented numbers. If only one part is supported, answer only that part."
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
    return screen(question, gold_evidence, agent_question, res["content"])
