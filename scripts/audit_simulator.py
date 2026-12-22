"""Screen delivered clarification replies, keeping flagged examples for manual review."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sql_disambig.simulator import unsupported_detail

SQL = re.compile(
    r"\b(?:select|where|having|join|union|distinct|limit|offset|intersect|except|"
    r"(?:group|order)\s+by|case\s+when|is\s+(?:not\s+)?null)\b|"
    r"\b(?:count|sum|avg|min|max|cast|substr|strftime|iif|coalesce)\s*\(|"
    r"\b(?:T\d+|[a-z])\s*\.\s*(?=[a-z_\x60\[])|\b[a-z_]\w*\.(?=[a-z_\x60\[])|\x60|<>|!=",
    re.I,
)
STOP = set("the and are for you your from this that what how which with would should want like "
           "can have about use using include mean refer only any all yes no each does not those "
           "they them into also just there will who when per based".split())


def terms(text):
    return {word for word in re.findall(r"[a-z0-9_]+", text.lower())
            if (len(word) >= 3 or word.isdigit()) and word not in STOP}


def inspect(original, notes, question, reply):
    flags = []
    if SQL.search(reply):
        flags.append("sql_or_alias")
    asked = terms(question)
    answer = terms(reply)
    novel = (terms(notes) & answer) - asked - terms(original)
    if not reply.strip():
        flags.append("blank")
    elif "cannot clarify" not in reply.lower():
        if len(novel) >= 3 or len(re.split(r"(?<=[.!?])\s+", reply.strip())) > 2:
            flags.append("possible_extra_notes")
        if len(answer) >= 4 and not asked.intersection(answer):
            flags.append("possible_off_topic")
        # A fluent answer may invent a category, name, or number absent from the evidence.
        if unsupported_detail(original, notes, reply):
            flags.append("unsupported_detail")
    return flags, sorted(novel)


def audit(records):
    rows = []
    for record in records:
        for arm, data in record["arms"].items():
            if not data["turns"]:
                continue
            dialogue = data.get("dialogue")
            if dialogue is None:
                dialogue = [dict(question=data["agent_question"], reply=data["user_reply"],
                                 leak=data.get("sql_leak_detected", False), unsupported=data.get("unsupported", False))]
            if len(dialogue) != data["turns"]:
                raise ValueError(f"Incomplete dialogue: {record['question_id']} {arm}")
            for turn, pair in enumerate(dialogue, 1):
                flags, novel = inspect(record["question"], record["gold_evidence"],
                                       pair["question"], pair["reply"])
                if "valid_reply" in pair:
                    # V2.1 has its own fact checker. Keep independent broad SQL/scope flags.
                    flags = [x for x in flags if x != "unsupported_detail"]
                rows.append(dict(question_id=record["question_id"], arm=arm, turn=turn,
                                 question=pair["question"], reply=pair["reply"],
                                 raw_reply=pair.get("raw_reply"), unrelated=pair.get("unrelated", False),
                                 valid=pair.get("valid"),
                                 guard_triggered=pair.get("leak", False), unsupported_blocked=pair.get("unsupported", False),
                                 flags=flags, new_terms=novel,
                                 **{k:pair[k] for k in ("sql_leak","unsupported_fact","unsupported_direction",
                                     "partial_reply","valid_reply","refused","normalized_reply") if k in pair}))
    return {
        "turns": len(rows),
        "v21_by_arm": {a: {key: sum(bool(r.get(key)) for r in rows if r["arm"]==a)
                           for key in ("sql_leak","unsupported_fact","unsupported_direction","unrelated",
                                       "partial_reply","refused","valid_reply")}
                       for a in sorted({r["arm"] for r in rows if "valid_reply" in r})},
        "unrelated": sum(r["unrelated"] for r in rows),
        "blocked": sum((not r["valid_reply"] and not r["refused"]) if "valid_reply" in r else
                       (r["guard_triggered"] or r["unsupported_blocked"] or r["unrelated"]) for r in rows),
        "valid": sum(r["valid"] is True for r in rows),
        "questions": len({r["question_id"] for r in rows}),
        "guard_triggered": sum(r["guard_triggered"] for r in rows),
        "unsupported_blocked": sum(r["unsupported_blocked"] for r in rows),
        "sql_or_alias_candidates": sum("sql_or_alias" in r["flags"] for r in rows),
        "scope_candidates": sum(bool(set(r["flags"]) - {"sql_or_alias"}) for r in rows),
        "abstentions": sum("cannot clarify" in r["reply"].lower() for r in rows),
        "review_required": sum(bool(r["flags"]) for r in rows),
        "dialogues": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("results/dev_local_7b"))
    args = parser.parse_args()
    path = args.run / "records.json" if args.run.is_dir() else args.run
    report = audit(json.loads(path.read_bytes()))
    path.with_name("simulator_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "dialogues"}
    path.with_name("audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)
