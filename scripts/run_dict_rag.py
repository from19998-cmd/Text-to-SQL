"""Run Data Dictionary RAG + Two-Level Disambiguation benchmark with zero-request pass-through reuse.

Usage:
  python -X utf8 scripts/run_dict_rag.py --split dev --dry-run
  python -X utf8 scripts/run_dict_rag.py --split dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_experiment import grade_prediction, validate_pair  # noqa: E402
from sql_disambig import v21  # noqa: E402
from sql_disambig.baselines import run_self_consistency, sql_gen_messages  # noqa: E402
from sql_disambig.cluster_diff import cluster_and_diff_hypotheses  # noqa: E402
from sql_disambig.dataset import resolve_db_path  # noqa: E402
from sql_disambig.dict_rag import (  # noqa: E402
    DictEntry,
    align_sql_literal_case,
    load_all_dictionaries,
    plan_with_dict,
    retrieve_and_check_passthrough,
)
from sql_disambig.executor import extract_sql, is_empty_or_null_result, safe_execute  # noqa: E402
from sql_disambig.llm_client import SJTU_ENDPOINT, chat_completion, set_request_directory  # noqa: E402
from sql_disambig.screen_v21 import simulate  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
MODEL = "qwen3.8-27b"


def load_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def load_sjtu_key() -> str:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        raise RuntimeError("Missing .env file for OPENAI_API_KEY")
    key = next(
        (
            line.split("=", 1)[1].strip().strip("'\"")
            for line in env_path.read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("OPENAI_API_KEY=")
        ),
        None,
    )
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env")
    return key


def _payload_cache_hash(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    seed: int = 42,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4096,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


class ApiCallTracker:
    """Thread-safe counter tracking live HTTP calls vs local cache hits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.live_http_calls = 0
        self.cache_hits = 0

    def record(self, was_cached: bool) -> None:
        with self._lock:
            if was_cached:
                self.cache_hits += 1
            else:
                self.live_http_calls += 1


def resolve_with_dict(
    call_fn,
    db_path: Path,
    schema: str,
    question: str,
    dict_context: str,
    base_sql: str,
    pool: dict[str, Any],
    report: str,
    turn: dict[str, Any],
    guarded: bool = True,
    db_id: str | None = None,
    align_case: bool = False,
) -> tuple[str, str]:
    """V2.1 conservative/soft SQL resolver retaining retrieved official dictionary context."""
    if not turn["valid_reply"]:
        return base_sql, "refusal"
    reply = turn["reply"]

    def usable(q: str) -> bool:
        r = safe_execute(db_path, q, max_steps=60000)
        return r["ok"] and not is_empty_or_null_result(r["rows"])

    if guarded:
        key_sql = v21.join_edit(base_sql, reply)
        if key_sql and align_case and db_id:
            key_sql, _ = align_sql_literal_case(db_id, key_sql, db_path)
        if key_sql and usable(key_sql):
            return key_sql, "attribute_key"
        matches = {
            q for q in pool["sqls"] + pool["probes"]
            if v21.authorized(base_sql, q, reply) and usable(q)
        }
        if len(matches) == 1:
            return matches.pop(), "candidate"

    prefix = f"{dict_context}\n\n" if dict_context else ""
    context = (
        f"{prefix}"
        f"Default SQL: {base_sql}\n{pool['context']}\n{report}\nAnalyst: {turn['question']}\n"
        f"Clarification: {reply}\nUse the clarified definition. "
        "Modify only what this authorizes. Preserve aliases, unrelated predicates, ordering, "
        "limits and null handling. Retain the exact original SQL if already correct."
    )
    sql = extract_sql(call_fn(sql_gen_messages(schema, question, context)))
    if align_case and db_id:
        sql, _ = align_sql_literal_case(db_id, sql, db_path)
    if guarded and not v21.authorized(base_sql, sql, reply):
        return base_sql, "unchanged_or_unauthorized"
    return (sql, "revised") if usable(sql) else (base_sql, "execution_fallback")


def reconstruct_baseline_v21_soft(
    row: dict[str, Any],
    schema: str,
    v21_dir: Path,
    ablate_soft_records: dict[int, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Reconstruct exact non-RAG V2.1 soft-constraint (`no_conservative`) arm with 0 writes to v21_dir."""
    qid = row["question_id"]
    if ablate_soft_records and qid in ablate_soft_records:
        return ablate_soft_records[qid]["arms"]["ours"]

    ours = row["arms"]["ours"]
    if ours["turns"] == 0 or not ours["dialogue"][0]["valid_reply"]:
        return ours

    # Read-only lookup into v21_dir/calls/<qid>
    db = resolve_db_path(row["db_id"])
    gold = safe_execute(db, row["gold_sql"], max_steps=80000)
    assert gold["ok"]
    base_sql = row["arms"]["sc"]["sql"]
    pool = ours["initial_pool"]
    report = ours.get("ast_diff_report") or cluster_and_diff_hypotheses(
        db, pool["sqls"], False, True, pool["probes"]
    )["ast_diff_report"]
    turn = ours["dialogue"][0]
    context = (
        f"Default SQL: {base_sql}\n{pool['context']}\n{report}\nAnalyst: {turn['question']}\n"
        f"Clarification: {turn['reply']}\nUse the clarified definition. "
        "Modify only what this authorizes. Preserve aliases, unrelated predicates, ordering, "
        "limits and null handling. Retain the exact original SQL if already correct."
    )
    msgs = sql_gen_messages(schema, row["question"], context)
    h = _payload_cache_hash(MODEL, msgs, temperature=0.0, seed=42)
    ro_cache = v21_dir / "calls" / str(qid) / f"{h}.json"
    if not ro_cache.is_file():
        raise FileNotFoundError(f"Expected read-only cached resolve call in {ro_cache}")
    cached_content = load_json(ro_cache)["content"]
    proposed = extract_sql(cached_content)
    r_exec = safe_execute(db, proposed, max_steps=60000)
    usable = r_exec["ok"] and not is_empty_or_null_result(r_exec["rows"])
    final_sql, reason = (proposed, "revised") if usable else (base_sql, "execution_fallback")
    graded = grade_prediction(db, final_sql, gold["rows"])
    return dict(
        graded,
        turns=1,
        dialogue=[turn],
        stop_reason=reason,
        initial_pool=pool,
        ambiguity_types=ours.get("ambiguity_types", []),
        ast_diff_report=report,
    )


def replay_case_aligned_question(
    q_item: dict[str, Any],
    rag_row: dict[str, Any],
    schema: str,
) -> dict[str, Any]:
    """Zero-API deterministic replay applying `align_sql_literal_case` onto cached Dict-RAG samples."""
    qid = q_item["question_id"]
    db_id = q_item["db_id"]
    question = q_item["question"]
    validate_pair(q_item, rag_row)

    db_path = resolve_db_path(db_id)
    gold = safe_execute(db_path, q_item["SQL"], max_steps=80000)
    assert gold["ok"] and gold["rows"]
    gold_rows = gold["rows"]

    ra = rag_row["arms"]
    raw_samples = list(ra["sc_rag"]["samples"])
    aligned_samples: list[str] = []
    case_edits: list[dict[str, str]] = []
    for s in raw_samples:
        s_aligned, ch = align_sql_literal_case(db_id, s, db_path)
        aligned_samples.append(s_aligned)
        for item in ch:
            if item not in case_edits:
                case_edits.append(item)

    # Fast path: zero literal changes across all 4 samples -> check final resolved SQLs as well
    hard_sql_aligned, ch_hard = align_sql_literal_case(db_id, ra["v21_rag"]["sql"], db_path)
    soft_sql_aligned, ch_soft = align_sql_literal_case(db_id, ra["v21_soft_rag"]["sql"], db_path)
    for item in ch_hard + ch_soft:
        if item not in case_edits:
            case_edits.append(item)

    if aligned_samples == raw_samples and not ch_hard and not ch_soft:
        out_row = json.loads(json.dumps(rag_row))
        out_row["rag_meta"]["case_aligned"] = False
        out_row["rag_meta"]["case_alignments"] = []
        return out_row

    # Re-grade Direct+RAG and SC+RAG on case-aligned samples
    direct_sql = aligned_samples[0]
    direct_rag_arm = dict(grade_prediction(db_path, direct_sql, gold_rows), turns=0)

    sc_rag_arm = run_self_consistency(db_path, "", "", "", "", saved=aligned_samples)
    sc_rag_arm.update(grade_prediction(db_path, sc_rag_arm["sql"], gold_rows))

    rag_info = retrieve_and_check_passthrough(db_id, question, prior_sc_samples=raw_samples, top_k=6)
    entries: list[DictEntry] = rag_info["entries"]
    pool = plan_with_dict(db_path, db_id, sc_rag_arm, question, schema, entries)
    base_sql = sc_rag_arm["sql"]

    if not pool["ask"]:
        stop_reason = "dict_self_disambig" if pool.get("dict_resolved_risks") else "default"
        no_turn_arm = dict(
            grade_prediction(db_path, base_sql, gold_rows),
            turns=0,
            dialogue=[],
            stop_reason=stop_reason,
            ambiguity_types=[],
            initial_pool=pool,
        )
        v21_rag_arm = no_turn_arm
        v21_soft_rag_arm = dict(no_turn_arm)
    else:
        # Preserve cached dialogue if question already asked in rag_row
        assert ra["v21_rag"]["turns"] == 1, f"Unexpected new ask in zero-API replay on Q{qid}"
        turn = ra["v21_rag"]["dialogue"][0]
        if not turn["valid_reply"]:
            v21_rag_arm = dict(
                ra["v21_rag"],
                **grade_prediction(db_path, base_sql, gold_rows),
                initial_pool=pool,
            )
            v21_soft_rag_arm = dict(
                ra["v21_soft_rag"],
                **grade_prediction(db_path, base_sql, gold_rows),
                initial_pool=pool,
            )
        else:
            v21_rag_arm = dict(
                ra["v21_rag"],
                **grade_prediction(db_path, hard_sql_aligned, gold_rows),
                initial_pool=pool,
            )
            v21_soft_rag_arm = dict(
                ra["v21_soft_rag"],
                **grade_prediction(db_path, soft_sql_aligned, gold_rows),
                initial_pool=pool,
            )

    out_row = json.loads(json.dumps(rag_row))
    out_row["rag_meta"]["case_aligned"] = bool(case_edits)
    out_row["rag_meta"]["case_alignments"] = case_edits
    out_row["arms"]["direct_rag"] = direct_rag_arm
    out_row["arms"]["sc_rag"] = sc_rag_arm
    out_row["arms"]["v21_rag"] = v21_rag_arm
    out_row["arms"]["v21_soft_rag"] = v21_soft_rag_arm
    return out_row


def evaluate_question(
    q_item: dict[str, Any],
    prior_row: dict[str, Any],
    prior_soft_arm: dict[str, Any],
    schema: str,
    out_dir: Path,
    api_key: str,
    tracker: ApiCallTracker,
    align_case: bool = False,
) -> dict[str, Any]:
    qid = q_item["question_id"]
    db_id = q_item["db_id"]
    question = q_item["question"]
    evidence = q_item["evidence"]
    validate_pair(q_item, prior_row)

    db_path = resolve_db_path(db_id)
    gold = safe_execute(db_path, q_item["SQL"], max_steps=80000)
    assert gold["ok"] and gold["rows"]
    gold_rows = gold["rows"]

    prior_arms = prior_row["arms"]
    rag_info = retrieve_and_check_passthrough(
        db_id, question, prior_sc_samples=prior_arms["sc"]["samples"], top_k=6
    )

    part_path = out_dir / "verified_parts" / f"q_{qid}.json"
    if part_path.is_file():
        saved = load_json(part_path)
        if (
            saved.get("question") == question
            and saved.get("rag_meta", {}).get("dict_context") == rag_info["dict_context"]
            and set(saved.get("arms", {})) >= {"direct", "direct_rag", "sc_rag", "v21_rag", "v21_soft_rag", "oracle"}
        ):
            return saved

    # Zero-request pass-through when dict_context == "" (mathematically byte-identical prompts)
    if rag_info["passthrough"]:
        record = {
            "question_id": qid,
            "db_id": db_id,
            "difficulty": q_item.get("difficulty", ""),
            "question": question,
            "gold_evidence": evidence,
            "gold_sql": q_item["SQL"],
            "rag_meta": {
                "passthrough": True,
                "trigger": "none",
                "matched_fields": [],
                "dict_context": "",
            },
            "arms": {
                "direct": prior_arms["direct"],
                "direct_rag": prior_arms["direct"],
                "sc_rag": prior_arms["sc"],
                "v21_rag": prior_arms["ours"],
                "v21_soft_rag": prior_soft_arm,
                "oracle": prior_arms["oracle"],
            },
        }
        save_json(part_path, record)
        return record

    # Active dictionary RAG execution
    call_dir = out_dir / "calls" / str(qid)
    set_request_directory(call_dir)
    dict_context = rag_info["dict_context"]
    entries: list[DictEntry] = rag_info["entries"]

    def tracked_call(messages: list[dict[str, str]], temperature: float = 0.0, seed: int = 42) -> str:
        h = _payload_cache_hash(MODEL, messages, temperature=temperature, seed=seed)
        was_cached = (call_dir / f"{h}.json").is_file()
        res = chat_completion(
            SJTU_ENDPOINT,
            MODEL,
            messages,
            temperature=temperature,
            max_tokens=550,
            api_key=api_key,
            seed=seed,
        )
        tracker.record(was_cached)
        return res["content"]

    # 1. Direct + RAG (temperature=0, seed=42)
    direct_msgs = sql_gen_messages(schema, question, extra_context=dict_context)
    direct_sql = extract_sql(tracked_call(direct_msgs, temperature=0.0, seed=42))
    if align_case:
        direct_sql, _ = align_sql_literal_case(db_id, direct_sql, db_path)
    direct_rag_arm = dict(grade_prediction(db_path, direct_sql, gold_rows), turns=0)

    # 2. SC + RAG (K=4, sample 0 reuses direct_sql, samples 1..3 use temp=0.7, seeds 101..103)
    sc_samples = [direct_sql]
    for idx in range(1, 4):
        raw_s = tracked_call(direct_msgs, temperature=0.7, seed=100 + idx)
        s_sql = extract_sql(raw_s)
        if align_case:
            s_sql, _ = align_sql_literal_case(db_id, s_sql, db_path)
        sc_samples.append(s_sql)
    sc_rag_arm = run_self_consistency(db_path, "", "", "", "", saved=sc_samples)
    sc_rag_arm.update(grade_prediction(db_path, sc_rag_arm["sql"], gold_rows))

    # 3. Two-Level Disambiguation Gate (Level-1 dictionary self-disambiguation + Level-2 V2.1 clarify)
    pool = plan_with_dict(db_path, db_id, sc_rag_arm, question, schema, entries)
    base_sql = sc_rag_arm["sql"]

    if not pool["ask"]:
        stop_reason = "dict_self_disambig" if pool.get("dict_resolved_risks") else "default"
        no_turn_arm = dict(
            grade_prediction(db_path, base_sql, gold_rows),
            turns=0,
            dialogue=[],
            stop_reason=stop_reason,
            ambiguity_types=[],
            initial_pool=pool,
        )
        v21_rag_arm = no_turn_arm
        v21_soft_rag_arm = dict(no_turn_arm)
    else:
        diag = cluster_and_diff_hypotheses(db_path, pool["sqls"], False, True, pool["probes"])
        report = diag["ast_diff_report"]
        schema_with_dict = f"{schema}\n\n{dict_context}"
        ask = v21.ask_question(lambda m: tracked_call(m, 0.0, 42), schema_with_dict, question, pool, report)
        turn = simulate(lambda m: tracked_call(m, 0.0, 42), question, evidence, ask)

        sql_hard, reason_hard = resolve_with_dict(
            lambda m: tracked_call(m, 0.0, 42),
            db_path, schema, question, dict_context, base_sql, pool, report, turn,
            guarded=True, db_id=db_id, align_case=align_case,
        )
        if not turn["valid_reply"]:
            assert sql_hard == base_sql
        v21_rag_arm = dict(
            grade_prediction(db_path, sql_hard, gold_rows),
            turns=1,
            dialogue=[turn],
            stop_reason=reason_hard,
            initial_pool=pool,
            ambiguity_types=diag["ambiguity_types"],
            ast_diff_report=report,
        )

        sql_soft, reason_soft = resolve_with_dict(
            lambda m: tracked_call(m, 0.0, 42),
            db_path, schema, question, dict_context, base_sql, pool, report, turn,
            guarded=False, db_id=db_id, align_case=align_case,
        )
        if not turn["valid_reply"]:
            assert sql_soft == base_sql
        v21_soft_rag_arm = dict(
            grade_prediction(db_path, sql_soft, gold_rows),
            turns=1,
            dialogue=[turn],
            stop_reason=reason_soft,
            initial_pool=pool,
            ambiguity_types=diag["ambiguity_types"],
            ast_diff_report=report,
        )

    print(
        f"[Done] Q{qid:<4} ({db_id}) | fields={rag_info['matched_fields']} | "
        f"EX: Direct {prior_arms['direct']['ex']}->{direct_rag_arm['ex']}, "
        f"SC {prior_arms['sc']['ex']}->{sc_rag_arm['ex']}, "
        f"V2.1 {prior_arms['ours']['ex']}->{v21_rag_arm['ex']} (soft {v21_soft_rag_arm['ex']}) | "
        f"ask={pool['ask']} ({v21_rag_arm['stop_reason']})",
        flush=True,
    )

    record = {
        "question_id": qid,
        "db_id": db_id,
        "difficulty": q_item.get("difficulty", ""),
        "question": question,
        "gold_evidence": evidence,
        "gold_sql": q_item["SQL"],
        "rag_meta": {
            "passthrough": False,
            "trigger": rag_info["trigger"],
            "matched_fields": rag_info["matched_fields"],
            "dict_context": dict_context,
        },
        "arms": {
            "direct": prior_arms["direct"],
            "direct_rag": direct_rag_arm,
            "sc_rag": sc_rag_arm,
            "v21_rag": v21_rag_arm,
            "v21_soft_rag": v21_soft_rag_arm,
            "oracle": prior_arms["oracle"],
        },
    }
    save_json(part_path, record)
    return record


def build_paired_comparison(
    records: list[dict[str, Any]],
    prior_records: dict[int, dict[str, Any]],
    prior_soft_arms: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    n = len(records)
    pairs = [
        ("direct_vs_direct_rag", "Direct", "Direct+RAG",
         lambda r: prior_records[r["question_id"]]["arms"]["direct"],
         lambda r: r["arms"]["direct_rag"]),
        ("sc_vs_sc_rag", "SC", "SC+RAG",
         lambda r: prior_records[r["question_id"]]["arms"]["sc"],
         lambda r: r["arms"]["sc_rag"]),
        ("v21_vs_v21_rag", "V2.1 (硬护栏)", "V2.1+RAG (硬护栏)",
         lambda r: prior_records[r["question_id"]]["arms"]["ours"],
         lambda r: r["arms"]["v21_rag"]),
        ("v21_soft_vs_v21_soft_rag", "V2.1 (软约束)", "V2.1+RAG (软约束)",
         lambda r: prior_soft_arms[r["question_id"]],
         lambda r: r["arms"]["v21_soft_rag"]),
        ("v21_vs_v21_soft_rag", "V2.1 (无字典主方法)", "V2.1+RAG (软约束)",
         lambda r: prior_records[r["question_id"]]["arms"]["ours"],
         lambda r: r["arms"]["v21_soft_rag"]),
    ]

    summary_pairs: dict[str, Any] = {}
    for key, base_label, rag_label, fn_base, fn_rag in pairs:
        base_correct = sum(fn_base(r)["ex"] for r in records)
        rag_correct = sum(fn_rag(r)["ex"] for r in records)
        base_turns = sum(fn_base(r)["turns"] for r in records)
        rag_turns = sum(fn_rag(r)["turns"] for r in records)
        w2r_ids, r2w_ids, turn_saved_ids, turn_added_ids = [], [], [], []
        for r in records:
            qid = r["question_id"]
            b_arm, g_arm = fn_base(r), fn_rag(r)
            if b_arm["ex"] == 0 and g_arm["ex"] == 1:
                w2r_ids.append(qid)
            elif b_arm["ex"] == 1 and g_arm["ex"] == 0:
                r2w_ids.append(qid)
            if b_arm["turns"] > g_arm["turns"]:
                turn_saved_ids.append(qid)
            elif b_arm["turns"] < g_arm["turns"]:
                turn_added_ids.append(qid)
        summary_pairs[key] = {
            "base_label": base_label,
            "rag_label": rag_label,
            "base_correct": base_correct,
            "base_ex_pct": round(100.0 * base_correct / n, 2),
            "rag_correct": rag_correct,
            "rag_ex_pct": round(100.0 * rag_correct / n, 2),
            "delta_correct": rag_correct - base_correct,
            "delta_ex_pct": round(100.0 * (rag_correct - base_correct) / n, 2),
            "base_turns": base_turns,
            "rag_turns": rag_turns,
            "delta_turns": rag_turns - base_turns,
            "w_to_r": len(w2r_ids),
            "r_to_w": len(r2w_ids),
            "w_to_r_qids": w2r_ids,
            "r_to_w_qids": r2w_ids,
            "turn_saved_qids": turn_saved_ids,
            "turn_added_qids": turn_added_ids,
        }

    # Detailed per-question changes across any arm
    question_diffs = []
    for r in records:
        qid = r["question_id"]
        pr = prior_records[qid]["arms"]
        ps = prior_soft_arms[qid]
        ra = r["arms"]
        ex_before = (pr["direct"]["ex"], pr["sc"]["ex"], pr["ours"]["ex"], ps["ex"])
        ex_after = (ra["direct_rag"]["ex"], ra["sc_rag"]["ex"], ra["v21_rag"]["ex"], ra["v21_soft_rag"]["ex"])
        t_before = pr["ours"]["turns"]
        t_after = ra["v21_rag"]["turns"]
        if ex_before != ex_after or t_before != t_after:
            question_diffs.append({
                "question_id": qid,
                "db_id": r["db_id"],
                "difficulty": r["difficulty"],
                "question": r["question"],
                "matched_fields": r["rag_meta"]["matched_fields"],
                "passthrough": r["rag_meta"]["passthrough"],
                "ex_direct": f"{ex_before[0]} -> {ex_after[0]}",
                "ex_sc": f"{ex_before[1]} -> {ex_after[1]}",
                "ex_v21": f"{ex_before[2]} -> {ex_after[2]}",
                "ex_v21_soft": f"{ex_before[3]} -> {ex_after[3]}",
                "turns_v21": f"{t_before} -> {t_after}",
                "v21_stop_before": pr["ours"].get("stop_reason"),
                "v21_stop_after": ra["v21_rag"].get("stop_reason"),
                "v21_soft_stop_after": ra["v21_soft_rag"].get("stop_reason"),
                "sc_votes_before": pr["sc"].get("votes"),
                "sc_votes_after": ra["sc_rag"].get("votes"),
                "sql_v21_before": pr["ours"]["sql"],
                "sql_v21_after": ra["v21_rag"]["sql"],
                "sql_v21_soft_after": ra["v21_soft_rag"]["sql"],
            })

    return {
        "num_questions": n,
        "triggered_questions": sum(not r["rag_meta"]["passthrough"] for r in records),
        "passthrough_questions": sum(r["rag_meta"]["passthrough"] for r in records),
        "paired_groups": summary_pairs,
        "changed_questions": question_diffs,
    }


def run_sub_script(script_name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "scripts" / f"{script_name}.py"), *args],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Verify setup and pass-through counts with 0 API calls")
    parser.add_argument(
        "--align-case",
        action="store_true",
        help="Apply deterministic SQLite COLLATE NOCASE literal alignment (outputs to *_dict_rag_case_align)",
    )
    args = parser.parse_args()

    # Load static dictionaries first (enforces anti-leakage assertions)
    dicts = load_all_dictionaries()
    assert len(dicts) == 11

    split = args.split
    questions = load_json(PROJECT_ROOT / "data" / "splits" / f"{split}_set.json")
    schemas = load_json(PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json")
    v21_dir = RESULTS_DIR / f"{split}_qwen38_v2_1"
    prior_list = load_json(v21_dir / "records.json")
    prior_records = {r["question_id"]: r for r in prior_list}
    assert len(questions) == len(prior_records) == (30 if split == "dev" else 240)

    ablate_soft_path = RESULTS_DIR / "test_v2_1_ablate_no_conservative" / "records.json"
    ablate_soft_records = (
        {r["question_id"]: r for r in load_json(ablate_soft_path)}
        if split == "test" and ablate_soft_path.is_file()
        else None
    )
    prior_soft_arms = {
        q["question_id"]: reconstruct_baseline_v21_soft(
            prior_records[q["question_id"]], schemas[q["db_id"]], v21_dir, ablate_soft_records
        )
        for q in questions
    }

    if args.dry_run:
        hits = sum(
            not retrieve_and_check_passthrough(
                q["db_id"], q["question"], prior_records[q["question_id"]]["arms"]["sc"]["samples"]
            )["passthrough"]
            for q in questions
        )
        print(
            f"[Dry-Run OK] split={split}, total={len(questions)}, "
            f"rag_hits={hits}, zero_call_passthrough={len(questions) - hits}, "
            f"prior_v21_soft_correct={sum(a['ex'] for a in prior_soft_arms.values())}/{len(questions)}"
        )
        return

    base_rag_dir = RESULTS_DIR / f"{split}_qwen38_dict_rag"
    out_dir = RESULTS_DIR / (f"{split}_qwen38_dict_rag_case_align" if args.align_case else f"{split}_qwen38_dict_rag")
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = ApiCallTracker()
    t0 = time.monotonic()

    if args.align_case and (base_rag_dir / "records.json").is_file():
        cached_rag_rows = {r["question_id"]: r for r in load_json(base_rag_dir / "records.json")}
        assert len(cached_rag_rows) == len(questions)
        records = [
            replay_case_aligned_question(q, cached_rag_rows[q["question_id"]], schemas[q["db_id"]])
            for q in questions
        ]
    else:
        api_key = load_sjtu_key()

        def worker(q_item: dict[str, Any]) -> dict[str, Any]:
            qid = q_item["question_id"]
            return evaluate_question(
                q_item=q_item,
                prior_row=prior_records[qid],
                prior_soft_arm=prior_soft_arms[qid],
                schema=schemas[q_item["db_id"]],
                out_dir=out_dir,
                api_key=api_key,
                tracker=tracker,
                align_case=args.align_case,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, q) for q in questions]
            try:
                records = [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    elapsed_sec = round(time.monotonic() - t0, 1)
    save_json(out_dir / "records.json", records)

    paired = build_paired_comparison(records, prior_records, prior_soft_arms)
    save_json(out_dir / "paired_comparison.json", paired)

    meta = {
        "model": MODEL,
        "endpoint": SJTU_ENDPOINT,
        "split": split,
        "num_questions": len(records),
        "triggered_rag_questions": paired["triggered_questions"],
        "passthrough_zero_call_questions": paired["passthrough_questions"],
        "live_http_api_calls": tracker.live_http_calls,
        "local_cache_hits": tracker.cache_hits,
        "elapsed_seconds": elapsed_sec,
        "elapsed_minutes": round(elapsed_sec / 60.0, 2),
        "arms": list(records[0]["arms"].keys()),
        "align_case": args.align_case,
        "case_aligned_questions": sum(bool(r["rag_meta"].get("case_aligned")) for r in records),
        "baseline_source": base_rag_dir.name if args.align_case else v21_dir.name,
    }
    save_json(out_dir / "meta.json", meta)

    run_sub_script("analyze_results", str(out_dir / "records.json"))
    run_sub_script("audit_simulator", str(out_dir))

    print(f"\n=== Paired Comparison ({split}, N={len(records)}, API calls={tracker.live_http_calls}, elapsed={elapsed_sec}s) ===")
    print("| Group Pair | No-Dict Correct (EX) | +Dict RAG Correct (EX) | Delta | Turns (Before -> After) | W->R | R->W |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for info in paired["paired_groups"].values():
        print(
            f"| {info['base_label']} vs {info['rag_label']} | "
            f"{info['base_correct']}/{len(records)} ({info['base_ex_pct']:.2f}%) | "
            f"{info['rag_correct']}/{len(records)} ({info['rag_ex_pct']:.2f}%) | "
            f"{info['delta_correct']:+d} ({info['delta_ex_pct']:+.2f}%) | "
            f"{info['base_turns']} -> {info['rag_turns']} ({info['delta_turns']:+d}) | "
            f"{info['w_to_r']} {info['w_to_r_qids']} | "
            f"{info['r_to_w']} {info['r_to_w_qids']} |"
        )


if __name__ == "__main__":
    main()
