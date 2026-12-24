"""Offline unit tests and Dev(30) / Test(240) trigger & API request budget estimator for dict_rag.py.

0 API calls. Verifies:
1. Anti-leakage path assertions reject question/evidence/SQL files.
2. Dirty CSV recovery (`financial.account.frequency`, `toxicology.molecule.label`, etc.).
3. Byte-for-byte prompt identity when `dict_context == ""`.
4. Strict Top-6 cap and empty-string return on non-matching queries.
5. Level-1 dictionary self-disambiguation gate (`4:0` / `3:1` defined short codes vs `2:2` / thresholds).
6. Exact dictionary hit rates and API request / runtime estimates on `dev_set.json` (30) and `test_set.json` (240).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sql_disambig.baselines import sql_gen_messages  # noqa: E402
from sql_disambig.dataset import resolve_db_path  # noqa: E402
from sql_disambig.dict_rag import (  # noqa: E402
    align_sql_literal_case,
    assert_safe_dictionary_source,
    format_dict_context,
    get_db_dictionary,
    load_all_dictionaries,
    plan_with_dict,
    resolve_dict_code_casing,
    retrieve_and_check_passthrough,
    retrieve_dict_entries,
)


def test_anti_leakage_assertions() -> None:
    for forbidden in [
        PROJECT_ROOT / "data" / "splits" / "dev_set.json",
        PROJECT_ROOT / "data" / "splits" / "test_set.json",
        PROJECT_ROOT / "data" / "splits" / "holdout_set.json",
        PROJECT_ROOT / "data" / "raw" / "mini_dev_2025_sqlite.json",
        PROJECT_ROOT / "results" / "dev_qwen38_v2_1" / "records.json",
        PROJECT_ROOT / "results" / "test_qwen38_v2_1" / "base.json",
        PROJECT_ROOT / "outside.csv",
    ]:
        try:
            assert_safe_dictionary_source(forbidden)
        except PermissionError:
            continue
        raise AssertionError(f"Expected PermissionError for forbidden path: {forbidden}")
    assert_safe_dictionary_source(PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json")
    assert_safe_dictionary_source(PROJECT_ROOT / "data" / "dictionaries" / "financial" / "loan.csv")


def test_dirty_csv_and_key_fields() -> None:
    dicts = load_all_dictionaries()
    assert len(dicts) == 11

    fin = get_db_dictionary("financial")
    freq = fin.all_entries[("account", "frequency")]
    assert "POPLATEK MESICNE" in freq.value_description and "weekly issuance" in freq.value_description
    assert "POPLATEK TYDNE" in freq.defined_codes

    status = fin.all_entries[("loan", "status")]
    assert {"A", "B", "C", "D"} <= set(status.defined_codes)

    sch = get_db_dictionary("california_schools")
    virt = sch.all_entries[("schools", "virtual")]
    assert {"F", "V", "C", "N", "P"} <= set(virt.defined_codes)

    throm = get_db_dictionary("thrombosis_prediction")
    th = throm.all_entries[("examination", "thrombosis")]
    assert {"0", "1", "2", "3"} <= set(th.defined_codes)
    plt_entry = throm.all_entries[("laboratory", "plt")]
    assert "100 < N < 400" in plt_entry.value_description

    tox = get_db_dictionary("toxicology")
    mol_label = tox.all_entries[("molecule", "label")]
    assert "carcinogenic" in mol_label.value_description
    assert {"+", "-"} <= set(mol_label.defined_codes)
    assert tox.all_entries[("molecule", "molecule_id")].value_description == ""


def test_retrieval_precision_and_prompt_equivalence() -> None:
    schemas = json.loads((PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json").read_text(encoding="utf-8"))

    # Byte-for-byte identity when extra_context == ""
    for db_id, ddl in schemas.items():
        q = "Count all rows."
        assert sql_gen_messages(ddl, q) == sql_gen_messages(ddl, q, extra_context="")

    # High-confidence positive hits (<= Top-6)
    e_fin = retrieve_dict_entries("financial", "How many accounts with weekly issuance have unpaid loans?")
    cols_fin = {(e.table.lower(), e.column.lower()) for e in e_fin}
    assert ("account", "frequency") in cols_fin and ("loan", "status") in cols_fin
    assert 1 <= len(e_fin) <= 6

    e_cal = retrieve_dict_entries("california_schools", "How many exclusively virtual charter schools are there?")
    cols_cal = {(e.table.lower(), e.column.lower()) for e in e_cal}
    assert ("schools", "virtual") in cols_cal
    assert 1 <= len(e_cal) <= 6

    e_med = retrieve_dict_entries("thrombosis_prediction", "List female patients with abnormal platelet levels and severe thrombosis.")
    cols_med = {(e.table.lower(), e.column.lower()) for e in e_med}
    assert ("laboratory", "plt") in cols_med and ("examination", "thrombosis") in cols_med
    assert 1 <= len(e_med) <= 6

    # Strict threshold: non-matching queries MUST return empty list / ""
    for db_id, plain_q in [
        ("debit_card_specializing", "How many customers use EUR currency in the SME segment?"),
        ("formula_1", "List all circuit names located in Malaysia."),
        ("california_schools", "What is the highest average math score in Los Angeles county?"),
    ]:
        res = retrieve_dict_entries(db_id, plain_q)
        assert res == [] and format_dict_context(res) == "", f"Expected empty retrieval for {db_id}: {plain_q}, got {res}"


def test_level1_self_disambiguation_gate() -> None:
    schemas = json.loads((PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json").read_text(encoding="utf-8"))
    fin_db = resolve_db_path("financial")
    q_loan = "How many unpaid finished loans are there?"
    entries = retrieve_dict_entries("financial", q_loan)

    # 4:0 consensus on defined short code 'B' -> Level-1 self-disambiguation releases without asking
    sc_4_0 = {
        "sql": "SELECT COUNT(*) FROM loan WHERE status = 'B'",
        "samples": ["SELECT COUNT(*) FROM loan WHERE status = 'B'"] * 4,
        "votes": [4],
    }
    plan_ok = plan_with_dict(fin_db, "financial", sc_4_0, q_loan, schemas["financial"], entries)
    assert plan_ok["ask"] is False and "implicit_code" in plan_ok["dict_resolved_risks"]

    # 2:2 split -> MUST still trigger Level-2 clarification
    sc_2_2 = {
        "sql": "SELECT COUNT(*) FROM loan WHERE status = 'B'",
        "samples": [
            "SELECT COUNT(*) FROM loan WHERE status = 'B'",
            "SELECT COUNT(*) FROM loan WHERE status = 'B'",
            "SELECT COUNT(*) FROM loan WHERE status = 'D'",
            "SELECT COUNT(*) FROM loan WHERE status = 'D'",
        ],
        "votes": [2, 2],
    }
    plan_split = plan_with_dict(fin_db, "financial", sc_2_2, q_loan, schemas["financial"], entries)
    assert plan_split["ask"] is True


def test_physical_case_alignment() -> None:
    # 1. Dictionary-level casing drift detection (`legalities.csv` documents lowercase `banned/legal/restricted`)
    remap = resolve_dict_code_casing("card_games", "legalities", "status", ["banned", "legal", "restricted"])
    assert remap == {"banned": "Banned", "legal": "Legal", "restricted": "Restricted"}, remap

    # 2. SQL literal case alignment on drifted dictionary code (`banned` -> `Banned`)
    sql_cg = (
        "SELECT COUNT(*) FROM cards AS c JOIN legalities AS l ON c.uuid = l.uuid "
        "WHERE l.status = 'banned' AND c.borderColor = 'white'"
    )
    aligned_cg, edits_cg = align_sql_literal_case("card_games", sql_cg)
    assert "'Banned'" in aligned_cg and "'white'" in aligned_cg
    assert edits_cg == [{"field": "legalities.status", "from": "banned", "to": "Banned"}]

    # 3. SQL literal case alignment on dirty DB capitalization (`East Bohemia` -> `east Bohemia`)
    sql_fin = "SELECT COUNT(*) FROM district WHERE A3 = 'East Bohemia'"
    aligned_fin, edits_fin = align_sql_literal_case("financial", sql_fin)
    assert "'east Bohemia'" in aligned_fin
    assert edits_fin == [{"field": "district.A3", "from": "East Bohemia", "to": "east Bohemia"}]

    # 4. Safety check: already valid values and unknown values remain untouched
    sql_ok = "SELECT COUNT(*) FROM account WHERE frequency = 'POPLATEK PO OBRATU' OR frequency = 'UNKNOWN_CODE'"
    aligned_ok, edits_ok = align_sql_literal_case("financial", sql_ok)
    assert aligned_ok == sql_ok and edits_ok == []


def estimate_split(split: str) -> dict:
    questions = json.loads((PROJECT_ROOT / "data" / "splits" / f"{split}_set.json").read_text(encoding="utf-8"))
    v21_dir = PROJECT_ROOT / "results" / f"{split}_qwen38_v2_1"
    v21_records = {
        r["question_id"]: r
        for r in json.loads((v21_dir / "records.json").read_text(encoding="utf-8"))
    }
    assert len(questions) == len(v21_records)

    by_db_total = Counter()
    by_db_hit = Counter()
    triggers = Counter()
    hit_examples = []

    for q in questions:
        qid = q["question_id"]
        db_id = q["db_id"]
        by_db_total[db_id] += 1
        prior_sc = v21_records[qid]["arms"]["sc"]["samples"]
        info = retrieve_and_check_passthrough(db_id, q["question"], prior_sc_samples=prior_sc)
        triggers[info["trigger"]] += 1
        if not info["passthrough"]:
            by_db_hit[db_id] += 1
            hit_examples.append({
                "question_id": qid,
                "db_id": db_id,
                "trigger": info["trigger"],
                "matched_fields": info["matched_fields"],
                "question": q["question"],
            })

    n_total = len(questions)
    n_hit = len(hit_examples)
    n_pass = n_total - n_hit

    # Request estimation per triggered question:
    # - 1 call for direct_rag + 3 calls for sc_rag (first sample reuses direct_rag) = 4 calls
    # - Suppose ~35% of triggered questions still enter Level-2 clarification:
    #   each clarifying question takes 2 calls (ask_question + simulate), plus ~35% valid reply * 1 resolve call = ~2.35 calls
    #   (v21_soft_rag reuses the exact same dialogue and shares the exact same resolve cache unless guarded short-circuited on candidate/join_edit, adding ~0.05 call/hit)
    base_gen_calls = 4 * n_hit
    est_clarify_q = round(0.35 * n_hit)
    est_clarify_calls = round(est_clarify_q * 2.45)
    est_total_calls_low = base_gen_calls + round(0.25 * n_hit * 2.3)
    est_total_calls_mid = base_gen_calls + est_clarify_calls
    est_total_calls_high = base_gen_calls + round(0.45 * n_hit * 2.6)

    # SJTU gateway paces 1 request every 6.2s across workers
    return {
        "split": split,
        "total_questions": n_total,
        "passthrough_zero_call_questions": n_pass,
        "triggered_rag_questions": n_hit,
        "trigger_rate_pct": round(100.0 * n_hit / n_total, 2),
        "triggers": dict(triggers),
        "by_db": {
            db: {"hit": by_db_hit[db], "total": by_db_total[db]}
            for db in sorted(by_db_total)
        },
        "estimated_api_calls": {
            "gen_calls_exact": base_gen_calls,
            "range_low": est_total_calls_low,
            "midpoint": est_total_calls_mid,
            "range_high": est_total_calls_high,
        },
        "estimated_minutes_at_6_2s_pacing": {
            "range_low": round(est_total_calls_low * 6.2 / 60.0, 1),
            "midpoint": round(est_total_calls_mid * 6.2 / 60.0, 1),
            "range_high": round(est_total_calls_high * 6.2 / 60.0, 1),
        },
        "hit_questions": hit_examples,
    }


def main() -> None:
    test_anti_leakage_assertions()
    test_dirty_csv_and_key_fields()
    test_retrieval_precision_and_prompt_equivalence()
    test_level1_self_disambiguation_gate()
    test_physical_case_alignment()
    print("[PASS] All offline unit tests passed (anti-leakage, dirty CSV repair, precision, Level-1 gate, case alignment).")

    dev_est = estimate_split("dev")
    test_est = estimate_split("test")

    for est in (dev_est, test_est):
        print(f"\n=== Split: {est['split']} ({est['total_questions']} questions) ===")
        print(f"  Zero-request pass-through : {est['passthrough_zero_call_questions']} / {est['total_questions']}")
        print(f"  Triggered dictionary RAG  : {est['triggered_rag_questions']} / {est['total_questions']} ({est['trigger_rate_pct']}%)")
        print(f"  Trigger breakdown         : {est['triggers']}")
        print(f"  Estimated API calls       : {est['estimated_api_calls']['midpoint']} (range {est['estimated_api_calls']['range_low']}~{est['estimated_api_calls']['range_high']}, incl. {est['estimated_api_calls']['gen_calls_exact']} Direct/SC calls)")
        print(f"  Estimated wall-clock time : ~{est['estimated_minutes_at_6_2s_pacing']['midpoint']} min (range {est['estimated_minutes_at_6_2s_pacing']['range_low']}~{est['estimated_minutes_at_6_2s_pacing']['range_high']} min @ 6.2s/req)")
        print("  By DB (hit / total):")
        for db, st in est["by_db"].items():
            print(f"    {db:<25}: {st['hit']:>2} / {st['total']:>2}")

    print("\n--- Dev(30) Triggered Questions Preview ---")
    for item in dev_est["hit_questions"]:
        print(f"  Q{item['question_id']} [{item['db_id']}] ({item['trigger']}) -> {item['matched_fields']}")
        print(f"    {item['question']}")


if __name__ == "__main__":
    main()
