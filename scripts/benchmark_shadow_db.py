"""Paired dev-only SQLite trials. No inference or network calls."""
import json
import sys
import time
from contextlib import closing
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sql_disambig.ast_mutator import generate_ast_counterfactuals
from sql_disambig.executor import safe_execute, result_signature, is_empty_or_null_result
from sql_disambig.shadow_db import build_shadow_sqlite, quote


def trial(target, sql):
    start = time.perf_counter()
    result = safe_execute(target, sql, max_steps=60000)
    elapsed = (time.perf_counter() - start) * 1000
    if not result["ok"]:
        raise RuntimeError(f"{result['error']}: {sql}")
    return elapsed, result_signature(result["rows"]), not is_empty_or_null_result(result["rows"])


def benchmark(db, questions, repeats=3):
    path = ROOT / "data/databases" / f"{db}.sqlite"
    conn, stats = build_shadow_sqlite(path)
    timings = [[], []]
    retained = eligible = agreements = pairs = 0
    details = []
    with closing(conn):
        enums = {}
        for table in stats["tables"]:
            for col in conn.execute(f"PRAGMA table_info({quote(table)})"):
                field = quote(col[1])
                vals = [r[0] for r in conn.execute(
                    f"SELECT DISTINCT {field} FROM {quote(table)} WHERE {field} IS NOT NULL LIMIT 21")]
                if 2 <= len(vals) <= 20 and all(isinstance(v, str) for v in vals):
                    enums[f"{table}.{col[1]}".lower()] = vals
        for q in questions:
            sqls = [q["SQL"]] + generate_ast_counterfactuals(q["SQL"], q["question"], enums)
            signatures = [set(), set()]
            for sql in sqls:
                for i in range(repeats):
                    results = {}
                    for j in ([0, 1] if i % 2 == 0 else [1, 0]):
                        elapsed, sig, nonempty = trial((path, conn)[j], sql)
                        timings[j].append(elapsed)
                        results[j] = nonempty
                        if not i:
                            signatures[j].add(sig)
                    if not i and results[0]:
                        eligible += 1
                        retained += int(results[1])
            conflicts = [len(s) > 1 for s in signatures]
            if len(sqls) > 1:
                pairs += 1
                agreements += int(conflicts[0] == conflicts[1])
            details.append(dict(id=q["question_id"], queries=len(sqls), conflicts=conflicts))
    full, shadow = map(mean, timings)
    return dict(build_ms=stats["build_ms"], full_ms=full, shadow_ms=shadow, speedup=full/shadow,
                repeats=repeats, retained=retained, nonempty=eligible, retention=retained/eligible if eligible else None,
                agreements=agreements, comparable=pairs, agreement=agreements/pairs if pairs else None, details=details)


if __name__ == "__main__":
    questions = json.loads((ROOT / "data/splits/dev_set.json").read_bytes())
    summary = {}
    for name in ("financial", "european_football_2", "codebase_community", "card_games"):
        summary[name] = benchmark(name, [q for q in questions if q["db_id"] == name])
        print(name, summary[name], flush=True)
    dest = ROOT / "results/shadow_benchmark"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
