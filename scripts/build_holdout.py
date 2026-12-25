"""Reproduce eligibility without rewriting the original splits."""
import hashlib
import json
from collections import Counter
from unittest.mock import patch

from run_dict_rag import PROJECT_ROOT, load_json, save_json
from sql_disambig import dataset

S = PROJECT_ROOT / "data/splits"


def verify():
    m = load_json(S / "manifest.json")
    used = {518, 701}
    for name, n in [('dev', 30), ('test', 240), ('holdout', 226)]:
        if name not in m and name == 'holdout':
            break
        p = S / f"{name}_set.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == m[name]["sha256"]
        ids = [q["question_id"] for q in load_json(p)]
        assert len(set(ids)) == len(ids) == n == m[name]["count"]
        assert used.isdisjoint(ids)
        used.update(ids)
    return m


if __name__ == "__main__":
    m = verify()
    eligible = []
    execute = dataset.safe_execute

    def capture(db, sql, **kwargs):
        result = execute(db, sql, **kwargs)
        eligible.append(result["ok"] and bool(result["rows"]))
        return result

    raw = sorted(load_json(S.parent / "raw/mini_dev_2025_sqlite.json"),
                 key=lambda q: q["question_id"])
    with patch.object(dataset, "safe_execute", capture):
        splits = dataset.build_frozen_splits(raw, seed=m["seed"])
    assert splits["over_budget_ids"] == [518, 701]
    used = set()
    for name in ("dev", "test"):
        assert splits[name] == load_json(S / m[name]["file"])
        used.update(q["question_id"] for q in splits[name])
    rows = [q for q in raw if (q.get("evidence") or "").strip()]
    rows = [q for q, ok in zip(rows, eligible, strict=True)
            if ok and q["question_id"] not in used]
    assert 30 + 240 + len(rows) == splits["eligible_count"] == 496
    p = S / "holdout_set.json"
    if p.exists():
        assert load_json(p) == rows
    else:
        save_json(p, rows)
    info = dict(count=len(rows), by_db=Counter(q["db_id"] for q in rows),
                by_difficulty=Counter(q["difficulty"] for q in rows),
                file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert len(info["by_db"]) == 11 and len(info["by_difficulty"]) == 3
    assert m.setdefault("holdout", info) == info
    save_json(S / "manifest.json", m)
    print(verify()["holdout"])
