"""[Member A] Dataset loading, Gold SQL validation, and stratified Dev/Test splitting."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .executor import safe_execute

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def load_questions_and_schemas(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load BIRD Mini-Dev (2025-07-04 classic release) questions and official SQLite schemas."""
    q_path = data_dir / "raw" / "mini_dev_2025_sqlite.json"
    s_path = data_dir / "raw" / "schemas_sqlite.json"
    if not q_path.exists() or not s_path.exists():
        # Fallback to PoC directory if scripts/download_bird_minidev.py hasn't been run yet
        poc_data = PROJECT_ROOT / "disambig_poc" / "data"
        q_path = poc_data / "mini_dev_2025_sqlite.json"
        s_path = poc_data / "schemas_sqlite.json"
    questions = json.loads(q_path.read_text(encoding="utf-8"))
    schemas = json.loads(s_path.read_text(encoding="utf-8"))
    return questions, schemas


def resolve_db_path(db_id: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Locate `.sqlite` file in `data/databases/` or fallback `disambig_poc/data/databases/`."""
    primary = data_dir / "databases" / f"{db_id}.sqlite"
    if primary.exists():
        return primary
    fallback = PROJECT_ROOT / "disambig_poc" / "data" / "databases" / f"{db_id}.sqlite"
    return fallback


def build_frozen_splits(
    questions: list[dict[str, Any]],
    data_dir: Path = DEFAULT_DATA_DIR,
    dev_size: int = 30,
    test_size: int = 240,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    """Filter valid questions with non-empty `evidence` and create stratified Dev/Test splits."""
    valid_by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in sorted(questions, key=lambda x: x["question_id"]):
        if not (q.get("evidence") or "").strip():
            continue
        db_path = resolve_db_path(q["db_id"], data_dir)
        if not db_path.exists():
            continue
        res = safe_execute(db_path, q["SQL"], max_steps=60000)
        if res["ok"] and len(res["rows"]) > 0:
            valid_by_db[q["db_id"]].append(q)

    rng = random.Random(seed)
    dev_set: list[dict[str, Any]] = []
    pool_remaining: list[dict[str, Any]] = []

    dbs = sorted(valid_by_db.keys())
    per_db_dev = max(1, dev_size // max(1, len(dbs)))
    for db in dbs:
        items = list(valid_by_db[db])
        rng.shuffle(items)
        dev_set.extend(items[:per_db_dev])
        pool_remaining.extend(items[per_db_dev:])

    rng.shuffle(pool_remaining)
    while len(dev_set) < dev_size and pool_remaining:
        dev_set.append(pool_remaining.pop(0))

    test_set = sorted(pool_remaining[:test_size], key=lambda x: x["question_id"])
    dev_set = sorted(dev_set, key=lambda x: x["question_id"])
    return {"dev": dev_set, "test": test_set}
