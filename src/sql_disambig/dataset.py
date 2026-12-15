"""[Member A] Dataset loading, Gold SQL validation, and stratified Dev/Test splitting."""

from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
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
) -> dict[str, Any]:
    """Filter valid questions with non-empty `evidence` and create stratified Dev/Test splits."""
    strata = defaultdict(list)
    over_budget = []
    seen = set()
    for q in sorted(questions, key=lambda item: item["question_id"]):
        if q["question_id"] in seen:
            raise ValueError(f"Duplicate question_id: {q['question_id']}")
        seen.add(q["question_id"])
        if not (q.get("evidence") or "").strip():
            continue
        db_path = data_dir / "databases" / f"{q['db_id']}.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(db_path)
        result = safe_execute(db_path, q["SQL"], max_steps=60000)
        if result["ok"] and result["rows"]:
            strata[q["db_id"], q["difficulty"]].append(q)
        elif result["error"] == "interrupted":
            # Count valid but slow official queries separately from runnable samples.
            uri = db_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                conn.execute("PRAGMA query_only = ON")
                conn.execute("PRAGMA cache_size = -262144")
                if conn.execute(q["SQL"]).fetchone() is not None:
                    over_budget.append(q["question_id"])

    valid_count = sum(map(len, strata.values()))
    if valid_count < dev_size + test_size:
        raise ValueError(f"Only {valid_count} valid questions for {dev_size + test_size} slots")

    rng = random.Random(seed)
    for group in strata.values():
        rng.shuffle(group)

    def sample(size: int) -> list[dict[str, Any]]:
        # Fill underrepresented databases first, then difficulties and joint cells.
        db_counts = Counter()
        level_counts = Counter()
        cell_counts = Counter()
        selected = []
        for _ in range(size):
            available = [key for key, items in strata.items() if items]
            key = min(available, key=lambda cell: (
                db_counts[cell[0]], level_counts[cell[1]], cell_counts[cell], rng.random()
            ))
            selected.append(strata[key].pop())
            db_counts[key[0]] += 1
            level_counts[key[1]] += 1
            cell_counts[key] += 1
        # Correct residual difficulty imbalance without changing database totals.
        while level_counts and max(level_counts.values()) - min(level_counts.values()) > 1:
            high = max(level_counts, key=level_counts.get)
            low = min(level_counts, key=level_counts.get)
            for i, item in enumerate(selected):
                db = item["db_id"]
                if item["difficulty"] == high and strata.get((db, low)):
                    strata[db, high].append(item)
                    selected[i] = strata[db, low].pop()
                    level_counts[high] -= 1
                    level_counts[low] += 1
                    break
            else:
                break
        return sorted(selected, key=lambda q: q["question_id"])

    dev = sample(dev_size)
    test = sample(test_size)
    assert {q["question_id"] for q in dev}.isdisjoint(q["question_id"] for q in test)
    assert all((data_dir / "databases" / f"{q['db_id']}.sqlite").is_file() for q in dev + test)
    return {
        "dev": dev, "test": test,
        "valid_count": valid_count + len(over_budget),
        "eligible_count": valid_count,
        "over_budget_ids": over_budget,
    }
