"""Run and score the paired Chinook Text-to-SQL pilot with a local model."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Chinook_Sqlite.sqlite"
WORLDS = ("base", "split_and_failed", "refund_and_period")
CONDITIONS = ("schema", "schema_and_policy")
MODEL = "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M"
MAX_TOKENS = 240
ALLOWED_TABLES = {"customer", "invoice", "invoiceline", "track", "genre", "payment", "refund"}


def iso(value):
    return value.isoformat(sep=" ", timespec="seconds")


def make_database(world):
    database = sqlite3.connect(":memory:")
    with sqlite3.connect(DATA.as_uri() + "?mode=ro", uri=True) as source:
        source.backup(database)
    database.executescript("""
        CREATE TABLE Payment (
            PaymentId INTEGER PRIMARY KEY,
            InvoiceId INTEGER NOT NULL REFERENCES Invoice(InvoiceId),
            PaidAt TEXT NOT NULL, Amount NUMERIC NOT NULL, Status TEXT NOT NULL
        );
        CREATE TABLE Refund (
            RefundId INTEGER PRIMARY KEY,
            InvoiceId INTEGER NOT NULL REFERENCES Invoice(InvoiceId),
            RefundAt TEXT NOT NULL, Amount NUMERIC NOT NULL, Status TEXT NOT NULL
        );
    """)
    for invoice, customer, date, total in database.execute(
        "SELECT InvoiceId, CustomerId, InvoiceDate, Total FROM Invoice"
    ):
        issued = datetime.fromisoformat(date)
        total_cents = round(total * 100)
        paid = issued
        if world == "refund_and_period" and invoice % 7 == 0:
            paid += timedelta(days=5)
        if world == "refund_and_period" and invoice % 19 == 0:
            paid = datetime(2009, 6, 30, 23, 59, 59)

        payments = [(paid, total_cents, "settled")]
        if world == "split_and_failed" and invoice % 5 == 0:
            half = total_cents // 2
            payments = [
                (paid, half, "settled"),
                (paid + timedelta(days=1), total_cents - half, "settled")
            ]
        elif world != "base" and invoice % 11 == 0:
            payments = [(paid, total_cents, "failed")]
        elif world != "base" and invoice % 7 == 0:
            half = total_cents // 2
            payments = [(paid, half, "settled"), (paid, total_cents - half, "pending")]

        database.executemany(
            "INSERT INTO Payment (InvoiceId, PaidAt, Amount, Status) VALUES (?, ?, ?, ?)",
            [(invoice, iso(at), cents / 100, status) for at, cents, status in payments],
        )
        if world == "base":
            continue

        settled = sum(cents for _, cents, status in payments if status == "settled")
        refunds = []
        if settled and (invoice % 13 == 0 or (world == "refund_and_period" and customer == 1)):
            half = settled // 2
            refunds.extend([(half, "completed"), (settled - half, "completed")])
        elif settled and invoice % 4 == 0:
            refunds.append((settled // 3, "completed"))
        if invoice % 6 == 0:
            refunds.append((total_cents, "pending"))
        if invoice % 17 == 0:
            refunds.append((total_cents, "rejected"))

        refund_date = max(at for at, _, _ in payments) + timedelta(days=4)
        database.executemany(
            "INSERT INTO Refund (InvoiceId, RefundAt, Amount, Status) VALUES (?, ?, ?, ?)",
            [(invoice, iso(refund_date), cents / 100, status) for cents, status in refunds],
        )
        if invoice % 27 == 0:
            database.execute("UPDATE Invoice SET BillingCountry = 'Japan' WHERE InvoiceId = ?", (invoice,))
        elif world == "refund_and_period" and invoice % 29 == 0:
            database.execute("UPDATE Invoice SET BillingCountry = NULL WHERE InvoiceId = ?", (invoice,))

    database.commit()
    database.execute("PRAGMA query_only = ON")
    return database


def authorize(action, first, second, _schema, _source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and first.lower() in ALLOWED_TABLES:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second.lower() != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def extract_sql(response):
    raw = response.strip()
    fence = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\s*```", raw, re.IGNORECASE | re.DOTALL)
    sql = fence[1].strip() if fence else raw
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise ValueError("expected a single SELECT or WITH statement")
    return sql


def execute(database, sql):
    ticks = itertools.count()
    # COUNT(*) can report an empty-column read for both a CTE and a real
    # table. Exclude all catalog objects before allowing the CTE case.
    objects = {name.lower() for (name,) in database.execute(
        "SELECT name FROM sqlite_master UNION SELECT name FROM sqlite_temp_master"
    )} | {"sqlite_master", "sqlite_temp_master", "sqlite_schema", "sqlite_temp_schema"}
    def check(action, first, second, schema, source):
        if (action == sqlite3.SQLITE_READ and schema is None and second == ""
                and first.lower() not in objects):
            return sqlite3.SQLITE_OK
        return authorize(action, first, second, schema, source)
    database.set_authorizer(check)
    database.set_progress_handler(lambda: next(ticks) >= 3000, 1000)
    try:
        cursor = database.execute(sql)
        return cursor.fetchmany(1001)
    finally:
        database.set_progress_handler(None, 0)
        database.set_authorizer(None)


def same_rows(predicted, expected):
    if len(predicted) != len(expected):
        return False
    for a_row, b_row in zip(predicted, expected):
        if len(a_row) != len(b_row):
            return False
        for actual, target in zip(a_row, b_row):
            if isinstance(actual, (int, float)) and isinstance(target, (int, float)):
                if not math.isclose(actual, target, rel_tol=0, abs_tol=0.005000001):
                    return False
            elif actual != target:
                return False
    return True


def prompt_messages(question, condition, config):
    sections = ["Schema\n" + config["schema"]]
    if condition == "schema_and_policy":
        sections.append("Business glossary\n" + "\n".join(config["policies"]))
    sections.append("Question\n" + question["question"])
    return [
        {"role": "system", "content": config["system"]},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def generate(job, endpoint, config, model):
    question, condition = job
    messages = prompt_messages(question, condition, config)
    payload = {
        "model": model,
        "temperature": 0,
        "seed": 42,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=900) as response:
        result = json.load(response)
    choice = result["choices"][0]
    print(f"{question['id']} {condition} {choice['finish_reason']}", flush=True)
    return {
        "question": question["id"],
        "condition": condition,
        "response": choice["message"]["content"] or "",
        "finish_reason": choice["finish_reason"],
        "usage": result.get("usage", {}),
    }


def grade(records, questions):
    lookup = {question["id"]: question for question in questions}
    databases = {world: make_database(world) for world in WORLDS}
    try:
        references = {
            (question["id"], world): execute(database, question["gold"])
            for question in questions for world, database in databases.items()
        }
        rows = []
        for record in records:
            identifier = record["question"]
            row = {"question": identifier, "kind": lookup[identifier]["kind"],
                   "condition": record["condition"], "finish_reason": record["finish_reason"]}
            for world, database in databases.items():
                expected = references[identifier, world]
                try:
                    predicted = execute(database, extract_sql(record["response"]))
                    correct = same_rows(predicted, expected)
                    row[world] = "correct" if correct else "wrong_result"
                    row[f"{world}_actual"] = json.dumps(predicted, ensure_ascii=False)
                except (ValueError, sqlite3.Error) as error:
                    row[world] = "error"
                    row[f"{world}_actual"] = str(error)
                row[f"{world}_expected"] = json.dumps(expected, ensure_ascii=False)
            row["robust"] = all(row[world] == "correct" for world in WORLDS)
            rows.append(row)
        return rows
    finally:
        for database in databases.values():
            database.close()


def summarize(rows, conditions=CONDITIONS):
    groups = {}
    for condition in conditions:
        groups[condition] = {}
        for kind in ("basic", "kpi", "all"):
            group = [row for row in rows if row["condition"] == condition and
                     (kind == "all" or row["kind"] == kind)]
            groups[condition][kind] = {
                "total": len(group),
                "base_correct": sum(row["base"] == "correct" for row in group),
                "robust_correct": sum(row["robust"] for row in group),
                "base_correct_but_edge_failure": sum(
                    row["base"] == "correct" and not row["robust"] for row in group
                ),
                "execution_errors": sum(any(row[world] == "error" for world in WORLDS) for row in group),
            }

    pairs = {
        (row["question"], row["condition"]): row for row in rows
    }
    changes = {}
    for identifier in sorted({row["question"] for row in rows}):
        control, treatment = [pairs[identifier, condition]["robust"] for condition in conditions]
        changes[identifier] = (
            "improved" if treatment and not control
            else "worsened" if control and not treatment
            else "unchanged_correct" if control
            else "unchanged_wrong"
        )
    return {"groups": groups, "paired_robust_outcomes": changes}


def load_records(path, questions):
    records = json.loads(path.read_text())
    expected = {(question["id"], condition) for question in questions for condition in CONDITIONS}
    actual = {(row["question"], row["condition"]) for row in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("saved responses do not cover each question and condition exactly once")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8091/v1/chat/completions")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--questions", nargs="+", help="Run only the specified question IDs.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grade-only", action="store_true")
    args = parser.parse_args()
    questions_path = ROOT / "questions.json"
    prompt_path = ROOT / "prompts.json"
    questions = json.loads(questions_path.read_text())
    config = json.loads(prompt_path.read_text())
    if args.questions:
        unknown = set(args.questions) - {question["id"] for question in questions}
        if unknown:
            parser.error(f"unknown question IDs: {', '.join(sorted(unknown))}")
        questions = [question for question in questions if question["id"] in args.questions]
    args.output.mkdir(parents=True, exist_ok=True)

    raw_path = args.output / "responses.json"
    if args.grade_only:
        records = load_records(raw_path, questions)
    else:
        jobs = list(itertools.product(questions, CONDITIONS))
        with ThreadPoolExecutor(args.workers) as pool:
            records = list(pool.map(lambda job: generate(job, args.endpoint, config, args.model), jobs))
        raw_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")

    rows = grade(records, questions)
    with (args.output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary["configuration"] = {
        "reported_model": args.model,
        "requests": len(records),
        "question_ids": [question["id"] for question in questions],
        "worlds": WORLDS,
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (DATA, questions_path, prompt_path)
        },
    }
    rendered = json.dumps(summary, indent=2) + "\n"
    (args.output / "summary.json").write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
