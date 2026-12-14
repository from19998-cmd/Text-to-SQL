"""Replay assistant-authored SQL with prior access to reference answers."""
import csv, re, hashlib
from contextlib import closing
from stage2 import p, read, save

out = p.ROOT / "results_open_book"
source = (out / "answers.sql").read_bytes()
parts = re.split(r"(?m)^-- ([SK][0-9]{2})\s*$", source.decode("utf-8-sig"))
answers = dict(zip(parts[1::2], parts[2::2]))
qs = read(p.ROOT / "questions.json")
assert len(parts)==25 and set(answers)=={q["id"] for q in qs}
records = [dict(question=q, condition="open_book", response=sql.strip(),
                finish_reason="authored") for q,sql in answers.items()]
rows = p.grade(records, qs)
with (out/"scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = {"condition":"open_book_with_prior_gold_access", "sql_sha256":hashlib.sha256(source).hexdigest(),
           "worlds":{w:sum(row[w]=="correct" for row in rows) for w in p.WORLDS},
           "robust_ids":[r["question"] for r in rows if r["robust"]]}
with closing(p.make_database("base")) as db:
    db.execute("PRAGMA query_only=OFF")
    db.execute("""INSERT INTO Refund(InvoiceId,RefundAt,Amount,Status)
       SELECT InvoiceId,datetime(InvoiceDate,'+1 day'),0.01,'completed'
       FROM Invoice WHERE CustomerId=1""")
    db.commit()
    db.execute("PRAGMA query_only=ON")
    sql = next(q["gold"] for q in qs if q["id"]=="K05")
    summary["additional_K05"]={"actual":p.execute(db,answers["K05"]),"expected":p.execute(db,sql)}
save(out/"summary.json", summary)
print(summary)
