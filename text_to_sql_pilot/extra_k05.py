"""Post-hoc diagnostic only. Never change the three-world scores."""
from stage2 import p, read, save, ARMS
from contextlib import closing
with closing(p.make_database("base")) as db:
    db.execute("PRAGMA query_only=OFF")
    # Customer 1 retains positive revenue on every invoice.
    db.execute("""INSERT INTO Refund(InvoiceId, RefundAt, Amount, Status)
        SELECT InvoiceId, datetime(InvoiceDate,'+1 day'), 0.01, 'completed'
        FROM Invoice WHERE CustomerId=1""")
    db.commit()
    db.execute("PRAGMA query_only=ON")
    q=next(x for x in read(p.ROOT/"questions.json") if x["id"]=="K05")
    result={"question":"K05","post_hoc":True,"customer":1,
            "partial_refunds":db.execute("SELECT COUNT(*) FROM Refund").fetchone()[0],
            "gold":p.execute(db,q["gold"])[0][0]}
    for size in ("7b","14b"):
        result[size]={}
        for r in read(p.ROOT/f"results_{size}_abc"/"responses.json"):
            if r["question"]=="K05":
                actual=p.execute(db,p.extract_sql(r["response"]))
                result[size][r["condition"]]=actual[0][0] if len(actual)==1 else {"row_count":len(actual)}
    print(result)
    save(p.ROOT/"results_14b_abc"/"extra_k05.json",result)
