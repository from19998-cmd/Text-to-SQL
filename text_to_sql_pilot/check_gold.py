"""Independently verify the KPI references in integer cents."""
from collections import Counter
from contextlib import closing
from stage2 import p, read

def check(db):
    invoices = {i:(c,round(t*100),b) for i,c,t,b in db.execute(
        "SELECT InvoiceId,CustomerId,Total,BillingCountry FROM Invoice")}
    countries = dict(db.execute("SELECT CustomerId,Country FROM Customer"))
    paid, refunded, net = Counter(),Counter(),Counter()
    first = {}
    june = 0
    for i,t,a,status in db.execute("SELECT InvoiceId,PaidAt,Amount,Status FROM Payment"):
        if status!="settled": continue
        c = invoices[i][0]
        first[c] = min(first.get(c,t),t)
        paid[i] += round(a*100)
        if t.startswith("2009-06-"): june += round(a*100)
    for i,t,a,status in db.execute("SELECT InvoiceId,RefundAt,Amount,Status FROM Refund"):
        if status!="completed": continue
        refunded[i] += round(a*100)
        if t.startswith("2009-06-"): june -= round(a*100)
    for i,(c,_,_) in invoices.items():
        net[c] += paid[i]-refunded[i]
    return [sum(paid[i]>=t for i,(_,t,_) in invoices.items()),
            sum(net.values())/100,june/100,
            sum(paid[i]-refunded[i] for i in paid)/len(paid)/100,
            sum(n>0 for n in net.values()),
            sum(t for c,t,b in invoices.values() if b and countries[c] and b!=countries[c])/100,
            sum(refunded[i]>=paid[i]>0 for i in paid),
            sum(t.startswith("2009-06-") for t in first.values())]

if __name__=="__main__":
    qs = {q["id"]:q for q in read(p.ROOT/"questions.json")}
    for world in p.WORLDS:
        with closing(p.make_database(world)) as db:
            values = check(db)
            for n,value in enumerate(values,1):
                sql = qs[f"K{n:02}"]["gold"]
                actual = p.execute(db,sql)
                assert p.same_rows(actual,[(value,)]),(world,n,actual,value)
            print(world,values)
