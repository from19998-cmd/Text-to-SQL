-- S01
SELECT COUNT(InvoiceId) FROM Invoice;

-- S02
SELECT COUNT(CustomerId) FROM Customer WHERE Country = 'Brazil';

-- S03
SELECT BillingCountry, SUM(ROUND(Total * 100)) / 100.0 AS amount
FROM Invoice GROUP BY BillingCountry
ORDER BY amount DESC, BillingCountry LIMIT 5;

-- S04
WITH sold AS (
  SELECT t.GenreId, SUM(l.Quantity) AS units
  FROM InvoiceLine l JOIN Track t ON t.TrackId = l.TrackId
  GROUP BY t.GenreId
)
SELECT g.Name, s.units FROM sold s JOIN Genre g ON g.GenreId = s.GenreId
ORDER BY s.units DESC, g.Name LIMIT 5;

-- K01
WITH paid AS (
  SELECT InvoiceId, SUM(ROUND(Amount * 100)) AS cents
  FROM Payment WHERE Status = 'settled' GROUP BY InvoiceId
)
SELECT COUNT(i.InvoiceId) FROM Invoice i LEFT JOIN paid p USING (InvoiceId)
WHERE COALESCE(p.cents, 0) >= ROUND(i.Total * 100);

-- K02
WITH ledger(cents) AS (
  SELECT ROUND(Amount * 100) FROM Payment WHERE Status = 'settled'
  UNION ALL
  SELECT -ROUND(Amount * 100) FROM Refund WHERE Status = 'completed'
)
SELECT TOTAL(cents) / 100.0 FROM ledger;

-- K03
WITH ledger(event_at, cents) AS (
  SELECT PaidAt, ROUND(Amount * 100) FROM Payment WHERE Status = 'settled'
  UNION ALL
  SELECT RefundAt, -ROUND(Amount * 100) FROM Refund WHERE Status = 'completed'
)
SELECT TOTAL(cents) / 100.0 FROM ledger
WHERE event_at >= '2009-06-01' AND event_at < '2009-07-01';

-- K04
WITH ledger(InvoiceId, cents, is_payment) AS (
  SELECT InvoiceId, ROUND(Amount * 100), 1 FROM Payment WHERE Status = 'settled'
  UNION ALL
  SELECT InvoiceId, -ROUND(Amount * 100), 0 FROM Refund WHERE Status = 'completed'
), tickets AS (
  SELECT InvoiceId, SUM(cents) AS net FROM ledger
  GROUP BY InvoiceId HAVING MAX(is_payment) = 1
)
SELECT AVG(net) / 100.0 FROM tickets;

-- K05
WITH ledger(InvoiceId, cents) AS (
  SELECT InvoiceId, ROUND(Amount * 100) FROM Payment WHERE Status = 'settled'
  UNION ALL
  SELECT InvoiceId, -ROUND(Amount * 100) FROM Refund WHERE Status = 'completed'
), balances AS (
  SELECT i.CustomerId, SUM(l.cents) AS net
  FROM Invoice i JOIN ledger l ON l.InvoiceId = i.InvoiceId
  GROUP BY i.CustomerId
)
SELECT COUNT(CustomerId) FROM balances WHERE net > 0;

-- K06
SELECT TOTAL(ROUND(i.Total * 100)) / 100.0
FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId
WHERE c.Country <> i.BillingCountry;

-- K07
WITH flows(InvoiceId, paid, refunded) AS (
  SELECT InvoiceId, ROUND(Amount * 100), 0 FROM Payment WHERE Status = 'settled'
  UNION ALL
  SELECT InvoiceId, 0, ROUND(Amount * 100) FROM Refund WHERE Status = 'completed'
), totals AS (
  SELECT InvoiceId, SUM(paid) AS collected, SUM(refunded) AS returned
  FROM flows GROUP BY InvoiceId
)
SELECT COUNT(InvoiceId) FROM totals WHERE collected > 0 AND returned >= collected;

-- K08
WITH first_purchase AS (
  SELECT i.CustomerId, MIN(p.PaidAt) AS first_paid
  FROM Payment p JOIN Invoice i ON i.InvoiceId = p.InvoiceId
  WHERE p.Status = 'settled' GROUP BY i.CustomerId
)
SELECT COUNT(CustomerId) FROM first_purchase WHERE strftime('%Y-%m', first_paid) = '2009-06';
