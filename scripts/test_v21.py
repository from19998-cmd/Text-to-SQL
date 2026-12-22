"""Deterministic V2.1 tests without a model or holdout data."""
import unittest
from run_v21 import screen, v21


class V21(unittest.TestCase):
    def test_scope(self):
        for ask,reply in [
            ('Set translations or individual cards printed in each language?', 'Individual cards printed in that language.'),
            ('Single monthly record or cumulative total across months?', 'Use the cumulative total across months.'),
            ('Unique clients or individual records?', 'Count unique clients.'),
        ]:
            self.assertFalse(screen('List clients', 'client code means client id',ask,reply)['valid'])

    def test_grain_and_empty_value(self):
        d=screen('What percentage of customers?', 'percentage = total customers / all customers',
                 'Individual clients or monthly consumption records?', 'Use individual clients.')
        self.assertFalse(d['valid'])
        sql="SELECT COUNT(*) FROM t WHERE sex='M'"
        self.assertFalse(v21.authorized(sql, sql.replace("'M'", "''"), 'The threshold is 250.'))

    def test_partial_reply(self):
        d=screen('abnormal level','LDH > 500','What LDH level?',
                 'LDH is above 500. I cannot clarify that further.')
        self.assertEqual(d['reply'],'LDH is above 500.')
        self.assertTrue(d['partial_reply'])

    def test_facts(self):
        for reply,flag in [('LDH is at most 500.','unsupported_direction'),
                           ('LDH is below 501.','unsupported_fact'),
                           ('LDH is above 500 for status "Z".','unsupported_fact'),
                           ('SELECT LDH FROM tests','sql_leak'),
                           ('LDH is T1.result','sql_leak')]:
            d=screen('abnormal level','LDH > 500','What LDH level?',reply)
            self.assertFalse(d['valid'])
            self.assertTrue(d[flag])
        self.assertTrue(screen('How many patients?', 'count distinct patients',
                         'How many patients?', 'Count distinct patients where possible.')['valid'])

    def test_key(self):
        sql='SELECT s.id FROM s JOIN c ON s.hair_colour_id=c.id ORDER BY s.id LIMIT 1'
        change=sql.replace('hair','skin')
        answer='Use skin color.'
        self.assertTrue(v21.authorized(sql,change,answer))
        for bad in [change+'0',change.replace('JOIN','LEFT JOIN'),change.replace('ORDER','WHERE s.id IS NOT NULL ORDER')]:
            self.assertFalse(v21.authorized(sql,bad,answer))
        self.assertFalse(v21.authorized(sql,change,'Use eye color.'))

    def test_open_question(self):
        def fake(messages):
            self.assertNotIn('150',messages[0]['content'])
            return 'Above 150 or below 150?'
        self.assertNotIn('150',v21.ask_question(fake,'','normal level',{'risks':['threshold']},'150'))


if __name__=='__main__':
    unittest.main()
