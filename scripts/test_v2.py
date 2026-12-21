"""Offline regression tests. Run with python scripts/test_v2.py."""
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sql_disambig import clarify_agent as agent
from sql_disambig.cluster_diff import cluster_and_diff_hypotheses as cluster
from sql_disambig.conservative import risk, supported_edit
from sql_disambig.executor import is_empty_or_null_result, safe_execute
from sql_disambig.simulator import screen


class Regression(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def test_empty(self):
        for rows in [[], [(None,), (None,)]]:
            self.assertTrue(is_empty_or_null_result(rows))
        for rows in [[(0,)], [(0, None)], [("",)]]:
            self.assertFalse(is_empty_or_null_result(rows))

    def test_gate(self):
        for samples, ask in [("0000", False), ("1112", False), ("1122", True),
                             ("1123", True), ("1234", True), ("xxxx", True), ("NULL "*4, True)]:
            values = samples.split() if " " in samples else samples
            self.assertEqual(cluster(self.db, ["select "+v for v in values])["needs_clarification"], ask)

    def test_probes(self):
        with patch("sql_disambig.cluster_diff.safe_execute", wraps=safe_execute) as execute:
            result = cluster(self.db, ["select 1"]*4, probes=["SELECT 1", "SELECT 2", "SELECT 2"])
            self.assertEqual(execute.call_count, 2)
            self.assertEqual([c["count"] for c in result["ranked_clusters"]], [4, 0])
            self.assertTrue(result["needs_clarification"])
        self.assertFalse(cluster(self.db, ["select 1"]*4, probes=["select null"])["needs_clarification"])

    def test_audit(self):
        def check(text):
            return screen("active loans in London", "active status P; city London", "Which status?", text)
        self.assertTrue(check("\x60status\x60 P")["valid"])
        self.assertTrue(check("SELECT status FROM loans")["leak"])
        self.assertTrue(check("London")["unrelated"])
        self.assertTrue(check("status Z")["unsupported"])
        for text in ["", "Yes", "I cannot clarify that further.", "status Z", "status = 'P'"]:
            self.assertFalse(check(text)["valid"])
            self.assertEqual(check(text)["raw_reply"], text)

    def test_guard(self):
        base = "select x from t join b on t.id=b.id where status='A' order by x limit 1"
        self.assertTrue(risk(base, "active loans", "status"))
        self.assertFalse(risk(base, "status A", "status"))
        self.assertTrue(risk("select 1", "abnormal results", "test(value)"))
        edit = base.replace("'A'", "'P'")
        self.assertTrue(supported_edit(base, edit, "status P"))
        for drift in [edit.replace("join", "left join"), edit.replace("order", "and x is not null order"),
                      edit+"0", edit.replace("by x", "by x desc")]:
            self.assertFalse(supported_edit(base, drift, "status P"))
        self.assertFalse(supported_edit(base, edit, "second qualifying period"))

    def test_reuse_and_fallback(self):
        samples = ["select 0", "select 1"]*2
        pool = dict(sqls=samples, probes=[], semantic=[])
        with patch.object(agent, "inspect_db_grounding", return_value=dict(profile_text="")), \
                patch.object(agent, "chat_completion", return_value=dict(content="Which status?")) as chat, \
                patch.object(agent, "simulate_user_reply", return_value=screen("", "", "", "No")):
            out = agent.run_ours_disambig(self.db, "", "", "", "", "", initial_pool=pool,
                grounded=dict(samples=samples, votes=[2, 2], sql=samples[0]))
            self.assertEqual(chat.call_count, 1)
            self.assertEqual(out["sql"], samples[0])


if __name__ == "__main__":
    unittest.main()
