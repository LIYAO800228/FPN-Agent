from __future__ import annotations

import csv
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import read_json
from fpn_agent.控制器 import action
from fpn_agent.文献工具 import build_index, DocumentTools
from fpn_agent.真实运行 import run_real


class RealDocumentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        source = self.root / "papers.csv"
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["title", "abstract", "year", "stratum"])
            writer.writeheader()
            writer.writerows([
                {"title": "Hollow core fiber low loss", "abstract": "Antiresonant optical fiber transmission", "year": 2019, "stratum": "developmental"},
                {"title": "Fuel cell catalysts", "abstract": "Platinum electrode fuel cell performance", "year": 2018, "stratum": "developmental"},
                {"title": "Hollow core fiber future", "abstract": "Must not retrieve after cutoff", "year": 2028, "stratum": "cutting_edge"},
            ])
        self.db = self.root / "test.sqlite"
        build_index(self.db, [source], self.root / "not-a-snapshot.json")
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("test must not use network"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temporary.cleanup()

    def state(self):
        return {"task": {"cutoff": "2026-10-22", "start_year": 2027}, "limits": {"max_tool_calls": 8},
                "tool_calls": 0, "discovered": {}, "read_ids": [], "searches": 0}

    def test_different_search_terms_really_return_different_papers(self):
        state = self.state()
        tools = DocumentTools(state, self.root, self.db)
        first = tools.execute("search_papers", {"terms": ["hollow core"], "limit": 8, "reason": "test"})
        second = tools.execute("search_papers", {"terms": ["fuel cell"], "limit": 8, "reason": "test"})
        self.assertEqual(first["count"], 1)
        self.assertEqual(second["count"], 1)
        self.assertNotEqual(first["papers"][0]["id"], second["papers"][0]["id"])
        self.assertNotIn(2028, [p["year"] for p in first["papers"]])

    def test_can_change_query_after_empty_result(self):
        tools = DocumentTools(self.state(), self.root, self.db)
        self.assertEqual(tools.execute("search_papers", {"terms": ["absent-term"], "limit": 3, "reason": "test"})["count"], 0)
        self.assertEqual(tools.execute("search_papers", {"terms": ["fiber"], "limit": 3, "reason": "test"})["count"], 1)

    def test_unknown_paper_and_shell_tool_rejected(self):
        tools = DocumentTools(self.state(), self.root, self.db)
        self.assertEqual(tools.execute("read_papers", {"paper_ids": ["../../.env"], "reason": "test"})["code"], "INVALID_PAPER_IDS")
        self.assertEqual(tools.execute("shell", {"cmd": "echo x"})["code"], "INVALID_TOOL")

    def test_report_cannot_cite_unread_papers(self):
        state = self.state()
        tools = DocumentTools(state, self.root, self.db)
        found = tools.execute("search_papers", {"terms": ["fiber"], "limit": 2, "reason": "test"})
        paper_id = found["papers"][0]["id"]
        predictions = [{"core_technology": "new prediction " + str(i), "relation_function": "enables", "application_target": "test target", "evidence_ids": [paper_id]} for i in range(5)]
        args = {"predictions": predictions, "limitations": "test fixture", "reason": "test"}
        self.assertEqual(tools.execute("finish_report", args)["code"], "UNREAD_CITATION")
        self.assertTrue(tools.execute("read_papers", {"paper_ids": [paper_id], "reason": "test"})["ok"])
        self.assertTrue(tools.execute("finish_report", args)["ok"])

    def test_controller_decides_research_path_and_new_report(self):
        class TransportStubController:
            mode = "real_protocol_test_stub"
            model = "test-only-not-real-api"
            def decide(self, state):
                if not state["history"]:
                    return action("search_papers", {"terms": ["absent"], "limit": 5, "reason": "first exploration"}, "first")
                if state["searches"] == 1:
                    return action("search_papers", {"terms": ["fuel cell"], "limit": 5, "reason": "change terms after empty search"}, "second")
                paper_id = next(iter(state["discovered"]))
                if not state["read_ids"]:
                    return action("read_papers", {"paper_ids": [paper_id], "reason": "read actual result"}, "read")
                rows = [{"core_technology": "fresh test " + str(i), "relation_function": "enables", "application_target": "new target", "evidence_ids": [paper_id]} for i in range(5)]
                return action("finish_report", {"predictions": rows, "limitations": "test only", "reason": "new report"}, "finish")
        directory, summary = run_real("请预测燃料电池领域下一年的研究热点", "2026-10-22", 2027,
                                      controller=TransportStubController(), db_path=self.db,
                                      run_root=self.root / "runs", output_fn=lambda text: None)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["tool_calls"], 4)
        self.assertEqual(summary["new_forecast_calls"], 1)
        self.assertEqual(summary["predictions"]["2027"][0]["core_technology"], "fresh test 0")
        history = read_json(directory / "checkpoint.json")["state"]["history"]
        self.assertEqual([row["action"]["name"] for row in history], ["search_papers", "search_papers", "read_papers", "finish_report"])
        self.assertTrue((directory / "真实Agent报告.md").exists())


if __name__ == "__main__":
    unittest.main()
