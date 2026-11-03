from __future__ import annotations

import copy
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, digest, evidence_hash, read_json, task_issues, write_json
from fpn_agent.缓存 import Cache
from fpn_agent.工具 import Tools, TOOL_SCHEMAS, validate_args
from fpn_agent.控制器 import ReplayController
from fpn_agent.实操 import Practice
from fpn_agent.运行器 import load_checkpoint, new_state, run
from fpn_agent.展示 import compare
from fpn_agent.评测 import check_case


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cache = Cache()
        self.cases = {item["id"]: item for item in read_json(ROOT / "cases/案例集.json")}
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("offline test attempted network"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temporary.cleanup()

    def execute(self, case="normal", **kwargs):
        return run(self.cache, self.cases[case], run_root=self.root, **kwargs)

    def tools(self):
        state = new_state(self.cache, self.cases["normal"], read_json(ROOT / "configs/练习配置.json"), ReplayController())
        return Tools(self.cache, self.root, state), state

    def test_all_twelve_behavior_cases_offline(self):
        for case in self.cases.values():
            with self.subTest(case=case["id"]):
                directory, summary = run(self.cache, case, run_root=self.root)
                state = read_json(directory / "checkpoint.json")["state"]
                checks = check_case(case, summary, state)
                self.assertTrue(all(checks.values()), checks)

    def test_only_declared_synthetic_fixture_imported(self):
        self.assertEqual(len(self.cache.snapshot["papers"]), 35)
        self.assertEqual(self.cache.snapshot["source"]["run_id"], "synthetic-public-demo-v1")
        self.assertTrue(self.cache.snapshot["synthetic"])
        self.assertNotIn("GT", self.cache.snapshot["predictions"])
        self.assertEqual(set(p["layer"] for p in self.cache.snapshot["papers"]), {"foundational", "developmental", "cutting_edge"})

    def test_normal_does_not_regenerate_forecast(self):
        directory, summary = self.execute()
        self.assertEqual(summary["predictions"], self.cache.snapshot["predictions"])
        self.assertEqual(summary["tool_calls"], 3)
        self.assertEqual(summary["new_model_calls"], 0)
        self.assertEqual(summary["cost_cny"], 0)
        self.assertTrue((directory / "report.html").exists())

    def test_query_cutoff_and_year_must_match_exactly(self):
        for field, value in (("query", "另一个topic"), ("cutoff", "2026-10-21"), ("start_year", 2028)):
            task = self.cache.task
            task[field] = value
            self.assertFalse(self.cache.matches(task))
            self.assertIsNone(self.cache.forecast(task, self.cache.snapshot["papers"]))

    def test_modified_evidence_cannot_borrow_old_prediction(self):
        papers = copy.deepcopy(self.cache.snapshot["papers"])
        papers[0]["text"] += "changed"
        self.assertIsNone(self.cache.forecast(self.cache.task, papers))
        self.assertIsNone(self.cache.forecast(self.cache.task, papers[::-1]))

    def test_snapshot_tampering_detected(self):
        snapshot = copy.deepcopy(self.cache.snapshot)
        snapshot["papers"][0]["text"] += "changed"
        path = self.root / "tampered.json"
        write_json(path, snapshot)
        with self.assertRaises(ValueError):
            Cache(path)

    def test_generate_requires_inspection_and_same_session(self):
        tools, state = self.tools()
        result = tools.execute("generate_forecast", {"evidence_id": "../../foreign"})
        self.assertEqual(result["code"], "INVALID_EVIDENCE_ID")
        found = tools.execute("search_evidence", {"query": state["task"]["query"], "cutoff": state["task"]["cutoff"]})
        result = tools.execute("generate_forecast", {"evidence_id": found["evidence_id"]})
        self.assertEqual(result["code"], "EVIDENCE_NOT_INSPECTED")

    def test_invalid_tool_args_are_not_executed(self):
        tools, state = self.tools()
        for name, args in (("shell", {"cmd": "echo fake"}), ("read_papers", {"evidence_id": "e", "paper_ids": []}),
                           ("search_evidence", {"query": "x", "cutoff": "x", "unknown": True})):
            self.assertEqual(tools.execute(name, args)["code"], "INVALID_ARGUMENTS")
        self.assertEqual(state["tool_calls"], 0)

    def test_read_paper_limit_and_membership(self):
        self.assertIsNotNone(validate_args("read_papers", {"evidence_id": "e", "paper_ids": [str(i) for i in range(6)]}))
        tools, state = self.tools()
        found = tools.execute("search_evidence", {"query": state["task"]["query"], "cutoff": state["task"]["cutoff"]})
        self.assertEqual(tools.execute("read_papers", {"evidence_id": found["evidence_id"], "paper_ids": ["foreign"]})["code"], "INVALID_PAPER_ID")

    def test_new_supplement_query_is_not_aliased_to_old_cache(self):
        tools, _ = self.tools()
        result = tools.execute("supplement_search", {"query": "new exact query", "reason": "test"})
        self.assertEqual(result["code"], "SUPPLEMENT_CACHE_MISS")
        self.assertEqual(tools.execute("supplement_search", {"query": "other", "reason": "test"})["code"], "SUPPLEMENT_LIMIT")

    def test_no_short_record_deletion(self):
        directory, _ = self.execute("short_abstract")
        state = read_json(directory / "checkpoint.json")["state"]
        stats = state["history"][0]["result"]["statistics"]
        self.assertEqual(stats["selected_count"], 35)
        self.assertGreater(stats["short_or_title_only"], 0)

    def test_timeout_no_retry_when_disabled(self):
        directory, summary = self.execute("timeout_once", limits={"max_retries": 0})
        self.assertEqual(summary["status"], "stopped")
        self.assertEqual(summary["tool_calls"], 1)
        self.assertEqual(summary["retries"], 0)

    def test_resume_does_not_repeat_completed_search(self):
        directory, first = self.execute(pause_after=1)
        self.assertEqual(first["status"], "paused")
        _, second = self.execute(resume=directory)
        state = load_checkpoint(directory, self.cache)
        self.assertEqual(second["status"], "completed")
        self.assertEqual(sum(row["action"]["name"] == "search_evidence" for row in state["history"]), 1)
        self.assertEqual(second["tool_calls"], 3)

    def test_pause_after_model_decision_preserves_pending_action(self):
        class PausingPractice:
            def before(self, state):
                return "continue"
            def after(self, state, chosen):
                return None
        directory, summary = self.execute(practice=PausingPractice())
        self.assertEqual(summary["status"], "paused")
        state = load_checkpoint(directory, self.cache)
        self.assertIsNotNone(state["pending_action"])
        self.assertEqual(state["tool_calls"], 0)
        _, second = self.execute(resume=directory)
        self.assertEqual(second["tool_calls"], 3)

    def test_terminal_resume_does_not_rewrite_spans(self):
        directory, _ = self.execute()
        before = {p.name: p.read_bytes() for p in (directory / "spool").glob("*.json")}
        self.execute(resume=directory)
        self.assertEqual(before, {p.name: p.read_bytes() for p in (directory / "spool").glob("*.json")})

    def test_checkpoint_tampering_detected(self):
        directory, _ = self.execute(pause_after=1)
        document = read_json(directory / "checkpoint.json")
        document["state"]["limits"]["max_tool_calls"] = 999
        write_json(directory / "checkpoint.json", document)
        with self.assertRaises(ValueError):
            self.execute(resume=directory)

    def test_hint_requires_free_answer_and_records_hint_count(self):
        answers = iter(["提示", "", "我看到临时超时，先重试一次，再失败就停止"])
        messages = []
        practice = Practice(lambda prompt: next(answers), messages.append)
        _, state = self.tools()
        self.assertEqual(practice.before(state), "continue")
        self.assertEqual(state["practice"][0]["hints"], 1)
        self.assertIn("重试", state["practice"][0]["answer"])

    def test_human_takeover_executes_instead_of_just_changing_text(self):
        answers = iter(["我的判断是预算不足，停止", "接管", "停止 本人想先核对预算"])
        directory, summary = self.execute(practice=Practice(lambda prompt: next(answers), lambda text: None))
        self.assertEqual(summary["status"], "stopped")
        self.assertEqual(summary["tool_calls"], 0)
        self.assertEqual(summary["human_interventions"], 1)
        self.assertIn("本人想先核对预算", summary["stop_reason"])

    def test_changed_limit_causes_real_difference(self):
        first, _ = self.execute()
        second, _ = self.execute(limits={"max_steps": 2})
        differences = compare(first, second)
        self.assertFalse(differences["predictions_equal"])
        self.assertIn("status", differences["differences"])

    def test_html_escapes_user_text(self):
        case = dict(self.cases["normal"], query_suffix="<script>alert(1)</script>")
        directory, _ = run(self.cache, case, run_root=self.root)
        document = (directory / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("<script>", document)

    def test_error_is_not_falsely_labelled_as_cache_hit(self):
        directory, _ = self.execute("unknown")
        spans = [read_json(path) for path in (directory / "spool").glob("*.json")]
        tool = next(row for row in spans if row["name"] == "工具/search_evidence")
        self.assertNotIn("cache_hit", tool["metadata"])

    def test_exactly_four_whitelisted_tools(self):
        self.assertEqual(len(TOOL_SCHEMAS), 4)
        self.assertTrue(all(not row["function"]["parameters"]["additionalProperties"] for row in TOOL_SCHEMAS))

    def test_boolean_year_count_is_not_an_integer(self):
        task = self.cache.task
        task["years"] = True
        self.assertTrue(task_issues(task))

    def test_current_paper_text_is_visible_during_practice(self):
        directory, _ = self.execute(pause_after=2)
        state = load_checkpoint(directory, self.cache)
        output = []
        Practice(lambda prompt: "暂停", output.append).before(state)
        self.assertTrue(any("原文节选" in text for text in output))

    def test_human_can_select_specific_paper(self):
        directory, _ = self.execute(pause_after=1)
        state = load_checkpoint(directory, self.cache)
        evidence = next(iter(state["evidence"].values()))
        key = evidence["papers"][2]["id"]
        chosen = Practice.parse_override(state, "查看 " + key)
        self.assertEqual(chosen["arguments"]["paper_ids"], [key])

    def test_live_model_or_human_cannot_bypass_cutoff_guard(self):
        class RecklessController:
            mode = "test_controller"
            def decide(self, state):
                return {"name": "search_evidence", "arguments": {"query": state["task"]["query"], "cutoff": state["task"]["cutoff"]}, "reason": "ignore dates"}
        class ProceedPractice:
            def before(self, state):
                return "continue"
            def after(self, state, chosen):
                return chosen
        _, summary = run(self.cache, self.cases["date_conflict"], controller=RecklessController(), run_root=self.root,
                         practice=ProceedPractice())
        self.assertEqual(summary["status"], "needs_clarification")
        self.assertEqual(summary["tool_calls"], 0)

    def test_personal_experiment_runs_changed_condition_and_records_input(self):
        import 开始小实验 as lab
        answers = ["先预计超时后可以恢复", "max_retries=0", "取消重试应在第一次超时后结束",
                   "原运行完成，修改后在TIMEOUT停止", "恢复一次重试；结果不明不能重发"]
        def isolated_run(cache, case, **kwargs):
            return run(cache, case, run_root=self.root / "paired", **kwargs)
        def inputs_for_lab(path):
            return list(self.cases.values()) if Path(path).name == "案例集.json" else read_json(ROOT / "configs/练习配置.json")
        with patch.object(lab, "ROOT", self.root), patch.object(lab, "read_json", side_effect=inputs_for_lab), \
             patch.object(lab, "run", side_effect=isolated_run), patch("builtins.input", side_effect=answers), \
             patch("builtins.print"), patch("sys.argv", ["开始小实验.py"]):
            self.assertEqual(lab.main(), 0)
        paths = list((self.root / "runs").glob("experiment_*/我的小实验.json"))
        self.assertEqual(len(paths), 1)
        record = read_json(paths[0])
        self.assertEqual(record["hypothesis"], answers[0])
        self.assertEqual(record["changed_limit"], {"max_retries": 0})
        self.assertEqual(record["difference"]["differences"]["status"], {"first": "completed", "second": "stopped"})
        self.assertIsNone(record["auto_semantic_score"])


if __name__ == "__main__":
    unittest.main()
