from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, read_json, write_json
from fpn_agent.原流程契约 import extract_main_contract, scalar_from_source, validate_prediction
from fpn_agent.桥接网关 import BackendFailure, Gateway
from fpn_agent.FPN工具 import FPNTools, load_evidence
from fpn_agent.展示 import usage_summary


class FPNBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        self.config = {"rag_root": "external/FPN-RAG", "max_flash_calls": 2, "max_embedding_calls": 2, "max_bohrium_calls": 1,
                       "embedding_model": "text-embedding-v4", "embedding_dimensions": 2, "trace_id": "a" * 32, "parent_span_id": "b" * 16}
        self.model = {"AGENT_MODEL_NAME": "qwen3.8-flash", "AGENT_MODEL_API_KEY": "test-only", "AGENT_MODEL_BASE_URL": "https://example.invalid/v1"}
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("offline test must not use network"))
        self.network.start()
        self.root_patch = patch("fpn_agent.桥接网关.ROOT", self.root)
        self.root_patch.start()
        self.sources = patch("fpn_agent.原流程契约.pin_sources", return_value={"fixture": "synthetic-public-demo-v1"})
        self.sources.start()

    def tearDown(self):
        self.sources.stop()
        self.root_patch.stop()
        self.network.stop()
        self.temp.cleanup()

    def gateway(self, transport, allow=True, run_id="offline-test"):
        return Gateway(self.config, self.model, run_id, self.root, allow, False, transport)

    def test_generation_roles_cannot_use_max(self):
        self.model["AGENT_MODEL_NAME"] = "qwen-max"
        with self.assertRaises(BackendFailure):
            self.gateway(lambda *args: None)

    def test_unknown_backend_result_never_automatically_resent(self):
        attempts = []
        def fail(*args):
            attempts.append(1)
            raise TimeoutError()
        gateway = self.gateway(fail)
        with self.assertRaises(BackendFailure):
            gateway.chat("fixture", "hyde")
        with self.assertRaises(BackendFailure):
            self.gateway(fail, run_id="another-test").chat("fixture", "hyde")
        self.assertEqual(len(attempts), 1)

    def test_exact_response_cache_works_without_network_permission(self):
        attempts = []
        def transport(*args):
            attempts.append(1)
            return {"choices": [{"finish_reason": "stop", "message": {"content": "fixture"}}], "usage": {"prompt_tokens": 2}}
        self.assertEqual(self.gateway(transport).chat("fixture", "hyde"), "fixture")
        self.assertEqual(self.gateway(transport, allow=False).chat("fixture", "hyde"), "fixture")
        self.assertEqual(len(attempts), 1)

    def test_embedding_cache_and_finite_dimensions(self):
        gateway = self.gateway(lambda *args: {"data": [{"index": 0, "embedding": [0.3, 0.4]}]})
        self.assertEqual(gateway.embed(["fixture"]), [[0.3, 0.4]])
        self.assertEqual(gateway.embed(["fixture"]), [[0.3, 0.4]])
        self.assertEqual(gateway.embedding_text_cache_hits, 1)
        self.assertFalse(gateway.valid_vector([float("nan"), 1]))
        self.assertFalse(gateway.valid_vector([1]))

    def test_offline_miss_and_bohrium_require_explicit_permission(self):
        gateway = self.gateway(lambda *args: self.fail("must not send"), allow=False)
        with self.assertRaises(BackendFailure):
            gateway.chat("cache miss", "hyde")
        with self.assertRaises(BackendFailure):
            gateway.call("bohrium", "online", {})

    def test_contract_extraction_from_synthetic_source(self):
        source = self.root / "contract_fixture/src"
        source.mkdir(parents=True)
        (source / "main.py").write_text(
            'FPN_ULTIMATE_PROMPT_TEMPLATE = "Synthetic template only"\n'
            'def parse_llm_json_output(text):\n'
            '    return []\n'
            'def format_explicit_query_context(query, context):\n'
            '    return query + context\n'
            'def format_etps_for_injection(rows):\n'
            '    return str(rows)\n', encoding="utf-8")
        (source / "config.py").write_text("SEMANTIC_SIGNAL_THRESHOLD = 0.55\n", encoding="utf-8")
        contract = extract_main_contract(source.parent)
        context = contract["format_explicit_query_context"]("用户原问题", "证据fixture")
        self.assertLess(context.index("用户原问题"), context.index("证据fixture"))
        self.assertEqual(contract["parse_llm_json_output"]("not json"), [])
        self.assertEqual(scalar_from_source(source / "config.py", "SEMANTIC_SIGNAL_THRESHOLD"), 0.55)
        self.assertFalse(validate_prediction([{}] * 5))

    def test_evidence_tampering_and_external_paths_rejected(self):
        task = {"query": "fixture"}
        path = self.root / "evidence.json"
        write_json(path, {"payload": {"task": task}, "sha256": "bad"})
        with self.assertRaises(ValueError):
            load_evidence(path, task)
        with self.assertRaises(ValueError):
            load_evidence(ROOT / "external/FPN-RAG/.env", task)

    def test_invalid_tool_and_stale_evidence_do_not_invoke_bridge(self):
        state = {"tool_calls": 0, "limits": {"max_tool_calls": 8}, "active_evidence_id": "ev_current"}
        tools = FPNTools(state, self.root)
        with patch("fpn_agent.FPN工具.bridge_rpc", side_effect=AssertionError("not allowed")):
            with self.assertRaises(ValueError):
                tools.execute("shell", {"command": "fixture"})
            with self.assertRaises(ValueError):
                tools.execute("predict_fpn", {"evidence_id": "ev_stale", "reason": "fixture"})

    def test_usage_does_not_double_count_local_cached_responses(self):
        first = {"request_key": "a", "cached": False, "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        repeated = {**first, "cached": True}
        totals = usage_summary([first, repeated, first])
        self.assertEqual(totals["flash"]["input_tokens"], 10)
        self.assertEqual(totals["flash"]["requests"], 1)

    def test_natural_language_feedback_reaches_native_model_messages(self):
        from fpn_agent.真实运行 import make_controller
        captured = []
        def transport(body):
            captured.append(body)
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "fixture stop"}}]}
        state = {"run_id": "feedback-fixture", "task": {"query": "fixture"}, "real_tools": True, "corpus_info": {},
                 "limits": {"max_steps": 8, "max_tool_calls": 8}, "tool_calls": 1, "steps": 1, "new_model_calls": 0,
                 "model_cache_hits": 0, "model_usages": [], "history": [{"action": {"name": "read_evidence", "arguments": {}},
                 "result": {"ok": True}, "user_feedback": "先比较前沿层这两篇，再决定是否提交"}]}
        with patch("fpn_agent.控制器.ROOT", self.root):
            make_controller(True, config=self.model, transport=transport).decide(state)
        self.assertEqual(captured[0]["messages"][-1], {"role": "user", "content": "先比较前沿层这两篇，再决定是否提交"})
        self.assertEqual(captured[0]["model"], "qwen3.8-flash")

    def test_hint_pause_and_resume_in_fpn_runner_without_paid_calls(self):
        from fpn_agent.控制器 import action
        from fpn_agent.真实运行 import run_real
        class Controller:
            mode = "real_model_controller_fpn"
            model = "qwen3.8-flash"
            def decide(self, state):
                name = ["retrieve_fpn", "read_evidence", "predict_fpn"][len(state["history"])]
                return action(name, {"reason": "offline fixture"}, "offline fixture")
        class Tools:
            def __init__(self, state, *args, **kwargs):
                self.state = state
            def check_evidence(self, stage):
                return None
            def execute(self, name, args):
                self.state["tool_calls"] += 1
                result = {"ok": True, "code": "FIXTURE"}
                if name == "predict_fpn":
                    result["predictions"] = {"2027": [{"core_technology": str(i), "relation_function": "fixture", "application_target": "fixture"} for i in range(5)]}
                return result
        answers = iter(["提示", "先看两篇再决定", "暂停"])
        output = []
        with patch("fpn_agent.FPN工具.FPNTools", Tools):
            directory, summary = run_real("fixture", "2026-10-22", 2027, controller=Controller(), step_mode=True,
                                          run_root=self.root, input_fn=lambda *args: next(answers), output_fn=output.append)
            self.assertEqual(summary["status"], "paused")
            self.assertTrue(any("不需要参数名" in item for item in output))
            checkpoint = read_json(directory / "checkpoint.json")["state"]
            self.assertEqual(checkpoint["history"][0]["user_feedback"], "先看两篇再决定")
            directory, completed = run_real("fixture", "2026-10-22", 2027, controller=Controller(), resume=directory,
                                            run_root=self.root, output_fn=lambda *args: None)
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(completed["tool_calls"], 3)


if __name__ == "__main__":
    unittest.main()
