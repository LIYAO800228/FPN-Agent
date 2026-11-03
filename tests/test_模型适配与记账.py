from __future__ import annotations

import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, read_json
from fpn_agent.缓存 import Cache
from fpn_agent.控制器 import LiveController
from fpn_agent.运行器 import run
import fpn_agent.控制器 as controller_module


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cache = Cache()
        self.case = read_json(ROOT / "cases/案例集.json")[0]
        self.config = {"AGENT_MODEL_BASE_URL": "https://model.example.invalid/v1", "AGENT_MODEL_NAME": "test-model",
                       "AGENT_MODEL_API_KEY": "test-secret-not-a-real-key"}
        self.patch_root = patch.object(controller_module, "ROOT", self.root)
        self.patch_root.start()
        self.patch_network = patch.object(socket.socket, "connect", side_effect=AssertionError("mock adapter test attempted network"))
        self.patch_network.start()
        self.calls = []

    def tearDown(self):
        self.patch_network.stop()
        self.patch_root.stop()
        self.temporary.cleanup()

    def transport(self, body):
        self.calls.append(body)
        results = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        if not results:
            task = json.loads(body["messages"][1]["content"])["task"]
            name, args = "search_evidence", {"query": task["query"], "cutoff": task["cutoff"]}
        elif len(results) == 1:
            name, args = "read_papers", {"evidence_id": results[-1]["evidence_id"], "paper_ids": [results[-1]["papers"][0]["id"]]}
        else:
            name, args = "generate_forecast", {"evidence_id": results[-1]["evidence_id"]}
        return {"id": "mock-request", "model": "test-model", "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                    "reasoning_content": "MUST_NOT_BE_STORED", "tool_calls": [{"id": "call_" + str(len(results)), "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}}]}

    def test_live_needs_explicit_authorization(self):
        with self.assertRaises(ValueError):
            LiveController(config=self.config)

    def test_endpoint_credentials_and_remote_http_rejected(self):
        for url in ("http://remote.invalid/v1", "https://user:pass@example.invalid/v1", "https://example.invalid/v1?api_key=secret"):
            with self.assertRaises(ValueError):
                LiveController(True, {**self.config, "AGENT_MODEL_BASE_URL": url})

    def test_native_tool_messages_and_cached_second_run(self):
        controller = LiveController(True, self.config, self.transport)
        _, first = run(self.cache, self.case, controller=controller, run_root=self.root / "runs")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["new_model_calls"], 3)
        self.assertIsNone(first["cost_cny"])
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(any(m["role"] == "tool" for m in self.calls[-1]["messages"]))
        _, second = run(self.cache, self.case, controller=controller, run_root=self.root / "runs")
        self.assertEqual(second["new_model_calls"], 0)
        self.assertEqual(second["model_cache_hits"], 3)
        self.assertEqual(len(self.calls), 3)
        for path in (self.root / "data/controller_cache").glob("*.json"):
            saved = path.read_text(encoding="utf-8")
            self.assertNotIn("MUST_NOT_BE_STORED", saved)
            self.assertNotIn("test-secret-not-a-real-key", saved)

    def test_unknown_request_not_resent_in_new_run(self):
        attempts = []
        def failing_transport(body):
            attempts.append(body)
            raise TimeoutError("simulated, no network")
        controller = LiveController(True, self.config, failing_transport)
        _, first = run(self.cache, self.case, controller=controller, run_root=self.root / "runs")
        self.assertEqual(first["status"], "stopped")
        self.assertEqual(first["new_model_calls"], 1)
        self.assertIsNone(first["cost_cny"])
        _, second = run(self.cache, self.case, controller=controller, run_root=self.root / "runs")
        self.assertEqual(second["status"], "stopped")
        self.assertEqual(len(attempts), 1)

    def test_parallel_proposals_not_silently_executed(self):
        def transport(body):
            response = self.transport(body)
            response["choices"][0]["message"]["tool_calls"] *= 2
            return response
        _, summary = run(self.cache, self.case, controller=LiveController(True, self.config, transport), run_root=self.root / "runs")
        self.assertEqual(summary["status"], "stopped")
        self.assertEqual(summary["tool_calls"], 0)
        self.assertEqual(summary["new_model_calls"], 1)


if __name__ == "__main__":
    unittest.main()
