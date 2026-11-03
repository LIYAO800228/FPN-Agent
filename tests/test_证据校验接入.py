import copy
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, digest, read_json, write_json
from fpn_agent.FPN工具 import FPNTools
from fpn_agent.用户限制 import evaluate_evidence, record_evidence_constraint, record_evidence_refresh

SOURCE = ROOT / "examples/协议样例"


class EvidenceGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.root = Path(self.temp.name)
        self.state = copy.deepcopy(read_json(SOURCE / "checkpoint.json")["state"])
        self.state.update(tool_calls=0, searches=1, model_usages=[], history=[])
        self.payload = copy.deepcopy(read_json(SOURCE / "evidence_2.json")["payload"])
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("No network permitted"))
        self.network.start()
        self.sources = patch("fpn_agent.原流程契约.pin_sources", return_value={"fixture": "synthetic-public-demo-v1"})
        self.sources.start()

    def tearDown(self):
        self.sources.stop()
        self.network.stop()
        self.temp.cleanup()

    def policy(self, wait=False):
        record_evidence_constraint(self.state, user_text="不接受仅2019年及以前文献，更新证据后再预测。",
                                   published_after_year=2019, wait_for_bohrium=wait)

    def artifact(self, *, refresh=False):
        path = self.root / "evidence.json"
        self.payload["evidence_id"] = "ev_" + digest({k: v for k, v in self.payload.items() if k != "evidence_id"})[:24]
        write_json(path, {"payload": self.payload, "sha256": digest(self.payload)})
        self.state.update(active_artifact=str(path), active_evidence_id=self.payload["evidence_id"],
                          artifacts={self.payload["evidence_id"]: str(path)})
        if refresh:
            record_evidence_refresh(self.state, self.payload)
        self.state["read_ids"] = [next(iter(self.payload["selected"].values()))[0]["id"]]
        return path

    def all_old(self):
        for rows in self.payload["selected"].values():
            for row in rows:
                row["metadata"].update(year=2019, publication_date="2019-01-01")

    def predict(self):
        return FPNTools(self.state, self.root).execute("predict_fpn", {
            "evidence_id": self.state["active_evidence_id"], "reason": "offline protocol fixture"})

    def test_no_constraint_preserves_historical_behavior(self):
        self.artifact()
        response = {"evidence_id": self.state["active_evidence_id"], "prompt_sha256": "fixture", "predictions": {}}
        with patch("fpn_agent.FPN工具.bridge_rpc", return_value=response) as bridge:
            self.assertTrue(self.predict()["ok"])
        self.assertEqual(bridge.call_count, 1)
        self.assertNotIn("evidence_validation", self.state)

    def test_resume_recomputes_instead_of_trusting_saved_passed(self):
        self.policy()
        self.all_old()
        self.artifact(refresh=True)
        self.state["resume_requirements"]["evidence_check"] = "passed"
        check = FPNTools(self.state, self.root).check_evidence("before_resume")
        self.assertFalse(check["ok"])
        self.assertEqual(check["stage"], "before_resume")
        self.assertEqual(check["recent_selected_count"], 0)

    def test_old_selected_blocks_before_any_prediction_rpc(self):
        self.policy()
        self.all_old()
        self.artifact(refresh=True)
        with patch("fpn_agent.FPN工具.bridge_rpc", side_effect=AssertionError("Must not generate")):
            result = self.predict()
        self.assertEqual(result["code"], "EVIDENCE_REQUIREMENT_UNMET")
        self.assertIn("has_recent_selected", result["evidence_check"]["missing_checks"])

    def test_many_candidates_do_not_substitute_for_recent_selected(self):
        self.policy()
        self.all_old()
        self.payload["candidate_count"] = 10000
        self.payload["offline_docs"][0]["metadata"]["year"] = 2024
        self.artifact(refresh=True)
        self.assertFalse(FPNTools(self.state, self.root).check_evidence("before_generation")["ok"])

    def test_recent_but_unrefreshed_batch_is_not_automatically_accepted(self):
        self.policy()
        self.artifact()
        check = FPNTools(self.state, self.root).check_evidence("before_generation")
        self.assertGreater(check["recent_selected_count"], 0)
        self.assertIn("refreshed_for_requirement", check["missing_checks"])

    def test_recent_refreshed_batch_passes_and_uses_unchanged_artifact(self):
        self.policy()
        path = self.artifact(refresh=True)
        response = {"evidence_id": self.state["active_evidence_id"], "prompt_sha256": "fixture", "predictions": {}}
        with patch("fpn_agent.FPN工具.bridge_rpc", return_value=response) as bridge:
            self.assertTrue(self.predict()["ok"])
        self.assertEqual(bridge.call_args.kwargs["artifact"], str(path))
        self.assertTrue(self.state["evidence_validation"]["ok"])

    def test_permission_flag_and_cached_success_do_not_prove_service_recovery(self):
        for status in (None, "cached_success", "not_requested"):
            with self.subTest(status=status):
                self.policy(wait=True)
                self.payload["online_enabled"] = True
                self.payload["online_retrieval"] = {} if status is None else {"status": status}
                self.artifact(refresh=True)
                check = FPNTools(self.state, self.root).check_evidence("before_generation")
                self.assertIn("bohrium_recovered", check["missing_checks"])

    def test_live_success_fixture_satisfies_explicit_recovery_requirement(self):
        self.policy(wait=True)
        self.payload["online_retrieval"] = {"status": "live_success", "returned_count": 100}
        self.artifact(refresh=True)
        self.assertTrue(FPNTools(self.state, self.root).check_evidence("before_generation")["ok"])

    def test_policy_changes_invalidate_the_previous_refresh_receipt(self):
        self.policy()
        self.artifact(refresh=True)
        self.assertTrue(evaluate_evidence(self.state, self.payload, stage="test")["ok"])
        self.policy()
        self.assertNotIn("evidence_refresh_receipt", self.state)
        self.assertFalse(evaluate_evidence(self.state, self.payload, stage="test")["ok"])

    def test_unknown_years_do_not_count_as_recent(self):
        self.policy()
        self.all_old()
        row = self.payload["selected"]["cutting_edge"][0]
        for meta in ({"year": None}, {"year": True}, {"year": "unknown"},
                     {"year": 2024, "publication_date": "invalid"}, {"year": 2026}):
            with self.subTest(meta=meta):
                row["metadata"] = meta
                self.artifact(refresh=True)
                check = evaluate_evidence(self.state, self.payload, stage="test")
                self.assertEqual(check["recent_selected_count"], 0)
                self.assertEqual(check["unknown_date_count"], 1)

    def test_future_day_and_inconsistent_years_block_generation(self):
        self.policy()
        row = self.payload["selected"]["cutting_edge"][0]
        for meta, field in (({"year": 2026, "publication_date": "2026-12-31"}, "after_cutoff_count"),
                            ({"year": 2027}, "after_cutoff_count"),
                            ({"year": 2027, "publication_date": "invalid"}, "after_cutoff_count"),
                            ({"year": 2024, "publication_date": "2023-06-01"}, "conflicting_date_count")):
            with self.subTest(meta=meta):
                row["metadata"] = meta
                self.artifact(refresh=True)
                check = evaluate_evidence(self.state, self.payload, stage="test")
                self.assertFalse(check["ok"])
                self.assertEqual(check[field], 1)

    def test_duplicate_selected_ids_are_not_double_counted(self):
        self.policy()
        self.payload["selected"]["cutting_edge"].append(copy.deepcopy(self.payload["selected"]["cutting_edge"][0]))
        self.artifact(refresh=True)
        self.assertEqual(evaluate_evidence(self.state, self.payload, stage="test")["selected_count"], 35)

    def test_changed_artifact_invalidates_receipt_even_with_same_evidence_id(self):
        self.policy()
        path = self.artifact(refresh=True)
        self.payload["context"] += "changed fixture"
        write_json(path, {"payload": self.payload, "sha256": digest(self.payload)})
        check = FPNTools(self.state, self.root).check_evidence("before_generation")
        self.assertIn("refreshed_for_requirement", check["missing_checks"])

    def test_missing_file_and_wrong_mapping_are_recoverable_observations(self):
        self.policy()
        self.artifact(refresh=True)
        self.state["active_artifact"] = str(self.root / "missing.json")
        check = FPNTools(self.state, self.root).check_evidence("before_resume")
        self.assertFalse(check["checks"]["evidence_readable"])
        self.artifact(refresh=True)
        self.state["artifacts"][self.state["active_evidence_id"]] = str(self.root / "other.json")
        self.assertFalse(FPNTools(self.state, self.root).check_evidence("before_generation")["ok"])

    def test_successful_retrieval_return_contains_the_actual_check(self):
        self.policy()
        path = self.artifact()
        response = {"artifact": str(path), **{key: self.payload[key] for key in (
            "evidence_id", "selected", "candidate_count", "debug", "missing_layers", "online_enabled")}}
        with patch("fpn_agent.FPN工具.bridge_rpc", return_value=response):
            result = FPNTools(self.state, self.root).execute("retrieve_fpn", {
                "search_query": "hollow core fiber", "library": "main", "reason": "offline fixture"})
        self.assertTrue(result["evidence_check"]["ok"])
        self.assertEqual(result["evidence_check"]["stage"], "after_retrieval")

    def test_resume_preflight_runs_before_the_next_model_decision(self):
        from fpn_agent.真实运行 import run_real
        from fpn_agent.控制器 import action
        from fpn_agent.运行器 import save_checkpoint
        seen = []
        class Controller:
            mode = "real_model_controller_fpn"
            model = "qwen3.8-flash"
            def decide(inner, state):
                seen.append(copy.deepcopy(state["evidence_validation"]))
                return action("stop", reason="offline fixture: waiting for evidence")
        self.policy()
        self.all_old()
        self.artifact(refresh=True)
        self.state.update(status="paused", steps=0)
        save_checkpoint(self.root, self.state)
        with patch("fpn_agent.FPN工具.bridge_rpc", side_effect=AssertionError("No RPC expected")):
            _, summary = run_real(self.state["task"]["query"], self.state["task"]["cutoff"], 2027,
                                  controller=Controller(), resume=self.root, allow_bohrium=True, output_fn=lambda *args: None)
        self.assertEqual(seen[0]["stage"], "before_resume")
        self.assertFalse(seen[0]["ok"])
        self.assertEqual(summary["status"], "paused")

    def test_pending_rpc_stays_blocked_before_any_model_or_tool_decision(self):
        from fpn_agent.真实运行 import run_real
        from fpn_agent.运行器 import save_checkpoint
        class Controller:
            mode = "real_model_controller_fpn"
            model = "qwen3.8-flash"
            def decide(inner, state):
                raise AssertionError("No model retry expected")
        self.policy()
        self.artifact()
        self.state.update(status="paused", pending_rpc="unknown_request.json")
        save_checkpoint(self.root, self.state)
        with self.assertRaises(ValueError):
            run_real(self.state["task"]["query"], self.state["task"]["cutoff"], 2027,
                     controller=Controller(), resume=self.root, allow_bohrium=True)

    def test_offline_protocol_checkpoints_are_not_live_agent_runs(self):
        from fpn_agent.真实运行 import run_real
        from fpn_agent.运行器 import save_checkpoint
        class Controller:
            mode = "real_model_controller_fpn"
            model = "qwen3.8-flash"
        self.state.update(status="paused", offline_verification=True)
        save_checkpoint(self.root, self.state)
        with self.assertRaises(ValueError):
            run_real(self.state["task"]["query"], self.state["task"]["cutoff"], 2027,
                     controller=Controller(), resume=self.root, allow_bohrium=True)

    def test_cache_only_backend_cannot_be_silently_reenabled_on_resume(self):
        from fpn_agent.真实运行 import run_real
        from fpn_agent.运行器 import save_checkpoint
        class Controller:
            mode = "real_model_controller_fpn"
            model = "qwen3.8-flash"
            def decide(inner, state):
                raise AssertionError("Must stop before a controller request")
        self.state.update(status="paused", backend_cache_only=True)
        save_checkpoint(self.root, self.state)
        with self.assertRaises(ValueError):
            run_real(self.state["task"]["query"], self.state["task"]["cutoff"], 2027,
                     controller=Controller(), resume=self.root, allow_bohrium=True)

    def test_native_controller_actually_receives_guard_and_failed_tool_result(self):
        from fpn_agent.真实运行 import make_controller
        self.policy()
        self.all_old()
        self.artifact(refresh=True)
        result = self.predict()
        self.state.update(real_tools=True, steps=1, new_model_calls=0, model_cache_hits=0)
        self.state["history"] = [{"action": {"name": "predict_fpn", "arguments": {
            "evidence_id": self.state["active_evidence_id"], "reason": "fixture"}}, "result": result}]
        captured = []
        def transport(body):
            captured.append(body)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "offline-native-call", "type": "function",
                "function": {"name": "retrieve_fpn", "arguments": json.dumps({"search_query": "hollow core fiber recent research",
                "library": "main", "reason": "fixture: respond to missing recent evidence"})}}]}}]}
        config = {"AGENT_MODEL_NAME": "qwen3.8-flash", "AGENT_MODEL_API_KEY": "offline-only",
                  "AGENT_MODEL_BASE_URL": "https://example.invalid/v1"}
        (self.root / "data").mkdir()
        with patch("fpn_agent.控制器.ROOT", self.root):
            chosen = make_controller(True, config=config, transport=transport).decide(self.state)
        self.assertEqual(chosen["name"], "retrieve_fpn")
        first = json.loads(captured[0]["messages"][1]["content"])
        self.assertEqual(first["user_constraints"], self.state["user_constraints"])
        self.assertFalse(first["evidence_validation"]["ok"])
        self.assertEqual(json.loads(captured[0]["messages"][-1]["content"])["code"], "EVIDENCE_REQUIREMENT_UNMET")


if __name__ == "__main__":
    unittest.main()
