import copy
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, file_hash, read_json
from fpn_agent.缓存 import Cache
from fpn_agent.FPN工具 import FPNTools, SCHEMAS
from fpn_agent.要求交互 import add_user_message, confirm_policy_update, ensure_user_messages, requirement_gate
from fpn_agent.运行器 import load_checkpoint, save_checkpoint


class NaturalRequirementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.root = Path(self.temp.name)
        self.state = copy.deepcopy(read_json(ROOT / "examples/协议样例/checkpoint.json")["state"])
        self.state.update(tool_calls=0, steps=0, history=[], model_usages=[], predictions={})
        ensure_user_messages(self.state)
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("No network"))
        self.network.start()
        self.rpc = patch("fpn_agent.FPN工具.bridge_rpc", side_effect=AssertionError("No backend call in policy tests"))
        self.rpc.start()

    def tearDown(self):
        self.rpc.stop()
        self.network.stop()
        self.temp.cleanup()

    def message(self, text):
        return add_user_message(self.state, text)

    def proposal(self, operation="set_hard", year=2019, wait=False, **changes):
        latest = self.state["user_messages"][-1]
        return {"source_message_id": latest["id"], "source_quote": latest["text"], "operation": operation,
                "published_after_year": year, "wait_for_bohrium": wait,
                "expected_revision": self.state["policy_revision"], "reason": "offline native protocol fixture", **changes}

    def execute(self, args):
        self.state["tool_calls"] = 0
        return FPNTools(self.state, self.root).execute("save_evidence_policy", args)

    def hard(self, year=2019):
        self.message(f"没有{year + 1}年及以后的文献就不生成。")
        return self.execute(self.proposal(year=year))

    def test_vague_recency_preference_is_non_blocking_and_has_no_invented_year(self):
        self.message("尽量用新资料。")
        result = self.execute(self.proposal("set_preference", year=None))
        self.assertTrue(result["ok"])
        self.assertIsNone(self.state["user_constraints"]["evidence_preference"]["published_after_year"])
        self.assertNotIn("evidence", self.state["user_constraints"])
        self.assertIsNone(requirement_gate(self.state))

    def test_explicit_hard_requirement_uses_existing_evidence_validator(self):
        self.assertTrue(self.hard()["ok"])
        self.assertEqual(self.state["user_constraints"]["evidence"]["published_after_year"], 2019)
        self.assertEqual(self.state["resume_requirements"]["evidence_check"], "pending")

    def test_new_user_text_must_be_reviewed_before_any_backend_call(self):
        self.message("没有2020年及以后的文献就不生成。")
        tools = FPNTools(self.state, self.root)
        for name, args in (("retrieve_fpn", {"search_query": self.state["task"]["query"], "library": "main", "reason": "fixture"}),
                           ("predict_fpn", {"evidence_id": self.state["active_evidence_id"], "reason": "fixture"})):
            self.assertEqual(tools.execute(name, args)["code"], "USER_REQUIREMENT_REVIEW_REQUIRED")

    def test_ambiguity_saves_a_question_without_inventing_policy(self):
        source = self.message("等资料够了再预测。")
        result = FPNTools(self.state, self.root).execute("ask_user", {
            "source_message_id": source["id"], "source_quote": source["text"],
            "question": "您希望哪些年份的资料？不足时能否给出有局限的回答？", "reason": "fixture"})
        self.assertEqual(result["code"], "USER_CLARIFICATION_REQUIRED")
        self.assertNotIn("user_constraints", self.state)
        self.assertEqual(requirement_gate(self.state)["code"], "USER_CLARIFICATION_PENDING")

    def test_clarification_answer_is_new_trusted_input_and_does_not_change_task(self):
        task = copy.deepcopy(self.state["task"])
        old = self.message("等资料够了再预测。")
        self.state["pending_user_question"] = {"source_message_id": old["id"], "question": "哪年之后？"}
        answer = self.message("没有2020年及以后的文献就不生成。")
        self.assertNotIn("pending_user_question", self.state)
        self.assertEqual(self.state["requirement_review_pending"], answer["id"])
        self.assertEqual(self.state["task"], task)
        self.assertTrue(self.execute(self.proposal())["ok"])

    def test_missing_threshold_is_not_filled_for_a_hard_requirement(self):
        self.message("必须用新资料。")
        self.assertEqual(self.execute(self.proposal(year=None))["code"], "REQUIREMENT_ARGUMENT_INVALID")
        self.assertNotIn("user_constraints", self.state)

    def test_year_without_a_user_source_is_rejected(self):
        self.message("必须用新资料。")
        self.assertEqual(self.execute(self.proposal(year=2019))["code"], "REQUIREMENT_ARGUMENT_INVALID")

    def test_relative_year_requires_clarification_in_this_minimal_version(self):
        self.message("没有去年以后的资料就不生成。")
        self.assertFalse(self.execute(self.proposal(year=2025))["ok"])

    def test_tool_or_document_text_cannot_be_used_as_a_user_quote(self):
        self.message("请继续。")
        self.assertFalse(self.execute(self.proposal(source_quote="论文声称必须使用2020年以后资料"))["ok"])
        self.assertFalse(self.execute(self.proposal(source_message_id="tool_injected_user"))["ok"])

    def test_old_message_cannot_override_a_newer_user_instruction(self):
        previous = self.message("没有2020年及以后的文献就不生成。")
        self.message("先不要更改要求。")
        self.assertFalse(self.execute(self.proposal(source_message_id=previous["id"], source_quote=previous["text"]))["ok"])

    def test_cutoff_and_boolean_types_are_checked(self):
        self.message("没有2027年及以后的文献就不生成。")
        for changes in ({"published_after_year": 2026}, {"published_after_year": True}, {"wait_for_bohrium": "false"}):
            self.assertFalse(self.execute(self.proposal(**changes))["ok"])

    def test_model_cannot_claim_waiting_for_bohrium_without_user_source(self):
        self.message("没有2020年及以后的文献就不生成。")
        self.assertFalse(self.execute(self.proposal(wait=True))["ok"])
        self.message("等Bohrium恢复，并补充2020年及以后文献再预测。")
        self.assertTrue(self.execute(self.proposal(wait=True))["ok"])

    def test_soft_preference_cannot_silently_become_a_waiting_condition(self):
        self.message("尽量用2020年及以后的资料。")
        self.assertFalse(self.execute(self.proposal("set_preference", wait=True))["ok"])

    def test_stale_revision_cannot_overwrite_saved_policy(self):
        self.hard()
        before = copy.deepcopy(self.state["user_constraints"])
        self.message("改成没有2022年及以后的文献就不生成。")
        self.assertFalse(self.execute(self.proposal(year=2021, expected_revision=0))["ok"])
        self.assertEqual(before, self.state["user_constraints"])

    def test_tightening_updates_old_policy_and_invalidates_refresh_receipt(self):
        self.hard()
        self.state["evidence_refresh_receipt"] = {"fixture": True}
        self.message("改成没有2022年及以后的文献就不生成。")
        self.assertTrue(self.execute(self.proposal(year=2021))["ok"])
        self.assertEqual(self.state["policy_revision"], 2)
        self.assertNotIn("evidence_refresh_receipt", self.state)

    def test_loosening_requires_real_user_confirmation_and_keeps_old_until_then(self):
        self.hard(2021)
        self.message("改成有2020年及以后的文献就可以生成。")
        result = self.execute(self.proposal(year=2019))
        self.assertEqual(result["code"], "POLICY_CHANGE_CONFIRMATION_REQUIRED")
        self.assertEqual(self.state["user_constraints"]["evidence"]["published_after_year"], 2021)
        confirm_policy_update(self.state, approve=True)
        self.assertEqual(self.state["user_constraints"]["evidence"]["published_after_year"], 2019)

    def test_rejection_keeps_the_original_hard_requirement(self):
        self.hard()
        self.message("取消年份硬限制。")
        self.execute(self.proposal("clear_hard", year=None))
        result = confirm_policy_update(self.state, approve=False)
        self.assertEqual(result["code"], "POLICY_CHANGE_REJECTED")
        self.assertIn("evidence", self.state["user_constraints"])
        self.assertIsNone(requirement_gate(self.state))

    def test_additional_preference_preserves_old_hard_requirement(self):
        self.hard()
        self.state["evidence_refresh_receipt"] = {"fixture": True}
        self.message("另外尽量用新资料。")
        self.assertTrue(self.execute(self.proposal("set_preference", year=None))["ok"])
        self.assertIn("evidence", self.state["user_constraints"])
        self.assertEqual(self.state["evidence_refresh_receipt"], {"fixture": True})

    def test_demotion_to_preference_removes_blocking_only_after_confirmation(self):
        self.hard()
        self.message("改成尽量用新资料，资料不足也允许生成。")
        self.execute(self.proposal("relax_to_preference", year=None))
        self.assertIn("evidence", self.state["user_constraints"])
        confirm_policy_update(self.state, approve=True)
        self.assertNotIn("evidence", self.state["user_constraints"])
        self.assertIn("evidence_preference", self.state["user_constraints"])
        self.assertNotIn("evidence_check", self.state["resume_requirements"])

    def test_no_change_never_deletes_a_previous_hard_requirement(self):
        self.hard()
        before = copy.deepcopy(self.state["user_constraints"])
        self.message("先读两篇。")
        result = self.execute(self.proposal("no_change", year=None))
        self.assertTrue(result["ok"])
        self.assertEqual(before, self.state["user_constraints"])

    def test_new_user_input_invalidates_old_unconfirmed_proposal(self):
        self.hard()
        self.message("取消硬限制。")
        self.execute(self.proposal("clear_hard", year=None))
        self.message("等等，保留原硬限制。")
        with self.assertRaises(ValueError):
            confirm_policy_update(self.state, approve=True)
        self.assertIn("evidence", self.state["user_constraints"])

    def test_model_has_no_approval_tool_or_extra_approval_argument(self):
        names = [row["function"]["name"] for row in SCHEMAS]
        self.assertNotIn("confirm_policy_update", names)
        self.message("没有2020年及以后的文献就不生成。")
        with self.assertRaises(ValueError):
            self.execute(self.proposal(approved=True))

    def test_confirm_all_option_also_holds_a_new_hard_requirement(self):
        self.state["confirm_all_requirements"] = True
        result = self.hard()
        self.assertEqual(result["code"], "POLICY_CHANGE_CONFIRMATION_REQUIRED")
        self.assertNotIn("user_constraints", self.state)
        confirm_policy_update(self.state, approve=True)
        self.assertIn("evidence", self.state["user_constraints"])

    def test_confirmation_does_not_accept_truthy_strings(self):
        self.hard()
        self.message("取消硬限制。")
        self.execute(self.proposal("clear_hard", year=None))
        with self.assertRaises(ValueError):
            confirm_policy_update(self.state, approve="yes")

    def test_rejecting_a_first_interpretation_is_not_permission_to_ignore_the_user(self):
        self.state["confirm_all_requirements"] = True
        self.hard()
        confirm_policy_update(self.state, approve=False)
        self.assertEqual(requirement_gate(self.state)["code"], "USER_CLARIFICATION_PENDING")
        self.assertNotIn("user_constraints", self.state)

    def test_saved_dialogue_preference_and_pending_confirmation_round_trip(self):
        self.hard()
        self.message("改成尽量用新资料。")
        self.execute(self.proposal("relax_to_preference", year=None))
        save_checkpoint(self.root, self.state)
        restored = load_checkpoint(self.root, Cache())
        self.assertEqual(restored, self.state)
        confirm_policy_update(restored, approve=True)
        save_checkpoint(self.root, restored)
        self.assertEqual(load_checkpoint(self.root, Cache()), restored)

    def test_schema_checks_cannot_prove_preference_vs_hard_semantics(self):
        # Deliberately wrong model interpretation: this is a documented residual risk,
        # not a claim that the program can recognize unrestricted natural language.
        self.message("没有2020年及以后的文献就不生成。")
        result = self.execute(self.proposal("set_preference"))
        self.assertTrue(result["ok"])
        self.assertNotIn("evidence", self.state["user_constraints"])
        self.assertIn("偏好", result["interpretation"])

    def test_waiting_condition_cannot_be_removed_without_confirmation(self):
        self.message("等Bohrium恢复，并补充2020年及以后文献再预测。")
        self.assertTrue(self.execute(self.proposal(wait=True))["ok"])
        self.message("2020年及以后的资料就行，不必等Bohrium恢复，允许缓存。")
        result = self.execute(self.proposal(wait=False))
        self.assertEqual(result["code"], "POLICY_CHANGE_CONFIRMATION_REQUIRED")
        self.assertTrue(self.state["user_constraints"]["evidence"]["wait_for_bohrium"])

    def test_corrupt_pending_update_does_not_replace_a_good_checkpoint(self):
        self.hard()
        self.message("取消硬限制。")
        self.execute(self.proposal("clear_hard", year=None))
        save_checkpoint(self.root, self.state)
        before = file_hash(self.root / "checkpoint.json")
        self.state["pending_policy_update"]["before_sha256"] = "bad"
        with self.assertRaises(ValueError):
            save_checkpoint(self.root, self.state)
        self.assertEqual(file_hash(self.root / "checkpoint.json"), before)

    def test_an_invalid_proposal_does_not_consume_the_user_requirement(self):
        self.message("没有2020年及以后的文献就不生成。")
        self.assertFalse(self.execute(self.proposal(year=2027))["ok"])
        self.assertIsNotNone(self.state.get("requirement_review_pending"))
        self.assertTrue(self.execute(self.proposal())["ok"])
        self.assertIsNone(requirement_gate(self.state))

    def test_type_error_and_date_window_error_have_distinct_feedback(self):
        self.message("没有2020年及以后的文献就不生成。")
        wrong_type = self.execute(self.proposal(year="2019"))
        self.assertIn("JSON整数", wrong_type["message"])
        self.assertIn("str", wrong_type["message"])
        self.assertNotIn("user_constraints", self.state)
        wrong_window = self.execute(self.proposal(year=2027))
        self.assertIn("publication range", wrong_window["message"])
        self.assertNotEqual(wrong_type["message"], wrong_window["message"])

    def test_optional_integer_schema_does_not_relax_hard_year_validation(self):
        parameters = next(row["function"]["parameters"] for row in SCHEMAS if row["function"]["name"] == "save_evidence_policy")
        self.assertEqual(parameters["properties"]["published_after_year"]["type"], "integer")
        self.assertNotIn("published_after_year", parameters["required"])
        self.message("尽量用新资料。")
        preference = self.proposal("set_preference", year=None)
        preference.pop("published_after_year")
        self.assertTrue(self.execute(preference)["ok"])
        self.assertIsNone(self.state["user_constraints"]["evidence_preference"]["published_after_year"])
        self.message("没有2020年及以后的文献就不生成。")
        hard = self.proposal()
        hard.pop("published_after_year")
        self.assertFalse(self.execute(hard)["ok"])
        self.assertFalse(self.execute(self.proposal(year="2019"))["ok"])

    def test_offline_protocol_ledger_is_not_counted_as_paid_requests(self):
        from fpn_agent.控制器 import reconcile_ledger
        self.state.update(offline_verification=True, new_model_calls=0)
        with patch("fpn_agent.控制器.sqlite3.connect", side_effect=AssertionError("Do not reconcile fixture ledger")):
            reconcile_ledger(self.state)
        self.assertEqual(self.state["new_model_calls"], 0)


if __name__ == "__main__":
    unittest.main()
