import copy
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpn_agent.基础 import ROOT, digest, file_hash, read_json, write_json
from fpn_agent.缓存 import Cache
from fpn_agent.用户限制 import record_evidence_constraint
from fpn_agent.运行器 import load_checkpoint, save_checkpoint

SOURCE = ROOT / "examples/协议样例/checkpoint.json"


class ConstraintStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "reports")
        self.directory = Path(self.temp.name)
        self.cache = Cache()
        self.state = copy.deepcopy(read_json(SOURCE)["state"])
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("No network in storage tests"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temp.cleanup()

    def attach(self, **changes):
        parameters = {"user_text": "不接受仅2019年及以前资料，等Bohrium恢复后补查。",
                      "published_after_year": 2019, "wait_for_bohrium": True}
        record_evidence_constraint(self.state, **{**parameters, **changes})

    def test_existing_checkpoint_without_constraints_still_round_trips(self):
        self.assertNotIn("user_constraints", self.state)
        save_checkpoint(self.directory, self.state)
        self.assertEqual(load_checkpoint(self.directory, self.cache), self.state)

    def test_constraints_and_pending_refresh_survive_save_and_load(self):
        self.attach()
        expected = copy.deepcopy(self.state)
        save_checkpoint(self.directory, self.state)
        self.state["user_constraints"]["evidence"]["published_after_year"] = 2021
        restored = load_checkpoint(self.directory, self.cache)
        self.assertEqual(restored, expected)
        self.assertEqual(restored["resume_requirements"], {"refresh_evidence": True, "evidence_check": "pending"})

    def test_other_state_and_other_user_constraints_are_preserved(self):
        self.state["user_constraints"] = {"report_language": "zh"}
        self.state["resume_requirements"] = {"unrelated_requirement": True}
        before = copy.deepcopy(self.state)
        self.attach()
        self.assertEqual(self.state["user_constraints"]["report_language"], "zh")
        self.assertTrue(self.state["resume_requirements"]["unrelated_requirement"])
        for key, value in before.items():
            if key not in {"user_constraints", "resume_requirements"}:
                self.assertEqual(self.state[key], value)

    def test_boolean_and_impossible_years_are_rejected_before_mutation(self):
        for year in (True, "2019", 0, 2026, 2027):
            with self.subTest(year=year):
                before = copy.deepcopy(self.state)
                with self.assertRaises(ValueError):
                    self.attach(published_after_year=year)
                self.assertEqual(self.state, before)

    def test_blank_text_and_non_boolean_source_flag_are_rejected(self):
        for change in ({"user_text": " "}, {"wait_for_bohrium": "true"}):
            with self.subTest(change=change):
                before = copy.deepcopy(self.state)
                with self.assertRaises(ValueError):
                    self.attach(**change)
                self.assertEqual(self.state, before)

    def test_save_rejects_invalid_requirement_without_replacing_good_file(self):
        save_checkpoint(self.directory, self.state)
        before_hash = file_hash(self.directory / "checkpoint.json")
        self.state["user_constraints"] = {"evidence": {"user_text": "invalid", "published_after_year": 2027, "wait_for_bohrium": True}}
        with self.assertRaises(ValueError):
            save_checkpoint(self.directory, self.state)
        self.assertEqual(file_hash(self.directory / "checkpoint.json"), before_hash)

    def test_load_validates_requirements_even_if_json_hash_is_consistent(self):
        self.attach()
        self.state["user_constraints"]["evidence"]["wait_for_bohrium"] = "false"
        write_json(self.directory / "checkpoint.json", {"schema": "fpn_agent_checkpoint_v1", "state": self.state, "sha256": digest(self.state)})
        with self.assertRaises(ValueError):
            load_checkpoint(self.directory, self.cache)

    def test_resume_requirement_types_are_checked_on_readback(self):
        self.attach()
        valid = copy.deepcopy(self.state)
        for resume in (None, {"refresh_evidence": "true", "evidence_check": "pending"},
                       {"refresh_evidence": True, "evidence_check": "anything"}):
            with self.subTest(resume=resume):
                state = {**valid, "resume_requirements": resume}
                write_json(self.directory / "checkpoint.json", {"schema": "fpn_agent_checkpoint_v1", "state": state, "sha256": digest(state)})
                with self.assertRaises(ValueError):
                    load_checkpoint(self.directory, self.cache)

    def test_source_fixture_is_not_modified(self):
        before_hash = file_hash(SOURCE)
        self.attach()
        save_checkpoint(self.directory, self.state)
        load_checkpoint(self.directory, self.cache)
        self.assertEqual(file_hash(SOURCE), before_hash)


if __name__ == "__main__":
    unittest.main()
