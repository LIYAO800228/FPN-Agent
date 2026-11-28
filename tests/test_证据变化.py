import copy
import json
import unittest
from pathlib import Path

from fpn_agent.证据变化 import extract_selected_ids


class SelectedIdExtractionTests(unittest.TestCase):
    def test_synthetic_batches_each_have_35_unique_ids_without_mutation(self):
        directory = Path(__file__).resolve().parents[1] / "examples/协议样例"
        for name in ("evidence_1.json", "evidence_2.json"):
            with self.subTest(file=name):
                selected = json.loads((directory / name).read_text(encoding="utf-8"))["payload"]["selected"]
                original = copy.deepcopy(selected)
                result = extract_selected_ids(selected)
                self.assertEqual(result["raw_count"], 35)
                self.assertEqual(len(result["paper_ids"]), 35)
                self.assertEqual(result["duplicate_occurrences"], 0)
                self.assertEqual(selected, original)

    def test_duplicate_occurrences_count_extra_entries_and_keep_first_order(self):
        selected = {"foundational": [{"id": "A"}, {"id": "A"}, {"id": "B"}],
                    "developmental": [{"id": "A"}]}
        self.assertEqual(extract_selected_ids(selected), {
            "paper_ids": ["A", "B"], "raw_count": 4, "duplicate_occurrences": 2})

    def test_layer_key_insertion_order_is_not_paper_ranking(self):
        selected = {"cutting_edge": [{"id": "C"}], "foundational": [{"id": "A"}],
                    "developmental": [{"id": "B"}]}
        self.assertEqual(extract_selected_ids(selected)["paper_ids"], ["A", "B", "C"])

    def test_paper_list_order_is_preserved(self):
        first = {"developmental": [{"id": "A"}, {"id": "B"}, {"id": "C"}]}
        second = {"developmental": [{"id": "C"}, {"id": "A"}, {"id": "B"}]}
        self.assertEqual(extract_selected_ids(first)["paper_ids"], ["A", "B", "C"])
        self.assertEqual(extract_selected_ids(second)["paper_ids"], ["C", "A", "B"])

    def test_empty_selection_is_a_valid_empty_input(self):
        self.assertEqual(extract_selected_ids({}), {
            "paper_ids": [], "raw_count": 0, "duplicate_occurrences": 0})

    def test_padded_id_does_not_count_as_new_evidence(self):
        selected = {"foundational": [{"id": " A "}], "cutting_edge": [{"id": "A"}]}
        self.assertEqual(extract_selected_ids(selected), {
            "paper_ids": ["A"], "raw_count": 2, "duplicate_occurrences": 1})
        self.assertEqual(selected["foundational"][0]["id"], " A ")

    def test_missing_or_invalid_id_is_not_silently_skipped(self):
        with self.assertRaises(KeyError):
            extract_selected_ids({"foundational": [{}]})
        for paper_id in (None, 3, " "):
            with self.subTest(paper_id=paper_id):
                with self.assertRaises(ValueError):
                    extract_selected_ids({"foundational": [{"id": paper_id}]})


if __name__ == "__main__":
    unittest.main()
