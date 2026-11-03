from __future__ import annotations

from pathlib import Path

from .基础 import ROOT, digest, evidence_hash, file_hash, normalized_papers, read_json, task_from_record, write_json


def prepare(source, destination=None):
    source = Path(source).resolve()
    record = read_json(source)
    task = task_from_record(record)
    papers = normalized_papers(record["evidence"])
    snapshot = {"schema": "fpn_agent_snapshot_v1", "task": task, "papers": papers,
                "predictions": record["predictions"], "source": {"path": str(source),
                    "sha256": file_hash(source), "run_id": record["run_id"],
                    "original_trace_id": record.get("observability", {}).get("trace_id")},
                "evidence_hash": evidence_hash(papers), "task_hash": digest(task),
                "boundary": "Historical selected evidence, not the full 199-document candidate pool. No GT imported."}
    snapshot["snapshot_hash"] = digest(snapshot)
    destination = Path(destination or ROOT / "data/cache/hcf_snapshot.json")
    write_json(destination, snapshot)
    return snapshot


class Cache:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "data/cache/hcf_snapshot.json")
        self.snapshot = read_json(self.path)
        content = dict(self.snapshot)
        expected = content.pop("snapshot_hash")
        if digest(content) != expected:
            raise ValueError("Snapshot integrity failure")
        if evidence_hash(content["papers"]) != content["evidence_hash"]:
            raise ValueError("Evidence integrity failure")
        if digest(content["task"]) != content["task_hash"]:
            raise ValueError("Task integrity failure")

    @property
    def task(self):
        return dict(self.snapshot["task"])

    def matches(self, task):
        return digest(task) == self.snapshot["task_hash"]

    def forecast(self, task, papers):
        if not self.matches(task) or evidence_hash(papers) != self.snapshot["evidence_hash"]:
            return None
        return self.snapshot["predictions"]
