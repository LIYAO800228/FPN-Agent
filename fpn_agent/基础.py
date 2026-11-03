from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {"long": "foundational", "mid": "developmental", "short": "cutting_edge"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".agent-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def task_from_record(record):
    p = record["parameters"]
    return {"query": p["query"], "cutoff": p["evidence_cutoff_date"],
            "start_year": p["start_year"], "years": p["num_years"], "top_k": p["top_k"]}


def task_issues(task):
    try:
        cutoff = date.fromisoformat(task["cutoff"])
        if type(task["start_year"]) is not int or not 1900 <= task["start_year"] <= 2200:
            return ["目标年份无效"]
        if cutoff >= date(task["start_year"], 1, 1):
            return ["证据截止日期必须早于预测年份开始"]
        if type(task["years"]) is not int or type(task["top_k"]) is not int or task["years"] != 1 or task["top_k"] != 5:
            return ["第一版只支持下一目标年5条预测"]
        if not isinstance(task["query"], str) or len(task["query"].strip()) < 12:
            return ["请给出明确的科研主题和预测任务"]
    except (KeyError, TypeError, ValueError):
        return ["问题、年份或截止日期缺失/无效"]
    return []


def normalized_papers(evidence):
    papers = []
    for layer, rows in evidence.items():
        layer = LAYERS.get(layer, layer)
        if layer not in LAYERS.values():
            raise ValueError("Unknown evidence layer")
        for row in rows:
            meta = row["metadata"]
            body = {"layer": layer, "title": str(meta.get("title", "")),
                    "text": str(row["page_content"]), "metadata": meta}
            papers.append({"id": "p_" + digest(body)[:20], **body})
    return papers


def evidence_hash(papers):
    return digest(papers)


def validate_limits(limits):
    bounds = {"max_steps": (1, 12), "max_supplements": (0, 1), "max_tool_calls": (0, 12),
              "max_retries": (0, 1), "max_read_papers": (1, 5)}
    for key, (low, high) in bounds.items():
        if type(limits.get(key)) is not int or not low <= limits[key] <= high:
            raise ValueError(f"Invalid limit: {key} must be {low}..{high}")


def source_fingerprints(rag_root):
    root = Path(rag_root).resolve()
    files = []
    for relative in ("src", "tools/observability", "scripts/09_观测与回归"):
        files.extend((root / relative).rglob("*.py"))
    files.extend((root / "configs").glob("*.json"))
    return {str(path.relative_to(root)): file_hash(path) for path in sorted(files) if path.is_file()}
