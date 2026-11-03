from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from .基础 import ROOT, digest, file_hash, read_json, write_json

SOURCE_FILES = ("src/retrieval.py", "src/main.py", "src/config.py", "src/vector_store.py",
                "src/ranking_calibration.py", "src/utils.py", "src/online_retriever.py", "src/运行追踪.py")


def source_identity(rag_root):
    root = Path(rag_root)
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def pin_sources():
    config = read_json(ROOT / "configs/FPN桥接.json")
    identity = source_identity(config["rag_root"])
    path = ROOT / "data/fpn_source_identity.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("FPN源码身份变化，请先审查，不自动重置桥接基线")
    write_json(path, identity)
    return identity


def extract_main_contract(rag_root):
    path = Path(rag_root) / "src/main.py"
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    required = {"parse_llm_json_output", "format_explicit_query_context", "format_etps_for_injection"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in required]
    literal = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FPN_ULTIMATE_PROMPT_TEMPLATE" for t in node.targets))
    if len(functions) != len(required):
        raise ValueError("原主程序Prompt/解析接口缺失")
    namespace = {"re": re, "json": json}
    selected = ast.Module(body=functions, type_ignores=[])
    exec(compile(selected, str(path), "exec"), namespace)
    template = ast.literal_eval(literal.value)
    return {"template": template, "template_sha256": digest(template), **{name: namespace[name] for name in required}}


def scalar_from_source(path, name):
    for node in ast.parse(Path(path).read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("原常量不存在：" + name)


def validate_prediction(rows, top_k=5):
    fields = {"core_technology", "relation_function", "application_target"}
    return isinstance(rows, list) and len(rows) == top_k and all(isinstance(row, dict) and set(row) == fields and all(isinstance(value, str) and value.strip() for value in row.values()) for row in rows)
