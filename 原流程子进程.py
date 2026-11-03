from __future__ import annotations

import ast
import json
import os
import sys
import types
from pathlib import Path
from typing import List

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
OWN_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN_ROOT))

from fpn_agent.基础 import digest, file_hash, read_json, write_json
from fpn_agent.原流程契约 import extract_main_contract, scalar_from_source, source_identity, validate_prediction
from fpn_agent.桥接网关 import BackendFailure, Gateway
from fpn_agent.真实运行 import real_config

LAYERS = {"long": "foundational", "mid": "developmental", "short": "cutting_edge"}


def owned(path):
    result = Path(path).resolve()
    if not result.is_relative_to(OWN_ROOT):
        raise ValueError("桥接输出只能位于FPN-Agent目录")
    return result


def install_write_guard():
    # Python-level containment; final source/index hashes provide an independent check.
    def guard(event, args):
        paths = []
        if event == "open":
            path, mode, flags = args
            if isinstance(path, (str, bytes, os.PathLike)) and ((isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))):
                paths = [path]
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod"}:
            paths = [args[0]]
        elif event in {"os.rename", "os.replace"}:
            paths = [args[0], args[1]]
        for path in paths:
            owned(os.fsdecode(path))
    sys.addaudithook(guard)


def serialize_doc(doc, canonical):
    metadata = json.loads(json.dumps(doc.metadata, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return {"id": "p_" + digest(canonical(doc))[:20], "page_content": doc.page_content, "metadata": metadata}


def install_original(config, gateway, library):
    import numpy as np
    from langchain_core.embeddings import Embeddings
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    rag = Path(config["rag_root"])
    index = (rag / config["libraries"][library]).resolve()
    if not index.is_relative_to(rag / "data/vector_store"):
        raise ValueError("索引不在白名单")
    stub = types.ModuleType("config")

    def get_role(role):
        def invoke(value):
            if isinstance(value, str):
                text = value
            else:
                messages = value.to_messages()
                if len(messages) != 1 or messages[0].type != "human":
                    raise BackendFailure("原角色接口不是单条用户Prompt，需审查序列化")
                text = messages[0].content
            return AIMessage(content=gateway.chat(text, role))
        return RunnableLambda(invoke)

    class RawEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return gateway.embed(texts)

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    source = rag / "src/config.py"
    node = next(n for n in ast.parse(source.read_text(encoding="utf-8-sig")).body if isinstance(n, ast.ClassDef) and n.name == "RobustNormalizedEmbeddings")
    namespace = {"Embeddings": Embeddings, "np": np, "List": List}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    stub.embeddings_model = namespace["RobustNormalizedEmbeddings"](RawEmbeddings())
    stub.SEMANTIC_SIGNAL_THRESHOLD = scalar_from_source(source, "SEMANTIC_SIGNAL_THRESHOLD")
    stub.INDEX_PATH = str(index)
    stub.get_role_llm = get_role
    stub.llm = get_role("qa_simple")
    stub.llm_for_sync_tasks = get_role("auxiliary_sync")
    stub.PaidRoleFailure = BackendFailure
    stub.BOHRIUM_API_KEY = "agent-local-transport" if gateway.allow_bohrium else None
    sys.modules["config"] = stub
    sys.path.insert(0, str(rag / "src"))
    import 运行追踪 as tracing
    tracing.CONFIG = OWN_ROOT / "configs/原追踪禁用.json"
    import retrieval
    import vector_store
    import online_retriever

    class Response:
        status_code = 200

        def __init__(self, raw):
            self.raw = raw

        def raise_for_status(self):
            pass

        def json(self):
            return self.raw

    def post(url, headers=None, data=None, timeout=None):
        if url != online_retriever.BOHRIUM_API_URL:
            raise BackendFailure("非预期Bohrium地址")
        raw = gateway.call("bohrium", "online_retrieval", json.loads(data))
        cached = gateway.calls[-1]["cached"]
        gateway.online_retrieval = {"status": "cached_success" if cached else "live_success",
                                    "request_key": gateway.calls[-1]["request_key"],
                                    "returned_count": len(raw.get("data") or [])}
        return Response(raw)
    online_retriever.requests = types.SimpleNamespace(post=post)
    if "生成模型角色客户端" in sys.modules:
        raise BackendFailure("错误导入原项目模型客户端")
    return retrieval, vector_store, stub, index


def validate_artifact(path, task, expected_source):
    artifact = read_json(owned(path))
    payload = artifact["payload"]
    expected_id = "ev_" + digest({key: value for key, value in payload.items() if key != "evidence_id"})[:24]
    if artifact["sha256"] != digest(payload) or payload["evidence_id"] != expected_id or payload["task"] != task or payload["source_identity"] != expected_source:
        raise ValueError("证据身份、任务或源码不匹配；不生成")
    return payload


def dispatch(request, config, gateway):
    rag = Path(config["rag_root"])
    identity = source_identity(rag)
    if identity != read_json(OWN_ROOT / "data/fpn_source_identity.json"):
        raise ValueError("原源码已变化，请先审查")
    operation = request["operation"]
    task = request.get("task")
    contract = extract_main_contract(rag)
    if operation == "predict":
        evidence = validate_artifact(request["artifact"], task, identity)
        context = contract["format_explicit_query_context"](task["query"], evidence["context"])
        prompt = contract["template"].format(context=context, k=task["top_k"], target_year=task["start_year"])
        raw = gateway.chat(prompt, "standard_etp")
        rows = contract["parse_llm_json_output"](raw)
        if not validate_prediction(rows, task["top_k"]):
            raise BackendFailure("原解析器未得到恰好5条三元组，保留原响应，不自动重试")
        return {"predictions": {str(task["start_year"]): rows}, "evidence_id": evidence["evidence_id"], "prompt_sha256": digest(prompt), "template_sha256": contract["template_sha256"]}
    library = request.get("library", config["default_library"])
    if library not in config["libraries"]:
        raise ValueError("未知原向量库")
    retrieval, vector_store, stub, index = install_original(config, gateway, library)
    store = vector_store.FAISS.load_local(str(index), stub.embeddings_model, allow_dangerous_deserialization=True)
    identity_index = {name: file_hash(index / name) for name in ("index.faiss", "index.pkl")}
    if store.index.d != config["embedding_dimensions"]:
        raise ValueError("原索引维度不匹配")
    if operation == "probe":
        return {"index_path": str(index), "ntotal": store.index.ntotal, "dimensions": store.index.d,
                "index_identity": identity_index, "semantic_signal_threshold": stub.SEMANTIC_SIGNAL_THRESHOLD,
                "source_identity": identity, "template_sha256": contract["template_sha256"], "production_role_client_imported": False}
    if operation != "retrieve":
        raise ValueError("未知桥接操作")
    from langchain_core.documents import Document
    previous = []
    if request.get("previous_artifact"):
        prior = validate_artifact(request["previous_artifact"], task, identity)
        if prior["library"] != library or prior["index_identity"] != identity_index:
            raise ValueError("补检索不能静默更换向量库")
        previous = [Document(page_content=row["page_content"], metadata=row["metadata"]) for row in prior["offline_docs"]]
    captured = {}

    class CandidateStore:
        def similarity_search(self, query, k):
            recalled = store.similarity_search(request.get("search_query") or query, k=k)
            combined = recalled + previous
            unique = {retrieval.get_canonical_id(doc): doc for doc in combined}
            captured["offline"] = list(unique.values())
            return captured["offline"]
    original_enrich = retrieval.enrich_documents_universally

    def enrich(*args, **kwargs):
        enriched = original_enrich(*args, **kwargs)
        captured["candidates"] = enriched
        return enriched
    retrieval.enrich_documents_universally = enrich
    context, layers, missing, debug = retrieval.fpn_retrieve_and_structure_context(
        task["query"], types.SimpleNamespace(vectorstore=CandidateStore()), task["cutoff"], experiment_config=None)
    if gateway.errors:
        raise BackendFailure("；".join(gateway.errors))
    if not any(layers.values()):
        raise BackendFailure("原SVH-M没有选出可用证据")
    serialize = lambda docs: [serialize_doc(doc, retrieval.get_canonical_id) for doc in docs]
    selected = {LAYERS[layer]: serialize(docs) for layer, docs in layers.items()}
    payload = {"task": task, "library": library, "search_query": request.get("search_query"), "context": context,
               "selected": selected, "offline_docs": serialize(captured.get("offline", [])),
               "candidate_count": len(captured.get("candidates", [])), "debug": debug,
               "missing_layers": [LAYERS[key] for key in missing], "source_identity": identity,
               "index_identity": identity_index, "index_path": str(index), "online_enabled": gateway.allow_bohrium,
               "online_retrieval": getattr(gateway, "online_retrieval", {"status": "not_requested"})}
    payload["evidence_id"] = "ev_" + digest(payload)[:24]
    path = owned(request["artifact"])
    write_json(path, {"payload": payload, "sha256": digest(payload)})
    return {"artifact": str(path), "evidence_id": payload["evidence_id"], "selected": selected,
            "candidate_count": payload["candidate_count"], "debug": debug, "missing_layers": payload["missing_layers"],
            "online_enabled": gateway.allow_bohrium, "online_retrieval": payload["online_retrieval"], "index_path": str(index)}


def main():
    request_path, response_path = map(owned, sys.argv[1:3])
    request = read_json(request_path)
    config = read_json(OWN_ROOT / "configs/FPN桥接.json")
    config.update(trace_id=request["trace_id"], parent_span_id=request["parent_span_id"])
    run_dir = owned(request["run_dir"])
    temporary = run_dir / "bridge/temp"
    temporary.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        os.environ[key] = str(temporary)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["FPN_TRACE_ENABLED"] = "0"
    os.chdir(OWN_ROOT)
    install_write_guard()
    gateway = Gateway(config, real_config(), request["run_id"], run_dir, request["allow_api"], request["allow_bohrium"])
    try:
        result = {"ok": True, "result": dispatch(request, config, gateway)}
    except Exception as exc:
        result = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:400]}
    result.update(totals=gateway.totals(), calls=gateway.calls, embedding_text_cache_hits=gateway.embedding_text_cache_hits)
    write_json(response_path, result)
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
