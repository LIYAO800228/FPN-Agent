from __future__ import annotations

import json
import math
import sqlite3
import time
import urllib.request
import urllib.parse
import uuid
from contextlib import closing
from pathlib import Path

from .基础 import ROOT, digest, now, read_json, write_json
from .控制器 import NoRedirect, load_model_env


class BackendFailure(RuntimeError):
    pass


class Gateway:
    """Agent-only transport, exact caches and durable unknown-outcome ledger."""
    def __init__(self, config, model_config, run_id, run_dir, allow_api, allow_bohrium, transport=None):
        self.config, self.model_config, self.run_id = config, model_config, run_id
        self.run_dir, self.allow_api, self.allow_bohrium = Path(run_dir), allow_api, allow_bohrium
        self.transport = transport or self.http
        self.errors, self.calls, self.embedding_text_cache_hits = [], [], 0
        self.database = ROOT / "data/backend_ledger.sqlite"
        self.cache_dir = ROOT / "data/backend_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir = self.cache_dir / "embedding_texts"
        self.embeddings_dir.mkdir(exist_ok=True)
        if "flash" not in model_config["AGENT_MODEL_NAME"].lower():
            raise BackendFailure("FPN-Agent所有生成角色必须使用Flash")
        address = urllib.parse.urlparse(model_config["AGENT_MODEL_BASE_URL"])
        if (address.scheme != "https" and not (address.scheme == "http" and address.hostname in {"localhost", "127.0.0.1"})) or address.username or address.password or address.query or address.fragment:
            raise BackendFailure("桥接模型地址必须为HTTPS或本机HTTP，不能附带凭据/查询参数")
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY,run_id TEXT,kind TEXT,role TEXT,status TEXT,created_at TEXT,usage TEXT)")
            db.commit()

    def http(self, url, body, headers):
        request = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=75) as response:
            return json.load(response)

    def call(self, kind, role, body):
        if kind == "bohrium":
            url = "https://openapi.dp.tech/openapi/v1/paper/rag/pass/keyword"
            key = load_model_env(Path(self.config["rag_root"]) / ".env").get("BOHRIUM_API_KEY")
            if not self.allow_bohrium:
                raise BackendFailure("本轮未启用新Bohrium调用")
            if not key:
                raise BackendFailure("Bohrium凭据缺失，不冒充已在线召回")
            headers = {"accessKey": key, "Content-Type": "application/json"}
        else:
            endpoint = "/embeddings" if kind == "embedding" else "/chat/completions"
            url = self.model_config["AGENT_MODEL_BASE_URL"].rstrip("/") + endpoint
            key = self.model_config["AGENT_MODEL_API_KEY"]
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            expected = self.config["embedding_model"] if kind == "embedding" else self.model_config["AGENT_MODEL_NAME"]
            if body.get("model") != expected:
                raise BackendFailure("模型与Agent独立配置不一致，禁止Max/其他模型回退")
        identity = digest({"kind": kind, "role": role, "url": url, "body": body, "credential_scope": digest(key)})
        response_path = self.cache_dir / (identity + ".json")
        started = time.time_ns()
        cached = False
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT status FROM requests WHERE id=?", (identity,)).fetchone()
            if prior:
                db.commit()
                if prior[0] != "confirmed" or not response_path.exists():
                    raise BackendFailure("存在结果不明的底层请求，不自动重发")
                raw = read_json(response_path)
                cached = True
            else:
                if not self.allow_api:
                    db.rollback()
                    raise BackendFailure("离线缓存未命中，未发送API")
                cap = self.config[{"flash": "max_flash_calls", "embedding": "max_embedding_calls", "bohrium": "max_bohrium_calls"}[kind]]
                count = db.execute("SELECT COUNT(*) FROM requests WHERE run_id=? AND kind=?", (self.run_id, kind)).fetchone()[0]
                if count >= cap:
                    db.rollback()
                    raise BackendFailure("达到Agent底层" + kind + "预算上限")
                db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,NULL)", (identity, self.run_id, kind, role, "sending", now()))
                db.commit()
                try:
                    raw = self.transport(url, body, headers)
                    if kind == "embedding":
                        if len(raw.get("data", [])) != len(body["input"]):
                            raise ValueError("Embedding返回数量错误")
                    elif kind == "flash":
                        choice = raw["choices"][0]
                        if choice.get("finish_reason") != "stop" or not isinstance(choice["message"].get("content"), str) or not choice["message"]["content"].strip():
                            raise ValueError("Flash返回为空或截断")
                        raw = {**raw, "choices": [{**choice, "message": {"role": "assistant", "content": choice["message"]["content"]}}]}
                    elif raw.get("code") != 0:
                        raise ValueError("Bohrium业务返回非0")
                    write_json(response_path, raw)
                except Exception:
                    db.execute("UPDATE requests SET status='unknown' WHERE id=?", (identity,))
                    db.commit()
                    self.errors.append(kind + "请求失败或结果不明，已停止，未自动重试")
                    raise BackendFailure(self.errors[-1]) from None
                db.execute("UPDATE requests SET status='confirmed',usage=? WHERE id=?", (json.dumps(raw.get("usage")), identity))
                db.commit()
        usage = {"request_key": identity, "kind": kind, "role": role, "model": body.get("model", "Bohrium"),
                 "cached": cached, "usage": raw.get("usage"), "cost_cny": None}
        self.calls.append(usage)
        self.span(role, started, usage)
        return raw

    def span(self, role, started, usage):
        event = {"schema": "fpn_live_observation_v1", "trace_id": self.config["trace_id"],
                 "span_id": uuid.uuid4().hex[:16], "parent_id": self.config["parent_span_id"], "environment": "agent-fpn-backend", "name": "原流程桥接/" + role,
                 "started_ns": started, "ended_ns": time.time_ns(), "status": "OK",
                 "observation_type": "embedding" if usage["kind"] == "embedding" else "generation" if usage["kind"] == "flash" else "span",
                 "metadata": {"role": role, "cache_hit": usage["cached"], "run_id": self.run_id, "requested_model": usage["model"]},
                 "input": {"request_sha256": usage["request_key"]}, "output": {"confirmed": True}}
        if usage["usage"] and not usage["cached"]:
            event["metadata"]["usage"] = usage["usage"]
        write_json(self.run_dir / "spool" / (event["span_id"] + ".json"), event)

    def chat(self, text, role):
        body = {"model": self.model_config["AGENT_MODEL_NAME"], "messages": [{"role": "user", "content": text}],
                "enable_thinking": False, "temperature": 0.0, "max_completion_tokens": 6144 if role == "standard_etp" else 2048, "stream": False}
        return self.call("flash", role, body)["choices"][0]["message"]["content"]

    def embed(self, texts):
        result, missing = {}, []
        for text in dict.fromkeys(texts):
            key = self.embedding_key(text)
            path = self.embeddings_dir / (key + ".json")
            if path.exists():
                self.embedding_text_cache_hits += 1
                item = read_json(path)
                if item["text_sha256"] != digest(text) or not self.valid_vector(item["embedding"]):
                    raise BackendFailure("本地Embedding缓存身份错误")
                result[text] = item["embedding"]
            else:
                missing.append(text)
        for start in range(0, len(missing), 10):
            batch = missing[start:start + 10]
            body = {"model": self.config["embedding_model"], "input": batch, "dimensions": self.config["embedding_dimensions"], "encoding_format": "float"}
            raw = self.call("embedding", "embedding", body)
            vectors = sorted(raw["data"], key=lambda row: row["index"])
            if [row["index"] for row in vectors] != list(range(len(batch))):
                raise BackendFailure("Embedding索引不完整")
            for text, row in zip(batch, vectors):
                vector = row["embedding"]
                if not self.valid_vector(vector):
                    raise BackendFailure("Embedding维度与原索引不一致")
                result[text] = vector
                key = self.embedding_key(text)
                write_json(self.embeddings_dir / (key + ".json"), {"text_sha256": digest(text), "embedding": vector})
        return [result[text] for text in texts]

    def embedding_key(self, text):
        return digest([self.model_config["AGENT_MODEL_BASE_URL"], self.config["embedding_model"], self.config["embedding_dimensions"], text])

    def valid_vector(self, vector):
        return isinstance(vector, list) and len(vector) == self.config["embedding_dimensions"] and all(isinstance(x, (float, int)) and math.isfinite(x) for x in vector)

    def totals(self):
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT kind,status,COUNT(*) FROM requests WHERE run_id=? GROUP BY kind,status", (self.run_id,)).fetchall()
        return {"flash": sum(count for kind, status, count in rows if kind == "flash"),
                "embedding": sum(count for kind, status, count in rows if kind == "embedding"),
                "bohrium": sum(count for kind, status, count in rows if kind == "bohrium"),
                "unknown": sum(count for kind, status, count in rows if status != "confirmed")}
