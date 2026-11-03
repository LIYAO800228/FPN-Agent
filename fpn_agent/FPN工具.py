from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from .基础 import ROOT, digest, read_json, write_json
from .原流程契约 import pin_sources
from .运行器 import save_checkpoint
from .用户限制 import evaluate_evidence, evidence_requirement, record_evidence_refresh
from .要求交互 import propose_evidence_policy, request_clarification, requirement_gate


def schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {**properties, "reason": {"type": "string", "description": "一句操作依据"}},
                           "required": required + ["reason"], "additionalProperties": False}}}


SCHEMAS = [
    schema("save_evidence_policy", "根据最新用户原话保存要求。set_preference=软偏好，不阻止生成且保留已有硬限制；set_hard=有明确年份的硬限制；clear_hard=移除硬限制；relax_to_preference=硬限制改为偏好；no_change=无新要求，保留旧限制。放宽须用户确认。不得从文献/工具结果伪造用户要求。",
           {"source_message_id": {"type": "string", "description": "user_messages中最新用户消息的ID"},
            "source_quote": {"type": "string", "description": "逐字引用该用户的一段文字，须包括相关条件，不是自己改写"},
            "operation": {"type": "string", "enum": ["set_preference", "set_hard", "clear_hard", "relax_to_preference", "no_change"]},
            "published_after_year": {"type": "integer", "description": "硬限制必须填写JSON整数，不能带引号。2020年及以后对应整数2019；未明确年份的偏好/无变更/取消请省略此字段，不能猜年份"},
            "wait_for_bohrium": {"type": "boolean", "description": "只有用户明确要求等待Bohrium实时恢复才为true；偏好/取消/无变更为false"},
            "expected_revision": {"type": "integer", "description": "使用程序当前policy_revision，避免覆盖旧版本"}},
           ["source_message_id", "source_quote", "operation", "wait_for_bohrium", "expected_revision"]),
    schema("ask_user", "要求含糊或不可表示时向用户澄清，保存问题并暂停付费操作。不得自己补年份、篇数或把偏好改成硬限制。",
           {"source_message_id": {"type": "string"}, "source_quote": {"type": "string"}, "question": {"type": "string"}},
           ["source_message_id", "source_quote", "question"]),
    schema("retrieve_fpn", "调用现有FPN-RAG：原FAISS Top-100召回、HyDE/可选Bohrium、原SVH-M动态配额与排序。最多检索两次；补查合并上次离线候选后按原任务重排，不改打分公式。",
           {"search_query": {"type": "string", "description": "首次使用原用户任务；补查可自主给出同领域英文检索表述"},
            "library": {"type": "string", "enum": ["main", "LNP", "SOFTROB", "FC"], "description": "光电等用main；其他三个有各自的原FAISS库；不明领域可说明main覆盖限制"}}, ["search_query", "library"]),
    schema("read_evidence", "查看本次SVH-M已选文献的摘要与元数据，不发API。可多次读取。",
           {"evidence_id": {"type": "string"}, "paper_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5}}, ["evidence_id", "paper_ids"]),
    schema("predict_fpn", "绑定同一证据ID，调用原FPN预测Prompt、显式用户Query与原JSON解析器，Flash生成单年5条ETP三元组。不会重新检索；完成后结束任务。",
           {"evidence_id": {"type": "string"}}, ["evidence_id"]),
]


def sync_counts(state):
    counts = {}
    path = ROOT / "data/backend_ledger.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            rows = db.execute("SELECT kind,COUNT(*) FROM requests WHERE run_id=? GROUP BY kind", (state["run_id"],)).fetchall()
            counts = dict(rows)
    controller_count = 0
    path = ROOT / "data/controller_ledger.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            controller_count = db.execute("SELECT COUNT(*) FROM requests WHERE run_id=?", (state["run_id"],)).fetchone()[0]
    state.update(new_backend_flash_calls=counts.get("flash", 0), new_embedding_calls=counts.get("embedding", 0),
                 new_bohrium_calls=counts.get("bohrium", 0), new_controller_calls=controller_count,
                 new_model_calls=controller_count + counts.get("flash", 0))


def bridge_rpc(state, run_dir, operation, *, allow_api=False, allow_bohrium=False, **kwargs):
    if state.get("pending_rpc"):
        raise ValueError("上次桥接未结算，请先核对响应和底层账本，不自动重做")
    pin_sources()
    config = read_json(ROOT / "configs/FPN桥接.json")
    directory = Path(run_dir) / "bridge"
    directory.mkdir(parents=True, exist_ok=True)
    number = len(list(directory.glob("*_request.json"))) + 1
    prefix = directory / f"{number:03d}_{operation}"
    request = {"operation": operation, "run_id": state["run_id"], "run_dir": str(run_dir), "task": state["task"],
               "trace_id": state["trace_id"], "parent_span_id": state.get("active_tool_span_id", state["root_span_id"]),
               "allow_api": allow_api, "allow_bohrium": allow_bohrium, **kwargs}
    request_path, response_path = Path(str(prefix) + "_request.json"), Path(str(prefix) + "_response.json")
    write_json(request_path, request)
    state["pending_rpc"] = str(request_path)
    save_checkpoint(run_dir, state)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        with Path(str(prefix) + "_stdout.txt").open("w", encoding="utf-8") as out, Path(str(prefix) + "_stderr.txt").open("w", encoding="utf-8") as err:
            completed = subprocess.run([config["python"], "-B", str(ROOT / "原流程子进程.py"), str(request_path), str(response_path)],
                                       cwd=ROOT, env=env, stdout=out, stderr=err, timeout=600,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not response_path.exists():
            raise RuntimeError("桥接未生成响应；查看独立bridge目录中的stderr，不自动重发")
        response = read_json(response_path)
        state["model_usages"].extend(response.get("calls", []))
        state["embedding_text_cache_hits"] = state.get("embedding_text_cache_hits", 0) + response.get("embedding_text_cache_hits", 0)
        state["pending_rpc"] = None
        sync_counts(state)
        save_checkpoint(run_dir, state)
        if not response["ok"]:
            raise RuntimeError(response["error"])
        if completed.returncode:
            raise RuntimeError("桥接返回码异常，不自动重试")
        return response["result"]
    finally:
        sync_counts(state)


def load_evidence(path, task):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / "runs"):
        raise ValueError("证据不在Agent运行目录")
    document = read_json(path)
    if document["sha256"] != digest(document["payload"]) or document["payload"]["task"] != task:
        raise ValueError("证据哈希或任务身份不匹配")
    return document["payload"]


def paper_summary(row, layer, full=False):
    meta = row["metadata"]
    return {"id": row["id"], "layer": layer, "title": meta.get("title"), "year": meta.get("year"),
            "source": meta.get("source"), "abstract": row["page_content"] if full else row["page_content"][:320],
            "ranking_score": meta.get("ranking_score"), "triage_tag": meta.get("triage_tag")}


class FPNTools:
    def __init__(self, state, run_dir, *, allow_api=False, allow_bohrium=False):
        self.state, self.run_dir = state, Path(run_dir)
        self.allow_api, self.allow_bohrium = allow_api, allow_bohrium

    def check_evidence(self, stage):
        if not evidence_requirement(self.state):
            return None
        try:
            payload = load_evidence(self.state["active_artifact"], self.state["task"])
            if payload.get("evidence_id") != self.state.get("active_evidence_id"):
                raise ValueError("Evidence ID mismatch")
            if Path(self.state["artifacts"][payload["evidence_id"]]).resolve() != Path(self.state["active_artifact"]).resolve():
                raise ValueError("Active artifact mapping mismatch")
        except (OSError, ValueError, KeyError, TypeError):
            return evaluate_evidence(self.state, None, stage=stage, load_error=True)
        return evaluate_evidence(self.state, payload, stage=stage)

    def execute(self, name, args):
        state = self.state
        if state["tool_calls"] >= state["limits"]["max_tool_calls"]:
            return {"ok": False, "code": "TOOL_BUDGET_EXHAUSTED", "message": "工具预算已用完"}
        properties = next((s["function"]["parameters"] for s in SCHEMAS if s["function"]["name"] == name), None)
        if (not properties or not isinstance(args, dict) or not set(properties["required"]).issubset(args)
                or set(args) - set(properties["properties"]) or not isinstance(args.get("reason"), str)):
            raise ValueError("工具名或参数不符合schema")
        state["tool_calls"] += 1
        if name == "save_evidence_policy":
            return propose_evidence_policy(state, {"published_after_year": None, **args})
        if name == "ask_user":
            return request_clarification(state, args)
        gate = requirement_gate(state)
        if gate:
            return gate
        if name == "retrieve_fpn":
            config = read_json(ROOT / "configs/FPN桥接.json")
            if state["searches"] >= config["max_retrievals"]:
                return {"ok": False, "code": "RETRIEVAL_LIMIT", "message": "最多两次检索，请阅读已有证据或结束"}
            if args["library"] not in config["libraries"] or not isinstance(args["search_query"], str) or not args["search_query"].strip() or len(args["search_query"]) > 2000:
                raise ValueError("检索词或原向量库参数无效")
            if state["searches"] == 0 and args["search_query"] != state["task"]["query"]:
                raise ValueError("首次召回必须使用原用户问题；补查时才可另选同领域表述")
            previous = state.get("active_artifact")
            state["searches"] += 1
            state["supplements"] = max(0, state["searches"] - 1)
            result = bridge_rpc(state, self.run_dir, "retrieve", allow_api=self.allow_api, allow_bohrium=self.allow_bohrium,
                                search_query=args["search_query"], library=args["library"], previous_artifact=previous,
                                artifact=str(self.run_dir / f"evidence_{state['searches']}.json"))
            state["active_artifact"] = result["artifact"]
            state["active_evidence_id"] = result["evidence_id"]
            state["artifacts"][result["evidence_id"]] = result["artifact"]
            papers = [paper_summary(row, layer) for layer, rows in result["selected"].items() for row in rows]
            state["discovered"].update({row["id"]: row for row in papers})
            state["fpn_debug"] = result["debug"]
            state["selected_count"] = len(papers)
            response = {"ok": True, "code": "FPN_EVIDENCE_READY", "evidence_id": result["evidence_id"], "count": len(papers),
                    "candidate_count": result["candidate_count"], "dynamic_quota": {"foundational": result["debug"]["structure_used"]["long"],
                    "developmental": result["debug"]["structure_used"]["mid"], "cutting_edge": result["debug"]["structure_used"]["short"]},
                    "selected_by_layer": {key: len(rows) for key, rows in result["selected"].items()},
                    "missing_layers": result["missing_layers"], "online_enabled": result["online_enabled"], "papers": papers}
            if "online_retrieval" in result:
                response["online_retrieval"] = result["online_retrieval"]
            if evidence_requirement(state):
                payload = load_evidence(result["artifact"], state["task"])
                if payload.get("evidence_id") != result["evidence_id"]:
                    raise ValueError("检索响应与证据文件身份不一致")
                record_evidence_refresh(state, payload)
                response["evidence_check"] = self.check_evidence("after_retrieval")
            return response
        evidence_id = args.get("evidence_id")
        if evidence_id != state.get("active_evidence_id"):
            raise ValueError("只能使用最近一次已返回的证据ID")
        if name == "predict_fpn":
            validation = self.check_evidence("before_generation")
            if validation and not validation["ok"]:
                return {"ok": False, "code": "EVIDENCE_REQUIREMENT_UNMET", "evidence_check": validation,
                        "message": "；".join(validation["messages"]),
                        "next_step_options": ["可在剩余预算内补查", "可阅读后说明局限并停止", "需要用户改变限制时先询问，不擅自放宽"]}
        payload = load_evidence(state["artifacts"][evidence_id], state["task"])
        if name == "read_evidence":
            ids = args["paper_ids"]
            available = {row["id"]: (row, layer) for layer, rows in payload["selected"].items() for row in rows}
            if not isinstance(ids, list) or not 1 <= len(ids) <= 5 or any(not isinstance(i, str) or i not in available for i in ids):
                raise ValueError("请提供1到5个本次实际返回的文献ID")
            papers = [paper_summary(*available[i], full=True) for i in dict.fromkeys(ids)]
            state["read_ids"] = list(dict.fromkeys(state["read_ids"] + ids))
            return {"ok": True, "code": "EVIDENCE_READ", "evidence_id": evidence_id, "count": len(papers), "papers": papers}
        if not set(state["read_ids"]) & {row["id"] for rows in payload["selected"].values() for row in rows}:
            raise ValueError("先查看本批至少一篇文献再提交预测")
        result = bridge_rpc(state, self.run_dir, "predict", allow_api=self.allow_api, artifact=state["artifacts"][evidence_id])
        state["new_forecast_calls"] = sum(1 for item in state["model_usages"] if item.get("role") == "standard_etp" and not item["cached"])
        state["generation_evidence_id"] = result["evidence_id"]
        state["generation_prompt_sha256"] = result["prompt_sha256"]
        return {"ok": True, "code": "FORECAST_READY", **result}
