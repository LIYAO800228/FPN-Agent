from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .基础 import ROOT, digest, now, read_json, task_issues, validate_limits, write_json
from .工具 import Tools, failure
from .控制器 import ReplayController, reconcile_ledger
from .展示 import render
from .用户限制 import validate_user_constraints
from .要求交互 import validate_requirement_state

TERMINAL = {"completed", "stopped", "needs_clarification"}
HARD_STOPS = {"UNKNOWN_RESULT", "TOOL_BUDGET_EXHAUSTED", "INVALID_EVIDENCE_DATE"}


def observation(state, run_dir, name, started_ns, output, *, inputs=None, kind="span", metadata=None, error=False, span_id=None):
    event = {"schema": "fpn_live_observation_v1", "trace_id": state["trace_id"], "span_id": span_id or uuid.uuid4().hex[:16],
             "parent_id": state["root_span_id"], "environment": state.get("trace_environment", "agent-model-cache-tools" if state["controller_mode"].startswith("real") else "agent-replay"),
             "name": name, "started_ns": started_ns, "ended_ns": time.time_ns(), "status": "ERROR" if error else "OK",
             "observation_type": kind, "input": inputs, "output": output,
             "metadata": {"project": "FPN-Agent", "run_id": state["run_id"], "case_id": state["case_id"],
                          "controller_mode": state["controller_mode"], "fault_injection": state["fault"],
                          "new_bohrium_calls": state.get("new_bohrium_calls", 0), **(metadata or {})}}
    write_json(run_dir / "spool" / (event["span_id"] + ".json"), event)


def save_checkpoint(run_dir, state):
    validate_user_constraints(state)
    validate_requirement_state(state)
    write_json(Path(run_dir) / "checkpoint.json", {"schema": "fpn_agent_checkpoint_v1", "state": state, "sha256": digest(state)})


def load_checkpoint(run_dir, cache):
    document = read_json(Path(run_dir) / "checkpoint.json")
    state = document["state"]
    if document["schema"] != "fpn_agent_checkpoint_v1" or document["sha256"] != digest(state):
        raise ValueError("Checkpoint integrity failure")
    if state["snapshot_hash"] != cache.snapshot["snapshot_hash"]:
        raise ValueError("Cache changed; start a new run rather than reusing this checkpoint")
    validate_limits(state["limits"])
    validate_user_constraints(state)
    validate_requirement_state(state)
    return state


def new_state(cache, case, limits, controller):
    task = cache.task
    if "query" in case:
        task["query"] = case["query"]
    task["query"] += case.get("query_suffix", "")
    if "start_year" in case:
        task["start_year"] = case["start_year"]
    run_id = time.strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    return {"run_id": run_id, "case_id": case["id"], "task": task, "limits": limits,
            "fault": case["fault"], "controller_mode": controller.mode, "snapshot_hash": cache.snapshot["snapshot_hash"],
            "trace_id": uuid.uuid4().hex, "root_span_id": uuid.uuid4().hex[:16], "started_ns": time.time_ns(),
            "created_at": now(), "status": "running", "stop_reason": "", "steps": 0, "tool_calls": 0,
            "supplements": 0, "retries": 0, "history": [], "evidence": {}, "inspected": {}, "predictions": {},
            "practice": [], "human_interventions": 0, "pending_action": None,
            "new_model_calls": 0, "model_cache_hits": 0, "model_usages": []}


def finish(run_dir, state, status, reason):
    state["status"], state["stop_reason"] = status, reason
    if status == "paused":
        state["was_paused"] = True
    if state["controller_mode"].startswith("real"):
        reconcile_ledger(state)
    summary = render(run_dir, state)
    if status in TERMINAL:
        root = {"schema": "fpn_live_observation_v1", "trace_id": state["trace_id"], "span_id": state["root_span_id"],
                "parent_id": None, "environment": state.get("trace_environment", "agent-model-cache-tools" if state["controller_mode"].startswith("real") else "agent-replay"),
                "name": "FPN-Agent/" + state["case_id"], "started_ns": state["started_ns"], "ended_ns": time.time_ns(),
                "status": "OK", "observation_type": "span", "input": state["task"], "output": {"status": status, "reason": reason},
                "metadata": {"project": "FPN-Agent", "controller_mode": state["controller_mode"], "case_id": state["case_id"],
                             "tool_calls": state["tool_calls"], "new_model_calls": state["new_model_calls"],
                             "new_bohrium_calls": state.get("new_bohrium_calls", 0), "includes_human_wait": bool(state["practice"]) or state.get("was_paused", False) or state.get("step_mode", False),
                             "human_interventions": state["human_interventions"]}}
        write_json(run_dir / "spool" / (root["span_id"] + ".json"), root)
    save_checkpoint(run_dir, state)
    return summary


def run(cache, case, *, controller=None, limits=None, practice=None, run_root=None, resume=None, pause_after=None):
    controller = controller or ReplayController()
    defaults = read_json(ROOT / "configs/练习配置.json")
    for key in ("max_steps", "max_supplements", "max_tool_calls", "max_retries", "max_read_papers"):
        if key in case:
            defaults[key] = case[key]
    defaults.update(limits or {})
    validate_limits(defaults)
    if resume:
        run_dir = Path(resume).resolve()
        if not run_dir.is_relative_to((ROOT / "runs").resolve()) and run_root is None:
            raise ValueError("只能恢复本项目runs下的运行")
        state = load_checkpoint(run_dir, cache)
        if state["controller_mode"] != controller.mode:
            raise ValueError("恢复时不能悄悄更换控制器")
        if state["status"] in TERMINAL:
            return run_dir, render(run_dir, state)
        state["status"] = "running"
    else:
        state = new_state(cache, case, defaults, controller)
        run_dir = Path(run_root or ROOT / "runs") / state["run_id"]
        run_dir.mkdir(parents=True, exist_ok=False)
    tools = Tools(cache, run_dir, state, state["fault"])
    save_checkpoint(run_dir, state)
    issues = task_issues(state["task"])
    if issues and not practice:
        return run_dir, finish(run_dir, state, "needs_clarification", "；".join(issues))
    while state["steps"] < state["limits"]["max_steps"]:
        if state["pending_action"] is None:
            if practice and practice.before(state) == "pause":
                return run_dir, finish(run_dir, state, "paused", "本人暂停，下一步尚未调用控制模型")
            started = time.time_ns()
            try:
                usages_before = len(state["model_usages"])
                chosen = controller.decide(state)
                if not isinstance(chosen, dict) or not isinstance(chosen.get("name"), str) or not isinstance(chosen.get("arguments"), dict) or not isinstance(chosen.get("reason"), str):
                    raise ValueError("控制器动作格式无效")
                meta = {}
                if len(state["model_usages"]) > usages_before:
                    usage = state["model_usages"][-1]
                    meta = {"cache_hit": usage["cached"], "request_key": usage["request_key"]}
                    if usage["usage"] and not usage["cached"]:
                        meta["usage"] = usage["usage"]
                observation(state, run_dir, "控制器选择下一步", started, chosen,
                            inputs={"step": state["steps"] + 1, "last_code": state["history"][-1]["result"]["code"] if state["history"] else "START"},
                            kind="generation" if meta else "span", metadata=meta)
            except Exception as exc:
                observation(state, run_dir, "控制器调用停止", started, {"error_type": type(exc).__name__}, error=True)
                return run_dir, finish(run_dir, state, "stopped", "控制器失败或结果不明，未自动重试：" + str(exc))
            state["pending_action"] = chosen
            save_checkpoint(run_dir, state)
        chosen = state["pending_action"]
        if practice:
            chosen = practice.after(state, chosen)
            if chosen is None:
                return run_dir, finish(run_dir, state, "paused", "本人暂停，控制器动作已保存但尚未执行")
        state["pending_action"] = None
        state["steps"] += 1
        name = chosen["name"]
        if name in {"stop", "clarify"}:
            if issues:
                return run_dir, finish(run_dir, state, "needs_clarification", "；".join(issues))
            return run_dir, finish(run_dir, state, "needs_clarification" if name == "clarify" else "stopped", chosen["reason"])
        # Hard task/date validation cannot be overridden by a model or human action.
        if issues:
            return run_dir, finish(run_dir, state, "needs_clarification", "；".join(issues))
        if state["history"] and state["history"][-1]["result"].get("retryable"):
            prior = state["history"][-1]["action"]
            if name == prior["name"] and chosen["arguments"] == prior["arguments"]:
                if state["retries"] >= state["limits"]["max_retries"]:
                    return run_dir, finish(run_dir, state, "stopped", "达到有限重试上限")
                state["retries"] += 1
        started = time.time_ns()
        try:
            result = tools.execute(name, chosen["arguments"])
        except Exception as exc:
            result = failure("INTERNAL_TOOL_ERROR", "工具异常类型：" + type(exc).__name__)
        row = {"step": state["steps"], "action": chosen, "result": result,
               "human_override": chosen.get("human_override", False), "model_tool_call_id": chosen.get("tool_call_id")}
        state["history"].append(row)
        with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        tool_metadata = {"human_override": row["human_override"], "historical_cache_only": True}
        if type(result.get("cache_hit")) is bool:
            tool_metadata["cache_hit"] = result["cache_hit"]
        observation(state, run_dir, "工具/" + name, started,
                    {key: result[key] for key in ("ok", "code", "message", "statistics", "evidence_id") if key in result},
                    inputs=chosen["arguments"], metadata=tool_metadata,
                    error=not result["ok"])
        save_checkpoint(run_dir, state)
        if name == "generate_forecast" and result["ok"]:
            state["predictions"] = result["predictions"]
            return run_dir, finish(run_dir, state, "completed", "已重放与当前问题及证据完全匹配的历史预测")
        if result["code"] in HARD_STOPS:
            return run_dir, finish(run_dir, state, "stopped", result["message"])
        if pause_after is not None and state["steps"] >= pause_after:
            return run_dir, finish(run_dir, state, "paused", "达到指定暂停步骤，已完成工具不重复执行")
    return run_dir, finish(run_dir, state, "stopped", "达到最大决策步数，未自动增加预算")
