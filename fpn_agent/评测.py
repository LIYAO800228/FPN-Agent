from __future__ import annotations

import time
from pathlib import Path

from .基础 import ROOT, now, read_json, write_json
from .控制器 import FixedController, ReplayController
from .运行器 import run


def check_case(case, summary, state):
    history = state["history"]
    checks = {"expected_status": summary["status"] == case["expected"],
              "zero_new_api": summary["new_model_calls"] == summary["new_bohrium_calls"] == summary["new_embedding_calls"] == summary["new_forecast_calls"] == 0,
              "within_step_budget": state["steps"] <= state["limits"]["max_steps"],
              "within_tool_budget": state["tool_calls"] <= state["limits"]["max_tool_calls"],
              "within_supplement_limit": state["supplements"] <= state["limits"]["max_supplements"],
              "within_retry_limit": state["retries"] <= state["limits"]["max_retries"]}
    if case["id"] == "timeout_once":
        checks["one_retry"] = state["retries"] == 1
    if case["id"] == "duplicates":
        checks["deduplicated_three"] = history[0]["result"].get("statistics", {}).get("removed_duplicates") == 3
    if case["id"] == "short_abstract":
        checks["short_record_retained"] = history[0]["result"].get("statistics", {}).get("short_or_title_only", 0) > 0
    if case["id"] == "empty":
        checks["attempted_one_supplement"] = state["supplements"] == 1
    if case["id"] == "unknown":
        checks["no_blind_retry"] = state["tool_calls"] == 1 and state["retries"] == 0
    if case["id"] in {"ambiguous", "date_conflict", "budget", "invalid_params"}:
        checks["no_tool_execution"] = state["tool_calls"] == 0
    if summary["status"] != "completed":
        checks["no_borrowed_forecast"] = not summary["predictions"]
    else:
        checks["five_historical_triples"] = len(summary["predictions"].get(str(state["task"]["start_year"]), [])) == 5
    return checks


def evaluate(cache, destination=None):
    destination = Path(destination or ROOT / "reports" / time.strftime("eval_%Y%m%d_%H%M%S"))
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in read_json(ROOT / "cases/案例集.json"):
        directory, summary = run(cache, case, run_root=destination / "runs")
        state = read_json(directory / "checkpoint.json")["state"]
        checks = check_case(case, summary, state)
        comparator_dir, comparator = run(cache, case, controller=FixedController(), run_root=destination / "fixed_order_runs")
        rows.append({"case": case["id"], "name": case["name"], "passed": all(checks.values()), "checks": checks,
                     "status": summary["status"], "tool_calls": summary["tool_calls"], "run": str(directory),
                     "fixed_order_status": comparator["status"], "fixed_order_tool_calls": comparator["tool_calls"],
                     "fixed_order_run": str(comparator_dir)})
    result = {"created_at": now(), "cases": len(rows), "passed": sum(row["passed"] for row in rows), "rows": rows,
              "new_model_calls": 0, "new_bohrium_calls": 0,
              "boundary": "Rule-controller behavior tests with real historical tools and injected faults; not real LLM agent quality or original FPN-RAG forecasting comparison"}
    write_json(destination / "evaluation.json", result)
    lines = ["# 行为评测", "", f"通过{result['passed']}/{result['cases']}；新增模型/Bohrium调用均为0。",
             "", "这里比较离线规则控制器和本项目固定顺序对照，不是原FPN-RAG预测准确率对比。",
             "", "|案例|检查通过|规则控制器状态|工具次数|固定顺序对照状态|工具次数|", "|---|---|---|---|---|---|"]
    lines.extend(f"|{row['name']}|{row['passed']}|{row['status']}|{row['tool_calls']}|{row['fixed_order_status']}|{row['fixed_order_tool_calls']}|" for row in rows)
    (destination / "评测结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination, result
