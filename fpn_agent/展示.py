from __future__ import annotations

import html
from pathlib import Path

from .基础 import write_json
from .工具 import LABELS


def usage_summary(usages):
    seen, result = set(), {}
    for item in usages:
        if item.get("simulated") or item["cached"] or item["request_key"] in seen:
            continue
        seen.add(item["request_key"])
        kind = item.get("kind", "flash")
        counts = result.setdefault(kind, {"requests": 0, "input_tokens": 0, "output_tokens": 0, "provider_cached_input_tokens": 0})
        counts["requests"] += 1
        usage = item.get("usage") or {}
        counts["input_tokens"] += usage.get("prompt_tokens", usage.get("input_tokens", 0))
        counts["output_tokens"] += usage.get("completion_tokens", usage.get("output_tokens", 0))
        counts["provider_cached_input_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return result


def render(run_dir, state):
    run_dir = Path(run_dir)
    summary = {key: state[key] for key in ("run_id", "case_id", "controller_mode", "status", "stop_reason", "steps",
               "tool_calls", "supplements", "retries", "new_model_calls", "model_cache_hits", "human_interventions")}
    real = bool(state.get("real_tools"))
    fpn = bool(state.get("fpn_backend"))
    summary.update(new_bohrium_calls=state.get("new_bohrium_calls", 0), new_embedding_calls=state.get("new_embedding_calls", 0), new_forecast_calls=0,
                   cost_cny=0 if state["new_model_calls"] == 0 and not state.get("new_embedding_calls") and not state.get("new_bohrium_calls") else None,
                   predictions=state.get("predictions", {}),
                   task=state["task"], trace_id=state["trace_id"],
                   limitations=["真实模型决策、本地全文检索及新预测；不是FPN-RAG正式科研实验" if state.get("real_tools") else "真实控制模型配历史工具，检索/预测未重新调用" if state["controller_mode"].startswith("real") else "离线规则/固定顺序控制器不是模型自主决策",
                                "检索为本地SQLite FTS5，不是在线Bohrium或原SVH-M流程" if real else "故障注入是模拟条件，不是历史运行中实际发生过的故障",
                                "行为完成不代表预测准确率提高；未使用未来GT",
                                "实操文本用于人工复盘，不按关键词给语义理解打分"])
    if state.get("real_tools"):
        summary.update(new_forecast_calls=state.get("new_forecast_calls", 0), evidence_ids=sorted(state.get("read_ids", [])),
                       corpus_info=state.get("corpus_info"), model_usages=state["model_usages"],
                       forecast_calls_included_in_model_calls=True)
    if fpn:
        summary["supplements"] = max(0, state.get("searches", 0) - 1)
        summary.update(new_controller_calls=state.get("new_controller_calls", 0), new_backend_flash_calls=state.get("new_backend_flash_calls", 0),
                       backend_cache_only=state.get("backend_cache_only", False),
                       selected_count=state.get("selected_count", 0), generation_evidence_id=state.get("generation_evidence_id"),
                       generation_prompt_sha256=state.get("generation_prompt_sha256"), source_identity=state.get("source_identity"),
                       fpn_debug=state.get("fpn_debug"), model_name=state.get("model_name"),
                       usage_by_kind=usage_summary(state["model_usages"]),
                       backend_response_cache_hits=sum(bool(item["cached"]) for item in state["model_usages"] if "kind" in item),
                       embedding_text_cache_hits=state.get("embedding_text_cache_hits"),
                       limitations=["Flash自主工具决策；实际复用原FAISS、SVH-M动态配额及预测Prompt/解析器。",
                                    "三元组绑定完整分层证据ID；原输出格式不含逐条引用，不补造引用。",
                                    "此次为功能与隔离测试，不代表预测性能提升；未使用GT。",
                                    "API用量按请求账本记录；实际费用以供应商账单为准。"])
    if state.get("offline_verification"):
        summary.update(offline_verification=True, simulated_decisions=sum(bool(item.get("simulated")) for item in state["model_usages"]))
        summary["limitations"][0] = "离线协议验证：原生工具调用响应由测试夹具提供，不是本轮真实模型自主决策；预测若成功来自精确缓存。"
    if state.get("user_constraints"):
        summary.update(user_constraints=state["user_constraints"], evidence_validation=state.get("evidence_validation"))
    if state.get("user_messages"):
        summary.update(policy_revision=state.get("policy_revision", 0),
                       requirement_review_pending=state.get("requirement_review_pending"),
                       pending_user_question=state.get("pending_user_question"),
                       pending_policy_update=state.get("pending_policy_update"))
    write_json(run_dir / "summary.json", summary)
    esc = lambda value: html.escape(str(value))
    rows = []
    text_rows = []
    for index, row in enumerate(state["history"], 1):
        result = row["result"]
        label = {"search_papers": "实际检索本地文献", "finish_report": "提交本轮新预测", "retrieve_fpn": "原FAISS与SVH-M检索", "read_evidence": "查看已选文献", "predict_fpn": "原预测流程生成"}.get(row["action"]["name"], LABELS.get(row["action"]["name"], row["action"]["name"]))
        rows.append("<tr>" + "".join("<td>" + esc(value) + "</td>" for value in (
            index, label, row["action"]["reason"], result.get("code", ""), result.get("message", "成功"),
            "本人接管" if row.get("human_override") else "控制器")) + "</tr>")
        text_rows.append(f"|{index}|{label}|{row['action']['reason']}|{result.get('code', '')}|{'本人接管' if row.get('human_override') else '控制器'}|")
    predictions = state.get("predictions", {})
    prediction_rows = []
    for year, triples in predictions.items():
        for triple in triples:
            values = [year, triple["core_technology"], triple["relation_function"], triple["application_target"]]
            if real and not fpn:
                values.append(", ".join(triple.get("evidence_ids", [])))
            prediction_rows.append("<tr>" + "".join("<td>" + esc(value) + "</td>" for value in values) + "</tr>")
    bibliography = "".join("<li>" + esc(key + "：" + state["discovered"][key]["title"] + "（" + str(state["discovered"][key]["year"]) + "）") + "</li>" for key in state.get("read_ids", [])) if real else ""
    notes = "\n".join(f"- 第{note['step']}步：{note.get('answer', '')}（提示{note.get('hints', 0)}次）" for note in state.get("practice", []))
    markdown = f"""# 本次实操复盘

- 运行：{state['run_id']}
- 模式：{state['controller_mode']}
- 状态：{state['status']}；原因：{state['stop_reason']}
- 新模型请求：{state['new_model_calls']}；新Bohrium调用：{summary['new_bohrium_calls']}；新Embedding调用：{summary['new_embedding_calls']}；本轮新预测：{summary['new_forecast_calls']}
- 故障条件：{state['fault']}（人为注入，不冒充真实历史错误）

## 实际执行
|步骤|操作|操作依据|工具结果|执行人|
|---|---|---|---|---|
{chr(10).join(text_rows)}

## 你在揭晓前的判断
{notes or '本次非交互运行，没有记录个人判断。'}

## 自己回答，不直接背参考答案
1. 本次在哪一步需要改变下一步操作？你根据哪个具体返回字段判断？
2. 如果再少一次工具预算，哪里应该停止？先改配置重跑，再核对。
3. 哪个动作可以重试，哪个不能？证据是什么？
4. 复用旧预测需要保持哪些输入不变？修改问题后实际发生了什么？
5. 你亲手修改和验证了什么？把两个run_id和不同的执行结果写在这里。

## 证据边界
{chr(10).join('- ' + item for item in summary['limitations'])}
"""
    (run_dir / "实操复盘.md").write_text(markdown, encoding="utf-8")
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>FPN-Agent运行复盘</title><style>
body{{font:16px/1.65 'Microsoft YaHei',sans-serif;color:#24292f;background:#fff;margin:24px auto;padding:0 20px;max-width:1200px}}
h1{{font-size:26px}}h2{{font-size:20px;border-bottom:1px solid #d0d7de;padding-bottom:6px}}
table{{border-collapse:collapse;width:100%;table-layout:fixed;margin:12px 0 28px}}td,th{{border:1px solid #d0d7de;padding:9px;text-align:left;vertical-align:top;overflow-wrap:anywhere}}th{{background:#f0f3f6}}
.notice{{border-left:4px solid #176d78;padding:8px 14px;background:#edf6f7}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}}
@media(max-width:650px){{body{{margin:12px auto;padding:0 10px}}td,th{{padding:5px;font-size:13px}}}}
</style><h1>FPN-Agent运行复盘</h1><p>{esc(state['run_id'])}</p>
<p class="notice">{esc(state['controller_mode'])}；{esc(state['status'])}；{esc(state['stop_reason'])}</p>
<p>工具调用{state['tool_calls']}次；新增模型请求{state['new_model_calls']}次；新增Bohrium调用{summary['new_bohrium_calls']}次、Embedding调用{summary['new_embedding_calls']}次；本轮新预测{summary['new_forecast_calls']}次。</p>
{'<p>生成绑定整批证据：' + esc(state.get('generation_evidence_id', '未生成')) + '；选入' + str(state.get('selected_count', 0)) + '篇。原三元组无逐条引用字段。</p>' if fpn else ''}
<h2>实际执行</h2><table><tr><th>步骤</th><th>操作</th><th>依据</th><th>结果码</th><th>返回说明</th><th>执行人</th></tr>{''.join(rows)}</table>
<h2>{'本轮模型新生成预测' if real else '历史预测三元组'}</h2><table><tr><th>年份</th><th>核心技术</th><th>关系/功能</th><th>应用目标</th>{'<th>已读证据ID</th>' if real and not fpn else ''}</tr>{''.join(prediction_rows)}</table>
{'<h2>实际已读文献</h2><ul>' + bibliography + '</ul>' if real else ''}
<h2>你的判断记录</h2><pre>{esc(notes or '无交互判断记录')}</pre>
<h2>验证边界</h2><ul>{''.join('<li>' + esc(item) + '</li>' for item in summary['limitations'])}</ul>
</html>"""
    (run_dir / "report.html").write_text(page, encoding="utf-8")
    return summary


def compare(first, second):
    from .基础 import read_json
    a, b = read_json(Path(first) / "summary.json"), read_json(Path(second) / "summary.json")
    keys = ("status", "stop_reason", "steps", "tool_calls", "supplements", "retries", "new_model_calls", "human_interventions")
    return {"first": a["run_id"], "second": b["run_id"],
            "differences": {key: {"first": a[key], "second": b[key]} for key in keys if a[key] != b[key]},
            "task_equal": a["task"] == b["task"], "predictions_equal": a["predictions"] == b["predictions"]}
