from __future__ import annotations

from .基础 import now
from .工具 import LABELS

HINTS = [
    "先看最近一次工具返回的ok、code和retryable。是没找到、临时失败，还是结果不明？",
    "再看剩余工具预算、是否已经重试，以及当前证据是否属于这个问题。短摘要不是自动停止理由。",
    "临时错误可以有限重试；结果不明应先停止核对；新Query缓存未命中不能借用旧Query答案。正常时先查看原文再预测。",
]


class Practice:
    def __init__(self, input_fn=input, output_fn=print):
        self.input, self.output = input_fn, output_fn

    def before(self, state):
        self.output(f"\n--- 第{state['steps'] + 1}步：先判断，再揭晓 ---")
        self.output(f"工具剩余{state['limits']['max_tool_calls'] - state['tool_calls']}次；已补检索{state['supplements']}次")
        if state["history"]:
            result = state["history"][-1]["result"]
            self.output(f"上一步：{result.get('code')}；{result.get('message', '成功')}")
            if result.get("statistics"):
                self.output(str(result["statistics"]))
            for paper in result.get("papers", [])[:3]:
                self.output(f"文献{paper['id']} [{paper.get('layer', '')}]：{paper.get('title', '')}")
                if "text" in paper:
                    self.output("原文节选：" + paper["text"][:400])
        else:
            self.output("用户问题：" + state["task"]["query"])
            self.output(f"目标{state['task']['start_year']}年，证据截至{state['task']['cutoff']}")
        hints = 0
        while True:
            answer = self.input("请简答：看到什么→准备做什么→依据→何时停止。输入‘提示’求助，‘暂停’保存退出：\n> ").strip()
            if answer == "提示":
                self.output(HINTS[min(hints, len(HINTS) - 1)])
                hints += 1
            elif answer == "暂停":
                return "pause"
            elif answer:
                state["practice"].append({"step": state["steps"] + 1, "answer": answer, "hints": hints, "at": now()})
                return "continue"
            else:
                self.output("先写一句自己的判断即可，不要求标准术语；没有思路可以输入‘提示’。")

    def after(self, state, chosen):
        self.output(f"控制器建议：{LABELS.get(chosen['name'], chosen['name'])}；{chosen['reason']}")
        self.output("参数：" + str(chosen["arguments"]))
        while True:
            command = self.input("Enter执行；‘暂停’保存；‘接管’由你决定下一步： ").strip()
            if not command:
                return chosen
            if command == "暂停":
                return None
            if command == "接管":
                self.output("输入实际操作：检索 / 查看 / 查看 文献编号 / 补检索 你的检索式 / 预测 / 停止 理由。不是选择题，不评分。")
                answer = self.input("> ").strip()
                override = self.parse_override(state, answer)
                if override:
                    state["human_interventions"] += 1
                    override["human_override"] = True
                    return override
                self.output("操作无法解析，未执行。请重新输入。")

    @staticmethod
    def parse_override(state, text):
        evidence = next(reversed(state["evidence"]), None) if state["evidence"] else None
        if text == "检索":
            return {"name": "search_evidence", "arguments": {"query": state["task"]["query"], "cutoff": state["task"]["cutoff"]}, "reason": "本人接管：检索"}
        if text == "查看" and evidence:
            rows = state["evidence"][evidence]["papers"]
            if rows:
                return {"name": "read_papers", "arguments": {"evidence_id": evidence, "paper_ids": [rows[0]["id"]]}, "reason": "本人接管：查看首篇原文"}
        if text.startswith("查看 ") and evidence:
            ids = text.split()[1:]
            return {"name": "read_papers", "arguments": {"evidence_id": evidence, "paper_ids": ids}, "reason": "本人接管：选择要查看的文献"}
        if text == "预测" and evidence:
            return {"name": "generate_forecast", "arguments": {"evidence_id": evidence}, "reason": "本人接管：预测"}
        if text.startswith("补检索 ") and text[4:].strip():
            return {"name": "supplement_search", "arguments": {"query": text[4:].strip(), "reason": "本人提出补检索式"}, "reason": "本人接管：补检索"}
        if text.startswith("停止 "):
            return {"name": "stop", "arguments": {}, "reason": text[3:]}
        return None
